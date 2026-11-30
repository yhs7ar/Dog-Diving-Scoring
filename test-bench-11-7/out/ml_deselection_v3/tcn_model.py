"""Lightweight dilated 1D-CNN / TCN for per-point trajectory deselection (v3)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class _DilatedResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(4, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TCNClassifier(nn.Module):
    """Lightweight dilated 1D-CNN over (B, T, D) clip sequences."""

    def __init__(
        self,
        in_dim: int,
        channels: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=1),
            nn.GroupNorm(4, channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            _DilatedResBlock(channels, kernel_size=3, dilation=d, dropout=dropout)
            for d in dilations
        ])
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv1d(channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, D, T)
        h = self.in_proj(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(1)


class TCNDeselector:
    """Wrapper holding a trained TCNClassifier and train-set scaler."""

    def __init__(self, model: TCNClassifier, mean: np.ndarray, std: np.ndarray) -> None:
        self.model = model
        self.mean = mean.astype(np.float32)
        self.std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    @torch.no_grad()
    def predict_clip_probs(self, X_clip: np.ndarray) -> np.ndarray:
        self.model.eval()
        x_norm = (X_clip - self.mean) / self.std
        t = torch.from_numpy(x_norm).unsqueeze(0)
        logits = self.model(t).squeeze(0)
        return torch.sigmoid(logits).cpu().numpy()


def train_tcn(
    train_seqs: Sequence[tuple[np.ndarray, np.ndarray]],
    val_seqs: Sequence[tuple[np.ndarray, np.ndarray]],
    in_dim: int,
    channels: int = 32,
    dilations: tuple[int, ...] = (1, 2, 4),
    dropout: float = 0.25,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    epochs: int = 80,
    seed: int = 42,
) -> tuple[TCNDeselector, float]:
    """Train TCN on variable-length clip sequences, returning best model by val F2."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_all = np.vstack([x for x, _ in train_seqs])
    y_all = np.concatenate([y for _, y in train_seqs])
    mean = X_all.mean(axis=0)
    std = X_all.std(axis=0)
    std_safe = np.where(std < 1e-6, 1.0, std)

    n_pos = float((y_all == 1).sum())
    n_neg = float((y_all == 0).sum())
    pos_weight = torch.tensor([min(2.0, max(0.5, n_neg / max(1.0, n_pos)))], dtype=torch.float32)

    model = TCNClassifier(in_dim=in_dim, channels=channels, dilations=dilations, dropout=dropout)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    rng = np.random.default_rng(seed)
    best_state = None
    best_val_f2 = -1.0

    tr_norm = [((x - mean) / std_safe, y.astype(np.float32)) for x, y in train_seqs]
    va_norm = [((x - mean) / std_safe, y.astype(np.int32)) for x, y in val_seqs]
    y_va_all = np.concatenate([y for _, y in va_norm])

    for _epoch in range(epochs):
        model.train()
        for idx in rng.permutation(len(tr_norm)):
            x_np, y_np = tr_norm[idx]
            x_t = torch.from_numpy(x_np).unsqueeze(0)
            y_t = torch.from_numpy(y_np).unsqueeze(0)
            optimizer.zero_grad()
            loss = criterion(model(x_t), y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_probs = np.concatenate([
                torch.sigmoid(model(torch.from_numpy(x).unsqueeze(0)).squeeze(0)).cpu().numpy()
                for x, _ in va_norm
            ])
        pred = (va_probs >= 0.5).astype(np.int32)
        tp = int(((pred == 1) & (y_va_all == 1)).sum())
        fp = int(((pred == 1) & (y_va_all == 0)).sum())
        fn = int(((pred == 0) & (y_va_all == 1)).sum())
        f2 = (5.0 * tp) / max(1.0, 5.0 * tp + 4.0 * fn + fp)
        if f2 > best_val_f2:
            best_val_f2 = f2
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return TCNDeselector(model=model, mean=mean, std=std_safe), best_val_f2
