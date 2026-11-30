"""PyTorch Bi-GRU sequence classifier for per-point trajectory deselection."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class BiGRUClassifier(nn.Module):
    """Bidirectional GRU that processes a clip's chronological point sequence."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for ``(B, T, D)`` -> ``(B, T)`` logits."""
        h = self.in_proj(x)
        out, _ = self.gru(h)
        return self.head(out).squeeze(-1)


class SequenceDeselector:
    """Wrapper holding a trained BiGRUClassifier and train-set scaler."""

    def __init__(
        self,
        model: BiGRUClassifier,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.model = model
        self.mean = mean.astype(np.float32)
        self.std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    @torch.no_grad()
    def predict_clip_probs(self, X_clip: np.ndarray) -> np.ndarray:
        """Return keep probabilities ``(T,)`` for a single clip's feature matrix."""
        self.model.eval()
        x_norm = (X_clip - self.mean) / self.std
        t = torch.from_numpy(x_norm).unsqueeze(0)
        logits = self.model(t).squeeze(0)
        return torch.sigmoid(logits).cpu().numpy()


def train_bigru(
    train_seqs: Sequence[tuple[np.ndarray, np.ndarray]],
    val_seqs: Sequence[tuple[np.ndarray, np.ndarray]],
    in_dim: int,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.25,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    epochs: int = 60,
    seed: int = 42,
) -> tuple[SequenceDeselector, float]:
    """Train BiGRU on variable-length clip sequences, returning best model by val F2."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_all = np.vstack([x for x, _ in train_seqs])
    y_all = np.concatenate([y for _, y in train_seqs])
    mean = X_all.mean(axis=0)
    std = X_all.std(axis=0)
    std_safe = np.where(std < 1e-6, 1.0, std)

    n_pos = float((y_all == 1).sum())
    n_neg = float((y_all == 0).sum())
    # Mild pos_weight to avoid over-dropping; threshold tuning handles F2
    pos_weight = torch.tensor([min(2.0, max(0.5, n_neg / max(1.0, n_pos)))], dtype=torch.float32)

    model = BiGRUClassifier(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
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
        order = rng.permutation(len(tr_norm))
        for idx in order:
            x_np, y_np = tr_norm[idx]
            x_t = torch.from_numpy(x_np).unsqueeze(0)
            y_t = torch.from_numpy(y_np).unsqueeze(0)
            optimizer.zero_grad()
            logits = model(x_t)
            loss = criterion(logits, y_t)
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
        # Quick F2 check at 0.5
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
    return SequenceDeselector(model=model, mean=mean, std=std_safe), best_val_f2
