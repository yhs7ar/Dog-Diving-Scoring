"""BiGRU 2-round adaptive deselection pipeline (v3: bigru_2r_adaptive_n8)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from . import features as _F
from ..fallback_redetect import DEFAULT_KP_CONF, filter_raw_records

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "bigru_v2.pt"


class BiGRUClassifier(nn.Module):
    """Bidirectional GRU sequence classifier for per-detection acceptance."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.25) -> None:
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
        h = self.in_proj(x)
        out, _ = self.gru(h)
        return self.head(out).squeeze(-1)

    @classmethod
    def load(cls, model_path: str | Path = DEFAULT_MODEL_PATH) -> SequenceDeselector:
        """Load a pretrained BiGRU checkpoint into a ``SequenceDeselector``."""
        desel, _ = load_deselector(model_path)
        return desel


class SequenceDeselector:
    """Wrapper around BiGRUClassifier with feature standardization."""

    def __init__(
        self,
        model: BiGRUClassifier,
        mean: np.ndarray,
        std: np.ndarray,
        device: str = "cpu",
        thresh: float = 0.70,
    ) -> None:
        self.model = model.to(device).eval()
        self.mean = mean.astype(np.float32)
        self.std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        self.device = device
        self.thresh = float(thresh)

    @torch.no_grad()
    def predict_clip_probs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0,), dtype=np.float32)
        xn = (X.astype(np.float32) - self.mean) / self.std
        t = torch.from_numpy(xn).unsqueeze(0).to(self.device)
        logits = self.model(t).squeeze(0).cpu().numpy()
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Alias for ``predict_clip_probs`` matching scikit-learn / v4_deselect."""
        return self.predict_clip_probs(X)


def additive_fill(base_recs: list[dict[str, Any]], gated_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge base detections with gated round-2 detections on missing frames."""
    by_frame = {int(r["frame"]): dict(r) for r in base_recs if "frame" in r}
    for r in gated_raw:
        f = int(r["frame"])
        if f not in by_frame:
            by_frame[f] = dict(r)
    return [by_frame[f] for f in sorted(by_frame)]


def apply_safety_net(
    dets: list[dict[str, Any]],
    orig_idx: list[int],
    probs: np.ndarray,
    thresh: float,
    n_min: int = 8,
    safety_mode: str = "adaptive",
) -> None:
    """Apply probability threshold with adaptive minimum-points safety net."""
    if len(orig_idx) == 0:
        return
    kept = [idx for idx, p in zip(orig_idx, probs) if p >= thresh]
    if len(kept) >= min(n_min, len(orig_idx)) or safety_mode == "none":
        for idx, p in zip(orig_idx, probs):
            dets[idx]["accepted"] = bool(p >= thresh)
        return
    if safety_mode == "adaptive":
        order = np.argsort(-probs)
        keep_set = {orig_idx[i] for i in order[: min(n_min, len(orig_idx))]}
        for idx, p in zip(orig_idx, probs):
            dets[idx]["accepted"] = bool(p >= thresh or idx in keep_set)


def _filter_kinematic_outliers(
    dets: list[dict[str, Any]],
    max_step_px: float = 120.0,
) -> None:
    """Reject accepted points that exhibit physically impossible per-frame jumps."""
    acc = [
        (i, int(dets[i]["frame"]), _F.keypoint(dets[i]))
        for i in range(len(dets))
        if dets[i].get("accepted") is True and _F.keypoint(dets[i]) is not None
    ]
    acc.sort(key=lambda t: t[1])
    if len(acc) < 4:
        return

    # Check tail for extreme single-step jumps
    while len(acc) >= 4:
        idx_last, f_last, kp_last = acc[-1]
        _, f_prev, kp_prev = acc[-2]
        dt = max(1, f_last - f_prev)
        dist = float(np.hypot(kp_last[0] - kp_prev[0], kp_last[1] - kp_prev[1]))
        if dist / dt > max_step_px:
            dets[idx_last]["accepted"] = False
            acc.pop()
        else:
            break


def load_deselector(model_path: str | Path = DEFAULT_MODEL_PATH) -> tuple[SequenceDeselector, float]:
    """Load pretrained BiGRU deselector and threshold."""
    ckpt = torch.load(Path(model_path), weights_only=False)
    in_dim = int(ckpt["mean"].shape[0])
    thresh = float(ckpt.get("thresh", 0.70))
    net = BiGRUClassifier(in_dim=in_dim)
    net.load_state_dict(ckpt["state_dict"])
    return SequenceDeselector(net, ckpt["mean"], ckpt["std"], thresh=thresh), thresh


def deselect_records(
    base_recs: list[dict[str, Any]],
    frame_size: tuple[int, int],
    model: SequenceDeselector,
    thresh: float,
    raw_recs: list[dict[str, Any]] | None = None,
    n_min: int = 8,
    box_conf: float = 0.06,
    kp_conf: float = DEFAULT_KP_CONF,
    safety_mode: str = "adaptive",
) -> list[dict[str, Any]]:
    """Run two-round additive fill (if raw_recs provided) and BiGRU adaptive deselection."""
    from .features_v2 import extract_clip_features_v2

    if raw_recs is not None:
        gated = filter_raw_records(base_recs, raw_recs, box_conf=box_conf, kp_conf=kp_conf)
        dets = additive_fill(base_recs, gated)
    else:
        dets = [dict(r) for r in base_recs]

    orig_idx, X = extract_clip_features_v2(dets, frame_size)
    if len(orig_idx) > 0:
        probs = model.predict_clip_probs(X)
        apply_safety_net(dets, orig_idx, probs, thresh, n_min=n_min, safety_mode=safety_mode)
        _filter_kinematic_outliers(dets)
    return dets
