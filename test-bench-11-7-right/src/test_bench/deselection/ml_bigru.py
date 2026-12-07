"""BiGRU 2-round adaptive deselection pipeline (v3: bigru_2r_adaptive_n8)."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from . import features as _F
from ..fallback_redetect import DEFAULT_KP_CONF, filter_raw_records

logger = logging.getLogger(__name__)

try:
    import pyzed.sl  # type: ignore  # noqa: F401
    HAS_ZED_SDK = True
except Exception:
    HAS_ZED_SDK = False

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "bigru_v5.pt"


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
    def load(cls, model_path: str | Path) -> SequenceDeselector | TensorRTDeselector:
        """Load a pretrained BiGRU checkpoint into a deselector."""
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
        thresh: float = 0.75,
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
        """Alias for ``predict_clip_probs`` matching scikit-learn / v5_deselect."""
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


def resolve_runtime_model(
    checkpoint: str | Path, *, has_zed_sdk: bool = HAS_ZED_SDK
) -> tuple[Path, str | None]:
    """Pick the runtime weights file (.engine on ZED host, .pt otherwise)."""
    path = Path(str(checkpoint))
    if has_zed_sdk:
        engine = path.with_suffix(".engine")
        meta = path.with_suffix(".meta.json")
        if engine.is_file() and meta.is_file():
            return engine, f"ZED SDK detected: using TensorRT engine {engine.name}"
        return path.with_suffix(".pt"), (
            f"ZED SDK detected but no TensorRT engine for {path.name} "
            f"({engine.name} / {meta.name} missing) — falling back to the .pt checkpoint"
        )
    return path.with_suffix(".pt"), None


class TensorRTDeselector:
    """TensorRT-backed BiGRU deselector using .engine and .meta.json."""

    def __init__(self, engine_path: str | Path, meta_path: str | Path) -> None:
        import tensorrt as trt  # type: ignore

        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.mean = np.asarray(meta["mean"], dtype=np.float32)
        std = np.asarray(meta["std"], dtype=np.float32)
        self.std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        self.thresh = float(meta.get("thresh", 0.75))

        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)
        engine_bytes = Path(engine_path).read_bytes()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()

    def predict_clip_probs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0,), dtype=np.float32)
        xn = (X.astype(np.float32) - self.mean) / self.std
        inp = torch.from_numpy(xn).unsqueeze(0).contiguous().cuda()
        out = torch.empty((1, xn.shape[0]), dtype=torch.float32, device="cuda")

        self.context.set_input_shape("input", tuple(inp.shape))
        self.context.set_tensor_address("input", inp.data_ptr())
        self.context.set_tensor_address("logits", out.data_ptr())
        stream = torch.cuda.current_stream().cuda_stream
        if not self.context.execute_async_v3(stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        torch.cuda.synchronize()
        logits = out.squeeze(0).cpu().numpy()
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Alias for ``predict_clip_probs`` matching scikit-learn / v5_deselect."""
        return self.predict_clip_probs(X)


def load_deselector(
    model_path: str | Path = DEFAULT_MODEL_PATH, *, has_zed_sdk: bool = HAS_ZED_SDK
) -> tuple[SequenceDeselector | TensorRTDeselector, float]:
    """Load pretrained BiGRU deselector (.engine on ZED host if available, else .pt)."""
    runtime_path, note = resolve_runtime_model(model_path, has_zed_sdk=has_zed_sdk)
    if note:
        logger.info(note)
    if runtime_path.suffix == ".engine":
        try:
            trt_desel = TensorRTDeselector(runtime_path, runtime_path.with_suffix(".meta.json"))
            return trt_desel, trt_desel.thresh
        except Exception as exc:
            logger.warning("TensorRT init failed (%s) — falling back to .pt checkpoint", exc)
            runtime_path = Path(model_path).with_suffix(".pt")

    ckpt = torch.load(runtime_path, weights_only=False)
    in_dim = int(ckpt["mean"].shape[0])
    thresh = float(ckpt.get("thresh", 0.75))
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
