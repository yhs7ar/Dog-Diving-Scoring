"""v4 automatic deselection & post-processing (BiGRU + RF + safety net + pre-takeoff gate + candidate recovery)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .features_v4 import FEATURE_NAMES_V4, _fit_ransac_parabola_px, extract_clip_features_v4
from .ml_bigru import BiGRUClassifier, apply_safety_net

PRE_TAKEOFF_IDX = FEATURE_NAMES_V4.index("is_pre_takeoff")
_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIGRU_PATH = _ROOT / "models" / "bigru_v4.pt"


def recover_candidates(
    recs: list[dict[str, Any]],
    max_resid_px: float = 25.0,
    max_step_px: float = 120.0,
) -> int:
    """Recover ``candidates[1:]`` for deselected frames using RANSAC + kinematics."""
    acc = [
        (i, int(recs[i]["frame"]), recs[i]["tailset"])
        for i in range(len(recs))
        if recs[i].get("accepted") and recs[i].get("tailset") is not None
    ]
    if len(acc) < 5:
        return 0
    acc.sort(key=lambda t: t[1])
    frames_all = [int(r.get("frame", idx)) for idx, r in enumerate(recs)]
    f0, f1 = min(frames_all), max(frames_all)
    span = max(1.0, float(f1 - f0))

    t_acc = np.array([(f - f0) / span for _, f, _ in acc], dtype=np.float64)
    x_acc = np.array([float(ts[0]) for _, _, ts in acc], dtype=np.float64)
    y_acc = np.array([float(ts[1]) for _, _, ts in acc], dtype=np.float64)
    _, _, _, inl_mask, _ = _fit_ransac_parabola_px(t_acc, x_acc, y_acc)
    if np.sum(inl_mask > 0.5) < 4:
        return 0
    inl = inl_mask > 0.5
    cx = np.polyfit(t_acc[inl], x_acc[inl], 1)
    cy = np.polyfit(t_acc[inl], y_acc[inl], 2)

    acc_frames = np.array([f for _, f, _ in acc], dtype=np.int64)
    recovered = 0
    for i, r in enumerate(recs):
        if r.get("accepted"):
            continue
        cands = r.get("candidates") or []
        if len(cands) <= 1:
            continue
        f = int(r.get("frame", i))
        t = (f - f0) / span
        px = float(np.polyval(cx, t))
        py = float(np.polyval(cy, t))

        pos = int(np.searchsorted(acc_frames, f))
        prev_pt = acc[pos - 1] if pos > 0 else None
        next_pt = acc[pos] if pos < len(acc) else None

        best_cand = None
        best_res = max_resid_px
        for cand in cands[1:]:
            ts = cand.get("tailset")
            if ts is None or len(ts) < 2:
                continue
            cx_i, cy_i = float(ts[0]), float(ts[1])
            res = float(np.hypot(cx_i - px, cy_i - py))
            if res > best_res:
                continue
            ok = True
            if prev_pt is not None:
                dt = max(1, f - prev_pt[1])
                dx = cx_i - float(prev_pt[2][0])
                dy = cy_i - float(prev_pt[2][1])
                if dx < -15.0 * dt or dy < -30.0 * dt or np.hypot(dx, dy) > max_step_px * dt:
                    ok = False
            if ok and next_pt is not None:
                dt = max(1, next_pt[1] - f)
                dx = float(next_pt[2][0]) - cx_i
                dy = float(next_pt[2][1]) - cy_i
                if dx < -15.0 * dt or dy < -30.0 * dt or np.hypot(dx, dy) > max_step_px * dt:
                    ok = False
            if ok:
                best_res = res
                best_cand = cand
        if best_cand is not None:
            r["accepted"] = True
            r["tailset"] = list(best_cand["tailset"])
            r["bbox"] = list(best_cand["bbox"]) if best_cand.get("bbox") is not None else r.get("bbox")
            r["conf"] = best_cand.get("conf", r.get("conf"))
            r["keypoints"] = best_cand.get("keypoints", r.get("keypoints"))
            r["reject_reason"] = None
            recovered += 1
    return recovered


def deselect_v4(
    recs: list[dict[str, Any]],
    frame_size: tuple[int, int] = (1200, 720),
    bigru_path: Path | None = None,
    thresh: float = 0.5,
) -> list[dict[str, Any]]:
    """Run v4 BiGRU deselection + safety net + pre-takeoff gate + candidate recovery in-place."""
    if not recs:
        return recs
    v_idx, X = extract_clip_features_v4(recs, frame_size=frame_size)
    if len(v_idx) == 0:
        return recs

    bp = Path(bigru_path) if bigru_path is not None else DEFAULT_BIGRU_PATH

    probs: np.ndarray | None = None
    if bp.is_file():
        clf = BiGRUClassifier.load(bp)
        probs = clf.predict_proba(X)

    if probs is not None:
        # Apply pre-takeoff gate + adaptive safety net
        pre_mask = X[:, PRE_TAKEOFF_IDX] > 0.5
        p_adj = probs.copy()
        p_adj[pre_mask] = 0.0
        for idx_i, p_i in zip(v_idx, p_adj):
            recs[idx_i]["accepted"] = bool(p_i >= thresh)
            if not recs[idx_i]["accepted"]:
                recs[idx_i]["reject_reason"] = "v4_deselect"
            else:
                recs[idx_i]["reject_reason"] = None
        apply_safety_net(recs, v_idx, p_adj, thresh, n_min=8, safety_mode="adaptive")

    recover_candidates(recs)
    return recs
