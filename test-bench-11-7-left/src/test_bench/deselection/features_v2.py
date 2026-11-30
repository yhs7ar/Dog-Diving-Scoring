"""Ref0-free physics-informed per-point feature extraction (v2).

Extends the 28-feature set in ``out/ml_deselection/features_ml.py`` with
RANSAC quadratic-fit consensus features (residual, x/y residuals, inlier ratio,
and inlier flag) computed strictly from the clip's own chronological trajectory.
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT / "out" / "ml_deselection") not in sys.path:
    sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))

from features_ml import FEATURE_NAMES as BASE_FEATURE_NAMES
from features_ml import extract_clip_features as extract_base_features
from test_bench.deselection import features as _F

RANSAC_FEATURE_NAMES: list[str] = [
    "ransac_res_norm",
    "ransac_x_res",
    "ransac_y_res",
    "ransac_inlier_ratio",
    "ransac_is_inlier",
]

FEATURE_NAMES_V2: list[str] = BASE_FEATURE_NAMES + RANSAC_FEATURE_NAMES


def _fit_ransac_quadratic(
    t_rel: np.ndarray,
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    n_iter: int = 80,
    inlier_thresh: float = 0.035,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit a 2D quadratic trajectory (x(t), y(t)) via deterministic RANSAC."""
    n = len(t_rel)
    if n < 4:
        zeros = np.zeros(n, dtype=np.float32)
        ones = np.ones(n, dtype=np.float32)
        return zeros, zeros, zeros, 1.0, ones

    rng = np.random.default_rng(seed)
    A_all = np.column_stack([t_rel ** 2, t_rel, np.ones(n, dtype=np.float64)])

    best_inliers = None
    best_count = -1
    best_err_sum = float("inf")

    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        A_sub = A_all[idx]
        if abs(np.linalg.det(A_sub)) < 1e-10:
            continue
        try:
            cx = np.linalg.solve(A_sub, x_norm[idx])
            cy = np.linalg.solve(A_sub, y_norm[idx])
        except np.linalg.LinAlgError:
            continue

        x_pred = A_all @ cx
        y_pred = A_all @ cy
        res = np.hypot(x_pred - x_norm, y_pred - y_norm)
        inliers = res <= inlier_thresh
        count = int(inliers.sum())
        err_sum = float(res[inliers].sum()) if count > 0 else float("inf")

        if count > best_count or (count == best_count and err_sum < best_err_sum):
            best_count = count
            best_err_sum = err_sum
            best_inliers = inliers

    if best_inliers is None or best_count < 3:
        # Fallback to ordinary least squares
        cx, _, _, _ = np.linalg.lstsq(A_all, x_norm, rcond=None)
        cy, _, _, _ = np.linalg.lstsq(A_all, y_norm, rcond=None)
    else:
        # Refit on all inliers
        A_in = A_all[best_inliers]
        cx, _, _, _ = np.linalg.lstsq(A_in, x_norm[best_inliers], rcond=None)
        cy, _, _, _ = np.linalg.lstsq(A_in, y_norm[best_inliers], rcond=None)

    x_res = np.abs((A_all @ cx) - x_norm).astype(np.float32)
    y_res = np.abs((A_all @ cy) - y_norm).astype(np.float32)
    res_norm = np.hypot(x_res, y_res).astype(np.float32)
    is_inlier = (res_norm <= inlier_thresh).astype(np.float32)
    inlier_ratio = float(is_inlier.mean())
    return res_norm, x_res, y_res, inlier_ratio, is_inlier


def extract_clip_features_v2(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
) -> tuple[list[int], np.ndarray]:
    """Return ``(record_indices, X_v2)`` with 28 base + 5 RANSAC features."""
    orig_idx, X_base = extract_base_features(records, frame_size=frame_size)
    n = len(orig_idx)
    if n == 0:
        return [], np.zeros((0, len(FEATURE_NAMES_V2)), dtype=np.float32)

    w = float(frame_size[0]) if frame_size else 960.0
    h = float(frame_size[1]) if frame_size else 600.0

    frames = np.array([int(records[i]["frame"]) for i in orig_idx], dtype=np.float64)
    f0, f1 = frames[0], frames[-1]
    t_rel = (frames - f0) / max(1.0, f1 - f0)

    xs = np.array([float(_F.keypoint(records[i])[0]) / w for i in orig_idx], dtype=np.float64)
    ys = np.array([float(_F.keypoint(records[i])[1]) / h for i in orig_idx], dtype=np.float64)

    res_norm, x_res, y_res, inlier_ratio, is_inlier = _fit_ransac_quadratic(t_rel, xs, ys)
    X_ransac = np.column_stack([
        res_norm,
        x_res,
        y_res,
        np.full(n, inlier_ratio, dtype=np.float32),
        is_inlier,
    ])
    return orig_idx, np.hstack([X_base, X_ransac]).astype(np.float32)
