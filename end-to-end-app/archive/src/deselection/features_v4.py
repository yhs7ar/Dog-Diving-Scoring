"""Physics-based feature extraction (v4) for pipeline_v4 deselection.

Implements all four physics-based feature pillars strictly from raw
``detections_v4.json`` records (no label leakage):
  1. Trajectory-Residual Deselection (RANSAC 2D parabola + LOO delta-RMSE)
  2. Consecutive-Point Kinematic Invariants (forward step, upward jump, speed/accel)
  3. Jump-Onset / Two-Inflection Segmentation (takeoff frame & pre-takeoff flag)
  4. Noisy Nose-to-Tailset Posture & Water-Entry (rolling-median pitch & dtheta/dt)
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

FEATURE_NAMES_V4: list[str] = [
    # Base detection & normalized position
    "box_conf",
    "tailset_conf",
    "x_norm",
    "y_norm",
    "t_norm",
    "dt_prev",
    "dt_next",
    # Pillar 1: Trajectory-Residual Deselection
    "resid_px",
    "resid_x",
    "resid_y",
    "ransac_inlier",
    "loo_delta_rmse",
    # Pillar 2: Consecutive-Point Kinematic Invariants
    "dx_forward",
    "dy_up",
    "backward_step_flag",
    "upward_jump_flag",
    "speed_ratio",
    "accel_mag",
    # Pillar 3: Jump-Onset / Two-Inflection Segmentation
    "is_pre_takeoff",
    "t_rel_takeoff",
    # Pillar 4: Noisy Nose-to-Tailset Posture & Water-Entry
    "nose_conf",
    "L_nt",
    "L_nt_med",
    "theta_nt",
    "theta_nt_med",
    "dtheta_dt",
]


def _rolling_median(arr: np.ndarray, valid: np.ndarray, win: int = 5) -> np.ndarray:
    """Compute rolling median over valid entries within a window of size ``win``."""
    n = len(arr)
    out = np.zeros(n, dtype=np.float32)
    half = win // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        vals = arr[lo:hi][valid[lo:hi]]
        if len(vals) > 0:
            out[i] = float(np.median(vals))
    return out


def _fit_ransac_parabola_px(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    n_iter: int = 80,
    inlier_thresh_px: float = 25.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 2D parabola (x(t), y(t)) in pixel space via deterministic RANSAC."""
    n = len(t)
    if n < 4:
        z = np.zeros(n, dtype=np.float32)
        return z, z, z, np.ones(n, dtype=np.float32), np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    A = np.column_stack([t ** 2, t, np.ones(n, dtype=np.float64)])
    best_inliers = None
    best_cnt = -1
    best_err = float("inf")
    for _ in range(n_iter):
        idx = rng.choice(n, size=3, replace=False)
        A_sub = A[idx]
        if abs(np.linalg.det(A_sub)) < 1e-10:
            continue
        try:
            cx = np.linalg.solve(A_sub, x[idx])
            cy = np.linalg.solve(A_sub, y[idx])
        except np.linalg.LinAlgError:
            continue
        res = np.hypot((A @ cx) - x, (A @ cy) - y)
        inl = res <= inlier_thresh_px
        cnt = int(inl.sum())
        err = float(res[inl].sum()) if cnt > 0 else float("inf")
        if cnt > best_cnt or (cnt == best_cnt and err < best_err):
            best_cnt = cnt
            best_err = err
            best_inliers = inl
    if best_inliers is None or best_cnt < 3:
        best_inliers = np.ones(n, dtype=bool)
    A_in = A[best_inliers]
    cx, _, _, _ = np.linalg.lstsq(A_in, x[best_inliers], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A_in, y[best_inliers], rcond=None)
    rx = np.abs((A @ cx) - x).astype(np.float32)
    ry = np.abs((A @ cy) - y).astype(np.float32)
    r = np.hypot(rx, ry).astype(np.float32)
    inl_f = (r <= inlier_thresh_px).astype(np.float32)
    return r, rx, ry, inl_f, best_inliers


def _loo_delta_rmse(t: np.ndarray, x: np.ndarray, y: np.ndarray, inliers: np.ndarray) -> np.ndarray:
    """Compute leave-one-out RMSE improvement when each point is removed."""
    n = len(t)
    out = np.zeros(n, dtype=np.float32)
    if n < 5:
        return out
    A = np.column_stack([t ** 2, t, np.ones(n, dtype=np.float64)])
    cx, _, _, _ = np.linalg.lstsq(A, x, rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    base_rmse = float(np.sqrt(np.mean(((A @ cx) - x) ** 2 + ((A @ cy) - y) ** 2)))
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        A_m = A[mask]
        cx_m, _, _, _ = np.linalg.lstsq(A_m, x[mask], rcond=None)
        cy_m, _, _, _ = np.linalg.lstsq(A_m, y[mask], rcond=None)
        rmse_m = float(np.sqrt(np.mean(((A_m @ cx_m) - x[mask]) ** 2 + ((A_m @ cy_m) - y[mask]) ** 2)))
        out[i] = float(base_rmse - rmse_m)
    return out


def _detect_takeoff_frame(frames: np.ndarray, x: np.ndarray, y: np.ndarray, s_x: float) -> float:
    """Estimate takeoff frame via sustained forward motion + upward/parabolic transition."""
    n = len(frames)
    if n < 5:
        return float(frames[0]) if n > 0 else 0.0
    dt = np.maximum(1.0, np.diff(frames))
    dx_fwd = np.diff(x) * s_x / dt
    dy_up = -np.diff(y) / dt
    # Find first index where dog moves forward & upward, or apex-preceding push
    for i in range(n - 2):
        if dx_fwd[i] > 2.0 and dx_fwd[i + 1] > 2.0 and (dy_up[i] > 0.5 or dy_up[i + 1] > 0.5):
            return float(frames[i])
    return float(frames[0])


def extract_clip_features_v4(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
) -> tuple[list[int], np.ndarray]:
    """Extract 26 physics-based features for all valid tailset frames in ``records``."""
    valid_idx = [
        i for i, r in enumerate(records)
        if r.get("tailset") is not None and len(r["tailset"]) >= 2
    ]
    valid_idx.sort(key=lambda i: int(records[i].get("frame", i)))
    n = len(valid_idx)
    if n == 0:
        return [], np.zeros((0, len(FEATURE_NAMES_V4)), dtype=np.float32)

    w = float(frame_size[0]) if frame_size else 960.0
    h = float(frame_size[1]) if frame_size else 600.0
    frames = np.array([int(records[i].get("frame", i)) for i in valid_idx], dtype=np.float64)
    f0, f1 = frames[0], frames[-1]
    span = max(1.0, f1 - f0)
    t_norm = ((frames - f0) / span).astype(np.float32)

    x = np.array([float(records[i]["tailset"][0]) for i in valid_idx], dtype=np.float64)
    y = np.array([float(records[i]["tailset"][1]) for i in valid_idx], dtype=np.float64)
    box_conf = np.array([float(records[i].get("box_conf", 0.0)) for i in valid_idx], dtype=np.float32)
    tail_conf = np.array([
        float(records[i]["tailset"][2]) if len(records[i]["tailset"]) > 2 else 0.0
        for i in valid_idx
    ], dtype=np.float32)

    dt_prev = np.ones(n, dtype=np.float32)
    dt_next = np.ones(n, dtype=np.float32)
    if n > 1:
        dt_prev[1:] = np.maximum(1.0, np.diff(frames)).astype(np.float32)
        dt_next[:-1] = np.maximum(1.0, np.diff(frames)).astype(np.float32)

    # Pillar 1: Trajectory-Residual Deselection
    resid_px, resid_x, resid_y, ransac_inl, inl_mask = _fit_ransac_parabola_px(t_norm.astype(np.float64), x, y)
    loo_rmse = _loo_delta_rmse(t_norm.astype(np.float64), x, y, inl_mask)

    # Pillar 2: Consecutive-Point Kinematic Invariants
    x_in = x[inl_mask] if inl_mask.sum() >= 2 else x
    s_x = 1.0 if (len(x_in) < 2 or x_in[-1] >= x_in[0]) else -1.0
    dx_fwd = np.zeros(n, dtype=np.float32)
    dy_up = np.zeros(n, dtype=np.float32)
    speed = np.zeros(n, dtype=np.float32)
    accel_mag = np.zeros(n, dtype=np.float32)
    if n > 1:
        dx_fwd[1:] = ((np.diff(x) * s_x) / dt_prev[1:]).astype(np.float32)
        dy_up[1:] = ((-np.diff(y)) / dt_prev[1:]).astype(np.float32)
        speed[1:] = (np.hypot(np.diff(x), np.diff(y)) / dt_prev[1:]).astype(np.float32)
        if n > 2:
            vx = np.gradient(x, frames)
            vy = np.gradient(y, frames)
            ax = np.gradient(vx, frames)
            ay = np.gradient(vy, frames)
            accel_mag = np.hypot(ax, ay).astype(np.float32)
    med_speed = float(np.median(speed[1:])) if n > 1 else 1.0
    speed_ratio = (speed / max(1e-3, med_speed)).astype(np.float32)
    apex_idx = int(np.argmin(y)) if n > 0 else 0
    post_apex = np.arange(n) > apex_idx
    backward_flag = (dx_fwd < -8.0).astype(np.float32)
    upward_flag = ((dy_up > 12.0) & post_apex).astype(np.float32)

    # Pillar 3: Jump-Onset / Two-Inflection Segmentation
    t_takeoff = _detect_takeoff_frame(frames, x, y, s_x)
    is_pre_takeoff = (frames < t_takeoff).astype(np.float32)
    t_rel_takeoff = ((frames - t_takeoff) / span).astype(np.float32)

    # Pillar 4: Noisy Nose-to-Tailset Posture & Water-Entry Features
    nose_conf = np.zeros(n, dtype=np.float32)
    L_nt = np.zeros(n, dtype=np.float32)
    theta_nt = np.zeros(n, dtype=np.float32)
    nose_valid = np.zeros(n, dtype=bool)
    for k, i in enumerate(valid_idx):
        ns = records[i].get("nose")
        if ns is not None and len(ns) >= 2:
            nc = float(ns[2]) if len(ns) > 2 else 0.5
            nose_conf[k] = nc
            if nc >= 0.15:
                dx_nt = float(ns[0]) - x[k]
                dy_nt = float(ns[1]) - y[k]
                L_nt[k] = float(np.hypot(dx_nt, dy_nt))
                theta_nt[k] = float(np.arctan2(dy_nt, dx_nt * s_x)) * nc
                nose_valid[k] = True
    L_nt_med = _rolling_median(L_nt, nose_valid, win=5)
    theta_nt_med = _rolling_median(theta_nt, nose_valid, win=5)
    dtheta_dt = np.gradient(theta_nt_med, frames).astype(np.float32) if n > 1 else np.zeros(n, dtype=np.float32)

    X = np.column_stack([
        box_conf, tail_conf, (x / w).astype(np.float32), (y / h).astype(np.float32),
        t_norm, dt_prev, dt_next,
        resid_px, resid_x, resid_y, ransac_inl, loo_rmse,
        dx_fwd, dy_up, backward_flag, upward_flag, speed_ratio, accel_mag,
        is_pre_takeoff, t_rel_takeoff,
        nose_conf, L_nt, L_nt_med, theta_nt, theta_nt_med, dtheta_dt,
    ]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return valid_idx, X
