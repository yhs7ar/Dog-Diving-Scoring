"""Physics-based feature extraction (v5) with ablation-verified fixes over v4.

Winning upgrades over ``features_v4``:
  1. Confidence-gated RANSAC sampling (``tailset_conf >= 0.30`` pool when >= 6).
  2. Inlier-only LOO delta-RMSE (actually uses the RANSAC ``inliers`` mask).
  3. Inlier-gated ``apex_idx`` and ``_detect_takeoff_frame``.
  4. Unscaled ``theta_nt`` (radians, not scaled by ``nose_conf``) + ``np.unwrap``
     before ``dtheta_dt``.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

FEATURE_NAMES_V5: list[str] = [
    "box_conf", "tailset_conf", "x_norm", "y_norm", "t_norm", "dt_prev", "dt_next",
    "resid_px", "resid_x", "resid_y", "ransac_inlier", "loo_delta_rmse",
    "dx_forward", "dy_up", "backward_step_flag", "upward_jump_flag", "speed_ratio", "accel_mag",
    "is_pre_takeoff", "t_rel_takeoff",
    "nose_conf", "L_nt", "L_nt_med", "theta_nt", "theta_nt_med", "dtheta_dt",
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


def _detect_takeoff_frame(frames: np.ndarray, x: np.ndarray, y: np.ndarray, s_x: float) -> float:
    """Estimate takeoff frame via sustained forward motion + upward push."""
    n = len(frames)
    if n < 5:
        return float(frames[0]) if n > 0 else 0.0
    dt = np.maximum(1.0, np.diff(frames))
    dx_fwd = np.diff(x) * s_x / dt
    dy_up = -np.diff(y) / dt
    for i in range(n - 2):
        if dx_fwd[i] > 2.0 and dx_fwd[i + 1] > 2.0 and (dy_up[i] > 0.5 or dy_up[i + 1] > 0.5):
            return float(frames[i])
    return float(frames[0])


def detect_stationary_clusters(
    x: np.ndarray,
    y: np.ndarray,
    radius_px: float = 5.0,
    min_frames: int = 3,
) -> np.ndarray:
    """Return boolean mask of detections belonging to a stationary spatial cluster."""
    n = len(x)
    if n < min_frames:
        return np.zeros(n, dtype=bool)
    dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    return (dist <= radius_px).sum(axis=1) >= min_frames


def fit_ransac_parabola_conf_px(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    conf: np.ndarray,
    n_iter: int = 80,
    inlier_thresh_px: float = 25.0,
    seed: int = 42,
    non_stationary: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 2D parabola in pixel space via deterministic confidence-gated RANSAC."""
    n = len(t)
    if n < 4:
        z = np.zeros(n, dtype=np.float32)
        return z, z, z, np.ones(n, dtype=np.float32), np.ones(n, dtype=bool)
    ns_mask = np.ones(n, dtype=bool) if non_stationary is None else np.asarray(non_stationary, dtype=bool)
    pool = np.where((conf >= 0.30) & ns_mask)[0]
    if len(pool) < 6:
        pool = np.where(ns_mask)[0]
    if len(pool) < 3:
        pool = np.arange(n)
    score_mask = ns_mask if int(ns_mask.sum()) >= 3 else np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    A = np.column_stack([t ** 2, t, np.ones(n, dtype=np.float64)])
    best_inliers = None
    best_cnt = -1
    best_err = float("inf")
    for _ in range(n_iter):
        idx = rng.choice(pool, size=3, replace=False)
        A_sub = A[idx]
        if abs(np.linalg.det(A_sub)) < 1e-10:
            continue
        try:
            cx = np.linalg.solve(A_sub, x[idx])
            cy = np.linalg.solve(A_sub, y[idx])
        except np.linalg.LinAlgError:
            continue
        res = np.hypot((A @ cx) - x, (A @ cy) - y)
        inl = (res <= inlier_thresh_px) & score_mask
        cnt = int(inl.sum())
        err = float(res[inl].sum()) if cnt > 0 else float("inf")
        if cnt > best_cnt or (cnt == best_cnt and err < best_err):
            best_cnt = cnt
            best_err = err
            best_inliers = inl
    if best_inliers is None or best_cnt < 3:
        best_inliers = score_mask.copy()
    A_in = A[best_inliers]
    cx, _, _, _ = np.linalg.lstsq(A_in, x[best_inliers], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A_in, y[best_inliers], rcond=None)
    rx = np.abs((A @ cx) - x).astype(np.float32)
    ry = np.abs((A @ cy) - y).astype(np.float32)
    r = np.hypot(rx, ry).astype(np.float32)
    return r, rx, ry, (r <= inlier_thresh_px).astype(np.float32), best_inliers


def loo_delta_rmse_inliers(
    t: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    inliers: np.ndarray,
) -> np.ndarray:
    """Compute leave-one-out quadratic RMSE reduction over RANSAC inliers."""
    n = len(t)
    out = np.zeros(n, dtype=np.float32)
    idx_in = np.where(inliers)[0]
    if len(idx_in) < 5:
        return out
    A = np.column_stack([t ** 2, t, np.ones(n, dtype=np.float64)])
    A_in = A[idx_in]
    cx, _, _, _ = np.linalg.lstsq(A_in, x[idx_in], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A_in, y[idx_in], rcond=None)
    base_rmse = float(np.sqrt(np.mean(((A_in @ cx) - x[idx_in]) ** 2 + ((A_in @ cy) - y[idx_in]) ** 2)))
    for k, i in enumerate(idx_in):
        m = np.ones(len(idx_in), dtype=bool)
        m[k] = False
        sub = idx_in[m]
        cx_m, _, _, _ = np.linalg.lstsq(A[sub], x[sub], rcond=None)
        cy_m, _, _, _ = np.linalg.lstsq(A[sub], y[sub], rcond=None)
        rmse_m = float(np.sqrt(np.mean(((A[sub] @ cx_m) - x[sub]) ** 2 + ((A[sub] @ cy_m) - y[sub]) ** 2)))
        out[i] = float(base_rmse - rmse_m)
    return out


def extract_clip_features_v5(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
) -> tuple[list[int], np.ndarray]:
    """Extract 26 v5 physics-based features for all valid tailset frames."""
    valid_idx = [
        i for i, r in enumerate(records)
        if r.get("tailset") is not None and len(r["tailset"]) >= 2
    ]
    valid_idx.sort(key=lambda i: int(records[i].get("frame", i)))
    n = len(valid_idx)
    if n == 0:
        return [], np.zeros((0, len(FEATURE_NAMES_V5)), dtype=np.float32)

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

    t64 = t_norm.astype(np.float64)
    stat_mask = detect_stationary_clusters(x, y)
    non_stat = ~stat_mask
    resid_px, resid_x, resid_y, ransac_inl, inl_mask = fit_ransac_parabola_conf_px(
        t64, x, y, tail_conf, non_stationary=non_stat
    )
    loo_rmse = loo_delta_rmse_inliers(t64, x, y, inl_mask)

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
            vx, vy = np.gradient(x, frames), np.gradient(y, frames)
            accel_mag = np.hypot(np.gradient(vx, frames), np.gradient(vy, frames)).astype(np.float32)
    ns_speeds = speed[1:][non_stat[1:]] if n > 1 and non_stat[1:].any() else speed[1:]
    med_speed = float(np.median(ns_speeds)) if len(ns_speeds) > 0 else 1.0
    speed_ratio = (speed / max(1e-3, med_speed)).astype(np.float32)

    active_inl = inl_mask & non_stat
    if active_inl.sum() >= 3:
        in_idx = np.where(active_inl)[0]
        apex_idx = int(in_idx[int(np.argmin(y[in_idx]))])
        t_takeoff = _detect_takeoff_frame(frames[in_idx], x[in_idx], y[in_idx], s_x)
    elif inl_mask.sum() >= 3:
        in_idx = np.where(inl_mask)[0]
        apex_idx = int(in_idx[int(np.argmin(y[in_idx]))])
        t_takeoff = _detect_takeoff_frame(frames[in_idx], x[in_idx], y[in_idx], s_x)
    elif non_stat.sum() >= 3:
        ns_idx = np.where(non_stat)[0]
        apex_idx = int(ns_idx[int(np.argmin(y[ns_idx]))])
        t_takeoff = _detect_takeoff_frame(frames[ns_idx], x[ns_idx], y[ns_idx], s_x)
    else:
        apex_idx = int(np.argmin(y)) if n > 0 else 0
        t_takeoff = _detect_takeoff_frame(frames, x, y, s_x)

    post_apex = np.arange(n) > apex_idx
    backward_flag = (dx_fwd < -8.0).astype(np.float32)
    upward_flag = ((dy_up > 12.0) & post_apex).astype(np.float32)
    is_pre_takeoff = (frames < t_takeoff).astype(np.float32)
    t_rel_takeoff = ((frames - t_takeoff) / span).astype(np.float32)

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
                theta_nt[k] = float(np.arctan2(dy_nt, dx_nt * s_x))
                nose_valid[k] = True
    L_nt_med = _rolling_median(L_nt, nose_valid, win=5)
    theta_nt_med = _rolling_median(theta_nt, nose_valid, win=5)
    if n > 1:
        th_unw = np.unwrap(theta_nt_med.astype(np.float64)).astype(np.float32)
        dtheta_dt = np.gradient(th_unw, frames).astype(np.float32)
    else:
        dtheta_dt = np.zeros(n, dtype=np.float32)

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
