"""Ref0-free per-point feature extraction for ML deselection.

Computes chronological trajectory-order features from first detection to last
detection in a clip, with zero ground-truth or ref0 leakage.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from test_bench.deselection import features as _F

FEATURE_NAMES: list[str] = [
    "box_conf",
    "kp_conf",
    "has_tailset",
    "has_nose",
    "nose_tail_dist_norm",
    "x_norm",
    "y_norm",
    "frame_rel",
    "idx_rel",
    "n_pts_clip",
    "dt_prev",
    "dt_next",
    "dx_prev",
    "dy_prev",
    "speed_prev",
    "dx_next",
    "dy_next",
    "speed_next",
    "vx_diff",
    "vy_diff",
    "dir_cos",
    "dx_sign_consistent",
    "local_x_std_5",
    "local_y_std_5",
    "n_near_10px",
    "n_near_20px",
    "min_dist_other_px",
    "mean_dist_k3_px",
]


def extract_clip_features(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
) -> tuple[list[int], np.ndarray]:
    """Return ``(record_indices, X)`` for all detected points in ``records``.

    ``records`` is the clip's ``detections.json`` list. Only records with a
    valid keypoint (``tailset`` or ``nose``) are included, sorted in
    chronological frame order.
    """
    w = float(frame_size[0]) if frame_size else 960.0
    h = float(frame_size[1]) if frame_size else 600.0
    diag = math.hypot(w, h)

    pts: list[tuple[int, int, dict[str, Any], list[float]]] = []
    for orig_idx, rec in enumerate(records):
        kp = _F.keypoint(rec)
        if kp is None:
            continue
        pts.append((int(rec["frame"]), orig_idx, rec, kp))

    pts.sort(key=lambda t: t[0])
    n = len(pts)
    if n == 0:
        return [], np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    frames = np.array([t[0] for t in pts], dtype=np.float64)
    xs = np.array([float(t[3][0]) for t in pts], dtype=np.float64)
    ys = np.array([float(t[3][1]) for t in pts], dtype=np.float64)
    x_norms = xs / w
    y_norms = ys / h

    f0, f1 = frames[0], frames[-1]
    f_span = max(1.0, f1 - f0)

    # Pairwise spatial distances in pixels for stationary-cluster features
    dx_mat = xs[:, None] - xs[None, :]
    dy_mat = ys[:, None] - ys[None, :]
    dist_mat = np.hypot(dx_mat, dy_mat)
    np.fill_diagonal(dist_mat, np.inf)

    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    for i in range(n):
        frame, _, rec, kp = pts[i]
        box_conf = float(rec.get("box_conf") or 0.0)
        kp_conf = float(kp[2]) if len(kp) > 2 else 0.0
        ts = _F.tailset(rec)
        ns = _F.nose(rec)
        has_ts = 1.0 if ts is not None else 0.0
        has_ns = 1.0 if ns is not None else 0.0
        nt_dist = (
            math.hypot(float(ts[0]) - float(ns[0]), float(ts[1]) - float(ns[1])) / diag
            if (ts is not None and ns is not None)
            else -1.0
        )

        frame_rel = (frame - f0) / f_span
        idx_rel = i / max(1, n - 1)

        if i > 0:
            dt_prev = max(1.0, frames[i] - frames[i - 1])
            dx_prev = x_norms[i] - x_norms[i - 1]
            dy_prev = y_norms[i] - y_norms[i - 1]
            vx_prev = dx_prev / dt_prev
            vy_prev = dy_prev / dt_prev
            speed_prev = math.hypot(vx_prev, vy_prev)
        else:
            dt_prev, dx_prev, dy_prev, vx_prev, vy_prev, speed_prev = -1.0, 0.0, 0.0, 0.0, 0.0, 0.0

        if i < n - 1:
            dt_next = max(1.0, frames[i + 1] - frames[i])
            dx_next = x_norms[i + 1] - x_norms[i]
            dy_next = y_norms[i + 1] - y_norms[i]
            vx_next = dx_next / dt_next
            vy_next = dy_next / dt_next
            speed_next = math.hypot(vx_next, vy_next)
        else:
            dt_next, dx_next, dy_next, vx_next, vy_next, speed_next = -1.0, 0.0, 0.0, 0.0, 0.0, 0.0

        if 0 < i < n - 1:
            vx_diff = vx_next - vx_prev
            vy_diff = vy_next - vy_prev
            n_prev = math.hypot(dx_prev, dy_prev)
            n_next = math.hypot(dx_next, dy_next)
            dir_cos = (dx_prev * dx_next + dy_prev * dy_next) / (n_prev * n_next) if (n_prev > 1e-9 and n_next > 1e-9) else 0.0
            dx_sign_cons = 1.0 if (dx_prev * dx_next > 0) else 0.0
        else:
            vx_diff, vy_diff, dir_cos, dx_sign_cons = 0.0, 0.0, 0.0, 0.0

        lo = max(0, i - 2)
        hi = min(n, i + 3)
        local_x_std = float(np.std(x_norms[lo:hi]))
        local_y_std = float(np.std(y_norms[lo:hi]))

        dists = dist_mat[i]
        n_near_10 = float(np.sum(dists <= 10.0))
        n_near_20 = float(np.sum(dists <= 20.0))
        min_dist = float(np.min(dists)) if n > 1 else 9999.0
        finite_dists = np.sort(dists[np.isfinite(dists)])
        mean_k3 = float(np.mean(finite_dists[:3])) if len(finite_dists) > 0 else 9999.0

        X[i] = [
            box_conf,
            kp_conf,
            has_ts,
            has_ns,
            nt_dist,
            x_norms[i],
            y_norms[i],
            frame_rel,
            idx_rel,
            float(n),
            dt_prev,
            dt_next,
            dx_prev,
            dy_prev,
            speed_prev,
            dx_next,
            dy_next,
            speed_next,
            vx_diff,
            vy_diff,
            dir_cos,
            dx_sign_cons,
            local_x_std,
            local_y_std,
            n_near_10,
            n_near_20,
            min_dist,
            mean_k3,
        ]

    orig_indices = [t[1] for t in pts]
    return orig_indices, X
