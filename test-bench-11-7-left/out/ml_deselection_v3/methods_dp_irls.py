"""Ref0-free Viterbi DP and IRLS Parabolic Fit deselection methods (v3)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from test_bench.deselection import features as _F


def _extract_sorted_points(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (orig_indices, frames, x_norm, y_norm, conf) sorted by frame."""
    w = float(frame_size[0]) if frame_size else 960.0
    h = float(frame_size[1]) if frame_size else 600.0
    items: list[tuple[int, int, float, float, float]] = []
    for i, r in enumerate(records):
        kp = _F.keypoint(r)
        if kp is None:
            continue
        conf = float(kp[2]) if len(kp) > 2 else float(r.get("conf", 0.5))
        items.append((i, int(r["frame"]), float(kp[0]) / w, float(kp[1]) / h, conf))
    items.sort(key=lambda t: t[1])
    if not items:
        empty_f = np.zeros(0, dtype=np.float64)
        return [], empty_f, empty_f, empty_f, empty_f
    orig_idx = [t[0] for t in items]
    frames = np.array([t[1] for t in items], dtype=np.float64)
    xs = np.array([t[2] for t in items], dtype=np.float64)
    ys = np.array([t[3] for t in items], dtype=np.float64)
    confs = np.array([t[4] for t in items], dtype=np.float64)
    return orig_idx, frames, xs, ys, confs


def viterbi_dp_deselect(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
    node_reward: float = 1.0,
    gap_penalty: float = 0.08,
    rev_penalty: float = 2.5,
    accel_penalty: float = 12.0,
    conf_penalty: float = 0.5,
    min_points: int = 5,
) -> tuple[list[int], np.ndarray]:
    """Chronological DAG shortest-path deselection with minimum-points floor."""
    orig_idx, frames, xs, ys, confs = _extract_sorted_points(records, frame_size)
    n = len(orig_idx)
    if n == 0:
        return [], np.zeros(0, dtype=bool)
    if n <= min_points:
        return orig_idx, np.ones(n, dtype=bool)

    # Estimate dominant x-direction from overall median step
    dx_all = np.diff(xs)
    dom_dir = 1.0 if np.median(dx_all) >= 0 else -1.0

    # DP state: best_cost[i] = min cost of path ending at node i
    # parent[i] = previous node index (-1 if start)
    best_cost = np.full(n, np.inf, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int32)

    for i in range(n):
        # Starting at i
        best_cost[i] = -node_reward + conf_penalty * (1.0 - confs[i])

    for j in range(1, n):
        for i in range(j):
            dt = frames[j] - frames[i]
            if dt <= 0:
                continue
            dx = xs[j] - xs[i]
            dy = ys[j] - ys[i]
            vx = dx / dt
            vy = dy / dt

            cost = gap_penalty * max(0.0, dt - 1.0)
            if dx * dom_dir < -0.005:
                cost += rev_penalty * abs(dx) * 10.0

            p = parent[i]
            if p >= 0:
                dt_prev = max(1.0, frames[i] - frames[p])
                vx_prev = (xs[i] - xs[p]) / dt_prev
                vy_prev = (ys[i] - ys[p]) / dt_prev
                ax = (vx - vx_prev) / max(1.0, 0.5 * (dt + dt_prev))
                ay = (vy - vy_prev) / max(1.0, 0.5 * (dt + dt_prev))
                cost += accel_penalty * (ax * ax + ay * ay)

            cand = best_cost[i] + cost - node_reward + conf_penalty * (1.0 - confs[j])
            if cand < best_cost[j]:
                best_cost[j] = cand
                parent[j] = i

    # Backtrack from best end node
    end_idx = int(np.argmin(best_cost))
    keep = np.zeros(n, dtype=bool)
    cur = end_idx
    while cur >= 0:
        keep[cur] = True
        cur = int(parent[cur])

    if int(keep.sum()) < min_points:
        # Floor: keep top-min_points by confidence
        top_idx = np.argsort(-confs)[:min_points]
        keep[top_idx] = True

    return orig_idx, keep


def irls_parabolic_deselect(
    records: Sequence[dict[str, Any]],
    frame_size: Sequence[int] = (960, 600),
    loss: str = "tukey",
    c_scale: float = 4.685,
    weight_thresh: float = 0.25,
    n_iter: int = 15,
    min_points: int = 5,
) -> tuple[list[int], np.ndarray]:
    """Ref0-free 2D ballistic/quadratic IRLS (Huber or Tukey Biweight) deselection."""
    orig_idx, frames, xs, ys, _ = _extract_sorted_points(records, frame_size)
    n = len(orig_idx)
    if n == 0:
        return [], np.zeros(0, dtype=bool)
    if n <= min_points:
        return orig_idx, np.ones(n, dtype=bool)

    f0, f1 = frames[0], frames[-1]
    t = (frames - f0) / max(1.0, f1 - f0)
    A = np.column_stack([t ** 2, t, np.ones(n, dtype=np.float64)])
    w = np.ones(n, dtype=np.float64)

    for _ in range(n_iter):
        W_sqrt = np.sqrt(w)[:, None]
        Aw = A * W_sqrt
        xw = xs * np.sqrt(w)
        yw = ys * np.sqrt(w)
        cx, _, _, _ = np.linalg.lstsq(Aw, xw, rcond=None)
        cy, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)

        res = np.hypot(A @ cx - xs, A @ cy - ys)
        mad = float(np.median(res)) / 0.6745
        scale = max(mad, 1e-4)
        u = res / scale

        if loss == "huber":
            k = c_scale
            w_new = np.where(u <= k, 1.0, k / np.maximum(u, 1e-12))
        else:
            # Tukey biweight
            c = c_scale
            w_new = np.where(u < c, (1.0 - (u / c) ** 2) ** 2, 0.0)

        if np.max(np.abs(w_new - w)) < 1e-4:
            w = w_new
            break
        w = w_new

    keep = w >= weight_thresh
    if int(keep.sum()) < min_points:
        top_idx = np.argsort(-w)[:min_points]
        keep[top_idx] = True

    return orig_idx, keep
