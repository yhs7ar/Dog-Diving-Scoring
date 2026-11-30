"""Run chaining and run classification — moved verbatim from ``out/audit_deselection.py`` (M0).

``out/audit_deselection.py`` imports these so its CSV stays **byte-identical** to the
M0 artifact (D1 gate).  Changing a constant here changes the audit; the values are the
plan's (§3 F7) and are not tunable per clip.

Runs are chained in time (frame gap <= ``MAX_GAP``) AND space (inter-frame jump <=
``MAX_JUMP``) so a detector switch between two different objects never merges into one run.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

MAX_GAP = 10          # frames — max temporal gap inside a run
MAX_JUMP = 40.0       # px — max inter-frame jump inside a run (track switch)
RUN_N_MIN = 3         # points — minimum to call a run a coherent track
RMS_PX_MAX = 20.0     # px — time-domain track RMS above which a run is scattered
SPAN_PX = 20.0        # px — x & y span below which a run is 'stationary'
WATER_Y_FRAC = 0.5    # mean_y / H above which a run is in the water/entry region


def track_rms(frames: Sequence[float], xs: Sequence[float], ys: Sequence[float]) -> float:
    """Combined px RMS of linear (x(t), y(t)) fits — 'how smoothly the run moves'."""
    t = np.asarray(frames, float)
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    n = len(t)
    if n < 2:
        return 0.0
    cx = np.polyfit(t, xs, 1)
    cy = np.polyfit(t, ys, 1)
    rx = xs - np.polyval(cx, t)
    ry = ys - np.polyval(cy, t)
    return float(np.sqrt(np.mean(rx ** 2 + ry ** 2)))


def group_runs(pts: Sequence[tuple]) -> list[list[tuple]]:
    """``pts``: ``(frame, x, y, conf)`` frame-sorted.  Chained in time AND space."""
    runs: list[list[tuple]] = []
    for f, x, y, conf in pts:
        if not runs:
            runs.append([(f, x, y, conf)])
            continue
        last = runs[-1][-1]
        d = ((x - last[1]) ** 2 + (y - last[2]) ** 2) ** 0.5
        if f - last[0] <= MAX_GAP and d <= MAX_JUMP:
            runs[-1].append((f, x, y, conf))
        else:
            runs.append([(f, x, y, conf)])
    return runs


def classify_run(run: Sequence[tuple], frame_height: float):
    """Return ``(coherence, motion, region, stats)`` for a run of ``(frame, x, y, conf)``."""
    frames = [r[0] for r in run]
    xs = [r[1] for r in run]
    ys = [r[2] for r in run]
    n = len(run)
    rms = track_rms(frames, xs, ys)
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    mean_y = sum(ys) / n
    net_dy = ys[-1] - ys[0]

    coherent = "coherent" if (n >= RUN_N_MIN) and (rms <= RMS_PX_MAX) else "scattered"
    if x_span < SPAN_PX and y_span < SPAN_PX:
        motion = "stationary"
    elif y_span >= SPAN_PX and net_dy > 0:
        motion = "descending"   # moving down the frame (toward water)
    elif x_span >= SPAN_PX:
        motion = "horizontal"
    else:
        motion = "slow"
    region = "water" if mean_y / frame_height > WATER_Y_FRAC else "dock"
    stats = dict(n=n, rms_px=round(rms, 1), x_span=round(x_span, 1),
                 y_span=round(y_span, 1), mean_y_frac=round(mean_y / frame_height, 2))
    return coherent, motion, region, stats


def run_stats(pts: Sequence[tuple], frame_height: float) -> list[dict]:
    """Every run of ``pts`` with its classification (``frame0``/``frame1`` inclusive)."""
    out: list[dict] = []
    for i, run in enumerate(group_runs(pts)):
        coh, motion, region, stats = classify_run(run, frame_height)
        out.append({"run_index": i, "run": run, "frame0": run[0][0], "frame1": run[-1][0],
                    "coherence": coh, "motion": motion, "region": region, "stats": stats})
    return out
