"""M1 (T4) selection-sweep analysis + holdout split.

Reads the selection-sweep run (all 5 selections x 6 n_points, method traj_1_2),
computes per-clip / per-selection best-config error, builds the stratified
train/holdout split (camera x baseline-error tertile), persists it for reuse by
M2+, and prints the per-selection + per-tertile table the M1 gate requires.

Baseline = selection `last_n` (the current default); clip error for tertiles =
the clip's minimum score_error_in across `last_n` n_points (matches ROADMAP-v2
§1A "best err_in").
"""
from __future__ import annotations

import json
import random
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "analyzed-clips" / "results" / "2026-11-24T18-30-10.json"
SPLIT_OUT = REPO / "out" / "holdout_split.json"
SELECTIONS = ("all", "last_n", "top_kp_conf_n", "flight_run_only", "ransac_inliers")


def camera_of(clip_id: str) -> str:
    return "camera1" if clip_id.endswith("_camera1") else "camera0"


def main() -> None:
    run = json.loads(RUN.read_text())
    rows = run["rows"]

    # Per clip: {selection: [errors across n_points]}
    per_clip: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        cid = row["clip_id"]
        per_clip[cid] = {s: [] for s in SELECTIONS}
        for r in row["runs"]:
            e = r.get("score_error_in")
            if e is None:
                continue
            per_clip[cid][r["selection"]].append(e)

    # Baseline (last_n) best-config error per clip -> tertile bucketing.
    clip_err = {
        cid: min(per_clip[cid]["last_n"]) if per_clip[cid]["last_n"] else None
        for cid in per_clip
    }
    errs = sorted(clip_err[cid] for cid in clip_err if clip_err[cid] is not None)
    n = len(errs)
    t1, t2 = errs[n // 3], errs[2 * n // 3]

    def tertile(e: float) -> int:
        if e <= t1:
            return 0
        if e <= t2:
            return 1
        return 2

    # Stratified split: camera x tertile, ~72/28 with a fixed seed.
    rng = random.Random(20261124)
    groups: dict[tuple[str, int], list[str]] = {}
    for cid, e in clip_err.items():
        if e is None:
            continue
        groups.setdefault((camera_of(cid), tertile(e)), []).append(cid)

    train, holdout = [], []
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        k = max(1, round(len(ids) * 0.28))
        holdout.extend(ids[:k])
        train.extend(ids[k:])

    split = {"seed": 20261124, "train": sorted(train), "holdout": sorted(holdout)}
    SPLIT_OUT.write_text(json.dumps(split, indent=2) + "\n")
    print(f"split persisted -> {SPLIT_OUT.name}  train={len(train)} holdout={len(holdout)}")

    # Helper: per-clip best-config error for a selection.
    def best(clip_list: list[str], sel: str) -> list[float]:
        out = []
        for cid in clip_list:
            if per_clip[cid][sel]:
                out.append(min(per_clip[cid][sel]))
        return out

    def row(vals: list[float]) -> str:
        if not vals:
            return "   n/a"
        return f"mean={st.mean(vals):7.2f}  med={st.median(vals):7.2f}  max={max(vals):8.2f}  n={len(vals)}"

    print("\n=== best-config error (min over n_points), all 83 clips ===")
    all_ids = list(clip_err)
    for s in SELECTIONS:
        print(f"{s:16s} {row(best(all_ids, s))}")

    print("\n=== train ===")
    for s in SELECTIONS:
        print(f"{s:16s} {row(best(train, s))}")
    print("\n=== holdout ===")
    for s in SELECTIONS:
        print(f"{s:16s} {row(best(holdout, s))}")

    print("\n=== per-tertile (best-config mean per selection), all clips ===")
    tertile_ids = {0: [], 1: [], 2: []}
    for cid, e in clip_err.items():
        if e is not None:
            tertile_ids[tertile(e)].append(cid)
    print(f"tertile boundaries (best last_n err_in): <= {t1:.2f} | <= {t2:.2f} | > {t2:.2f}")
    header = f"{'selection':16s} " + "  ".join(f"T{t}[n={len(tertile_ids[t])}]" for t in range(3))
    print(header)
    for s in SELECTIONS:
        cells = []
        for t in range(3):
            vals = best(tertile_ids[t], s)
            cells.append(f"{st.mean(vals):7.2f}" if vals else "   n/a")
        print(f"{s:16s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
