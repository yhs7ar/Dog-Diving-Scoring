"""M3 (T5) analysis: residual-rejection sweep vs traj_1_2 baseline, on train/holdout.

Loads the M3 run, groups cells by resid_reject_px, and applies ROADMAP-v2 §4.3
acceptance criteria (mean down, median down, max not >10% worse, no <=2in clip
regresses past 15in) separately on train and holdout.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RUN = "analyzed-clips/results/2026-11-24T19-21-18.json"
SPLIT = json.loads(Path("out/holdout_split.json").read_text())
HOLDOUT = set(SPLIT["holdout"])
N_POINTS = [4, 6, 8, 12, 20, "all"]

data = json.loads(Path(RUN).read_text())
methods = data["config"]["methods"]

# index -> resid_reject_px (None = off)
th_by_idx = [m.get("resid_reject_px") for m in methods]

# collect cells: (th, clip, score_error_in, status)
cells = []
for row in data["rows"]:
    cid = row["clip_id"]
    for i, run in enumerate(row["runs"]):
        cells.append((th_by_idx[i], cid, run.get("score_error_in"), run["score"]["status"]))

def stats(rows):
    errs = sorted(r[2] for r in rows if r[2] is not None)
    if not errs:
        return (0, None, None, None)
    mean = sum(errs) / len(errs)
    med = statistics.median(errs)
    return (len(errs), mean, med, errs[-1])

def clip_best(rows):
    """min score_error_in over n_points per clip (None -> no scored config)."""
    best = {}
    for th, cid, err, status in rows:
        if err is None:
            continue
        best[cid] = min(best.get(cid, float("inf")), err)
    return best

print(f"{'th':>5} | {'split':<8} | {'n':>4} | {'mean':>7} | {'med':>6} | {'max':>7}")
print("-" * 50)
base_train_rows = [r for r in cells if r[0] is None and r[1] not in HOLDOUT]
base_hold_rows  = [r for r in cells if r[0] is None and r[1] in HOLDOUT]
base_best = clip_best(cells if False else [r for r in cells if r[0] is None])

for th in sorted({t for t in th_by_idx}, key=lambda t: (t is None, t or 0)):
    if th is None:
        continue
    for label, split_fn in (("train", lambda c: c not in HOLDOUT),
                            ("holdout", lambda c: c in HOLDOUT)):
        rows = [r for r in cells if r[0] == th and split_fn(r[1])]
        n, mean, med, mx = stats(rows)
        print(f"{th:>5} | {label:<8} | {n:>4} | {mean:>7.2f} | {med:>6.2f} | {mx:>7.2f}")

# baseline row for reference
for label, rows in (("train", base_train_rows), ("holdout", base_hold_rows)):
    n, mean, med, mx = stats(rows)
    print(f"{'off':>5} | {label:<8} | {n:>4} | {mean:>7.2f} | {med:>6.2f} | {mx:>7.2f}")

# §4.3 regression check: no clip <=2in at baseline regresses past 15in
print("\n--- §4.3 regression check (clip-level best error) ---")
for th in sorted({t for t in th_by_idx if t is not None}):
    th_best = clip_best([r for r in cells if r[0] == th])
    regressed = []
    lost = []
    for cid, b in base_best.items():
        if cid not in th_best:
            lost.append((cid, b, "no scored config"))
        elif b <= 2.0 and th_best[cid] > 15.0:
            regressed.append((cid, b, th_best[cid]))
    print(f"th={th}: {len(regressed)} regressed {regressed}; "
          f"{len(lost)} lost all configs {lost}")

# which cells does each threshold actually reject, and are they the sparse-tail failures?
# (the milestone gate is: sparse-clip errors 97.5/81.7/66.4 must be CUT)
from collections import defaultdict
SPARSE_TAIL = {"190832_camera0", "192953_camera0", "191638_camera1", "195725_camera1"}
print("\n--- cells rejected per threshold (status flips ok -> no_crossing) ---")
base_status = {}          # (cid, method_idx) -> baseline status
cellmap = defaultdict(list)
row_by_cid = {r["clip_id"]: r for r in data["rows"]}
for row in data["rows"]:
    for i, run in enumerate(row["runs"]):
        key = (th_by_idx[i], row["clip_id"])
        cellmap[key].append((i, run.get("score_error_in"), run["score"]["status"]))
        if th_by_idx[i] is None:
            base_status[(row["clip_id"], i % len(N_POINTS))] = run["score"]["status"]

for th in sorted({t for t in th_by_idx if t is not None}):
    flipped = []
    for (tt, cid), lst in cellmap.items():
        if tt != th:
            continue
        for i, err, status in lst:
            if base_status[(cid, i % len(N_POINTS))] == "ok" and status != "ok":
                flipped.append((cid, methods[i]["n_points"], err))
    sparse_hits = [f for f in flipped if f[0] in SPARSE_TAIL]
    print(f"th={th:>2}: {len(flipped)} cells rejected; "
          f"{len(sparse_hits)} of them on sparse-tail clips {sparse_hits}")

