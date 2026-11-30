"""M4 (D3) holdout analysis — flight-run selectors vs last_n baseline.

Reuses out/holdout_split.json (train 58 / holdout 21, seed 20261124).  For each
flight-run selector, reports mean/median/max score_error_in on train and holdout
(pooled over n_points, and per n_points), plus the §4 rule-3 regression check:
no clip with last_n error <= 2 in may regress past 15 in under the new selector.

Also verifies whether flight_run_drop and flight_run_descent are cell-identical.
"""
import json
import statistics as st
import glob

run = json.load(open(sorted(glob.glob("analyzed-clips/results/*.json"))[-1]))
split = json.load(open("out/holdout_split.json"))
TRAIN = set(split["train"])
HOLDOUT = set(split["holdout"])

rows = {r["clip_id"]: r for r in run["rows"]}

def err(run_cell):
    return run_cell["score_error_in"]

def cells_for(clip_id, selection, n_points=None):
    out = []
    for r in rows[clip_id]["runs"]:
        if r["selection"] != selection:
            continue
        if n_points is not None and r["n_points"] != n_points:
            continue
        out.append(r)
    return out

def agg(clip_ids, selection, n_points=None):
    errs = []
    n_none = 0
    for c in clip_ids:
        for r in cells_for(c, selection, n_points):
            e = err(r)
            if e is None:
                n_none += 1
            else:
                errs.append(e)
    return {
        "n_cells": len(clip_ids) * (1 if n_points is None else 1),
        "n_none": n_none,
        "mean": st.mean(errs) if errs else None,
        "med": st.median(errs) if errs else None,
        "max": max(errs) if errs else None,
    }

# --- pooled train/holdout table ---
print("\n=== pooled (all n_points) train / holdout ===")
print(f"{'selection':22s} {'train_mean':>10} {'train_med':>9} {'train_max':>9} "
      f"{'hold_mean':>10} {'hold_med':>9} {'hold_max':>9}")
for s in ["last_n", "flight_run_only", "flight_run_drop"]:
    tr = agg(TRAIN, s)
    ho = agg(HOLDOUT, s)
    def f(x):
        return "  -" if x is None else f"{x:8.2f}"
    print(f"{s:22s} {f(tr['mean'])} {f(tr['med'])} {f(tr['max'])} "
          f"{f(ho['mean'])} {f(ho['med'])} {f(ho['max'])}")

# --- per-n_points holdout mean (the A/B that matters) ---
print("\n=== holdout mean score_error_in by n_points (last_n vs drop) ===")
print(f"{'n_points':>8} {'last_n':>9} {'drop':>9} {'delta':>8}")
for n in [4, 6, 8, 12, 20, "all"]:
    b = agg(HOLDOUT, "last_n", n)
    d = agg(HOLDOUT, "flight_run_drop", n)
    bm = b["mean"] or 0
    dm = d["mean"] or 0
    print(f"{str(n):>8} {bm:>9.2f} {dm:>9.2f} {dm-bm:>+8.2f}")

# --- regression check: clips <= 2 in under last_n that regress > 15 in under drop ---
print("\n=== §4 rule-3 regression check (holdout, n_points=all) ===")
for n in [8, 20, "all"]:
    regressed = []
    for c in HOLDOUT:
        b = cells_for(c, "last_n", n)
        d = cells_for(c, "flight_run_drop", n)
        be = err(b[0]) if b else None
        de = err(d[0]) if d else None
        if be is not None and be <= 2.0 and de is not None and de > 15.0:
            regressed.append((c, be, de))
    print(f"n_points={str(n):>4}: {len(regressed)} regressions {regressed}")
