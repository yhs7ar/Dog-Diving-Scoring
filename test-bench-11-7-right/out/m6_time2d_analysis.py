"""M6 (T3) holdout analysis — traj_time_2d vs the traj_1_2 last_n baseline.

Reuses out/holdout_split.json (train 58 / holdout 21, seed 20261124).  Baseline
= the last_n cells of the M4 run (traj_1_2), reproduced 15.42/90.8% exactly.
Reports pooled train/holdout mean/median/max for both, per-n_points holdout
delta, the §4 rule-3 regression check, and the status distribution of the new
method (to distinguish "worse fit" from "more no_crossing").

Usage (from repo root, test-bench venv):
    python out/m6_time2d_analysis.py <m6_run.json> [baseline_run.json]
"""
import json
import statistics as st
import sys

M6 = sys.argv[1] if len(sys.argv) > 1 else "analyzed-clips/results/2026-11-24T22-48-09.json"
BASE = sys.argv[2] if len(sys.argv) > 2 else "analyzed-clips/results/2026-11-24T22-22-31.json"

m6 = json.load(open(M6, encoding="utf-8"))
base = json.load(open(BASE, encoding="utf-8"))
split = json.load(open("out/holdout_split.json", encoding="utf-8"))
TRAIN = set(split["train"])
HOLDOUT = set(split["holdout"])

m6_rows = {r["clip_id"]: r for r in m6["rows"]}
base_rows = {r["clip_id"]: r for r in base["rows"]}


def cells(rows, clip_id, selection="last_n", n_points=None):
    out = []
    for r in rows[clip_id]["runs"]:
        if r["selection"] != selection:
            continue
        if n_points is not None and r["n_points"] != n_points:
            continue
        out.append(r)
    return out


def errs(clip_ids, rows, n_points=None):
    es = []
    none = 0
    for c in clip_ids:
        for r in cells(rows, c, "last_n", n_points):
            e = r["score_error_in"]
            if e is None:
                none += 1
            else:
                es.append(e)
    return es, none


def agg(clip_ids, rows, n_points=None):
    es, none = errs(clip_ids, rows, n_points)
    return {"n": len(es), "n_none": none,
            "mean": st.mean(es) if es else None,
            "med": st.median(es) if es else None,
            "max": max(es) if es else None}


print("=== pooled (all n_points) train / holdout: baseline(traj_1_2) vs traj_time_2d ===")
print(f"{'side':8s} {'base_mean':>10} {'base_med':>9} {'base_max':>9} | "
      f"{'t2d_mean':>9} {'t2d_med':>8} {'t2d_max':>8} {'t2d_none':>8}")
for side, ids in (("train", TRAIN), ("holdout", HOLDOUT)):
    b = agg(ids, base_rows)
    t = agg(ids, m6_rows)
    f = lambda x: "   -" if x is None else f"{x:8.2f}"
    print(f"{side:8s} {f(b['mean'])} {f(b['med'])} {f(b['max'])} | "
          f"{f(t['mean'])} {f(t['med'])} {f(t['max'])} {t['n_none']:>8}")

print("\n=== holdout mean score_error_in by n_points ===")
print(f"{'n_points':>8} {'base':>9} {'t2d':>9} {'delta':>8}")
for n in [4, 6, 8, 12, 20, "all"]:
    b = agg(HOLDOUT, base_rows, n)
    t = agg(HOLDOUT, m6_rows, n)
    bm = b["mean"] or 0.0
    tm = t["mean"] or 0.0
    print(f"{str(n):>8} {bm:>9.2f} {tm:>9.2f} {tm-bm:>+8.2f}")

print("\n=== status distribution (M6, all 83 clips x 6 n_points) ===")
from collections import Counter
status = Counter()
for row in m6["rows"]:
    for r in row["runs"]:
        status[r["score"]["status"]] += 1
print(dict(status))

print("\n=== worst regressions: per-clip mean (pooled n_points) base vs t2d ===")
diffs = []
for c in sorted(base_rows):
    b = agg({c}, base_rows)
    t = agg({c}, m6_rows)
    bm = b["mean"] or 0.0
    tm = t["mean"] or 0.0
    diffs.append((tm - bm, c, bm, tm, t["n_none"]))
diffs.sort(reverse=True)
for d, c, bm, tm, nn in diffs[:12]:
    print(f"  {c:22s} base={bm:7.2f} t2d={tm:7.2f} delta={d:+7.2f} none={nn}")

print("\n=== §4 rule-3 regression check (holdout, clips <=2in under base regress >15in under t2d) ===")
for n in [8, 20, "all"]:
    regressed = []
    for c in HOLDOUT:
        bc = cells(base_rows, c, "last_n", n)
        tc = cells(m6_rows, c, "last_n", n)
        be = bc[0]["score_error_in"] if bc else None
        te = tc[0]["score_error_in"] if tc else None
        if be is not None and be <= 2.0 and te is not None and te > 15.0:
            regressed.append((c, round(be, 2), round(te, 2)))
    print(f"n_points={str(n):>4}: {len(regressed)} regressions {regressed}")
