"""M4 analysis: per-selection mean/median/max score_error_in (and px, acc, n None).

Reads the latest M4 run and tabulates, per selection, the aggregate metrics over
all n_points cells, plus the same table per n_points.  Reports how many cells
came back None (no_crossing/few_points) so a lower mean that comes from dropping
hard clips is visible.
"""
import json
import statistics as st
import glob
import os

# latest M4 run
runs = sorted(glob.glob("analyzed-clips/results/*.json"))
run = json.load(open(runs[-1]))
print(f"run: {run['run_id']}  ({len(run['rows'])} clips)")

rows = run["rows"]

def cells():
    for row in rows:
        for r in row["runs"]:
            yield r

def agg(rs):
    errs = [r["score_error_in"] for r in rs if r["score_error_in"] is not None]
    pxs = [r["pixel_error_px"] for r in rs if r["pixel_error_px"] is not None]
    accs = [r["accuracy_pct"] for r in rs if r["accuracy_pct"] is not None]
    n_none = sum(1 for r in rs if r["score_error_in"] is None)
    return {
        "n": len(rs), "n_none": n_none,
        "mean_in": st.mean(errs) if errs else None,
        "med_in": st.median(errs) if errs else None,
        "max_in": max(errs) if errs else None,
        "mean_px": st.mean(pxs) if pxs else None,
        "acc_pct": st.mean(accs) if accs else None,
    }

selections = ["last_n", "flight_run_only", "flight_run_drop"]

print("\n=== by selection (all n_points pooled) ===")
print(f"{'selection':22s} {'n':>4} {'none':>4} {'mean_in':>8} {'med_in':>8} {'max_in':>8} {'mean_px':>8} {'acc%':>7}")
for s in selections:
    rs = [r for r in cells() if r["selection"] == s]
    a = agg(rs)
    print(f"{s:22s} {a['n']:>4} {a['n_none']:>4} "
          f"{a['mean_in'] or 0:>8.2f} {a['med_in'] or 0:>8.2f} {a['max_in'] or 0:>8.2f} "
          f"{a['mean_px'] or 0:>8.2f} {a['acc_pct'] or 0:>7.1f}")

print("\n=== per n_points: mean score_error_in by selection ===")
nps = [4, 6, 8, 12, 20, "all"]
hdr = f"{'n_points':>8} " + "".join(f"{s:>12}" for s in selections)
print(hdr)
for n in nps:
    line = f"{str(n):>8} "
    for s in selections:
        rs = [r for r in cells() if r["selection"] == s and r["n_points"] == n]
        a = agg(rs)
        line += f"{a['mean_in'] or 0:>12.2f}"
    print(line)

print("\n=== per n_points: n_none by selection ===")
print(hdr)
for n in nps:
    line = f"{str(n):>8} "
    for s in selections:
        rs = [r for r in cells() if r["selection"] == s and r["n_points"] == n]
        a = agg(rs)
        line += f"{a['n_none']:>12}"
    print(line)
