"""I5 analysis — §4.2 paired mean + CI, §4.3 cell death, §4.4 score retention,
must-not-remove on the E5 run-up set, and the selector ranking.

Reads : results/sweep.json, out/prebake/ab/e5_ctl.csv, BRAINSTORM memo's R5 band
Writes: metrics.json  (the numbers report.md quotes)
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys

REPO = r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7"
OUT = os.path.join(REPO, "out", "prebake", "pareto", "i5")
WINDOWS = [4, 6, 8, 12, 20, "all"]

doc = json.load(open(os.path.join(OUT, "results", "sweep.json")))
rows = doc["rows"]
runup = doc["runup"]

# cell table: (method, sel, clip, n) -> row
cell = {}
for r in rows:
    cell[(r["method"], r["selection"], r["clip"], r["n_points"])] = r
clips = sorted({r["clip"] for r in rows})
methods = doc["methods"]
selectors = doc["selectors"]

# ---------------------------------------------------------------- control cross-check
ctl_csv = {}
for r in csv.DictReader(open(os.path.join(REPO, "out", "prebake", "ab", "e5_ctl.csv"))):
    ctl_csv[(r["clip"], r["n_points"])] = r
xchk = {"n": 0, "n_match": 0, "max_abs_diff": 0.0, "n_base_eq_baked": 0,
        "n_status_mismatch": 0, "examples": []}
for cid in clips:
    for n in WINDOWS:
        ref = cell[("traj_1_2", "last_n", cid, n)]
        row = ctl_csv.get((cid, str(n)))
        if row is None:
            continue
        xchk["n"] += 1
        b = row["base_in"]
        if b == "":
            if ref["status"] != row["status"]:
                xchk["n_status_mismatch"] += 1
            continue
        d = abs(float(b) - float(ref["score_error_in"]))
        xchk["max_abs_diff"] = max(xchk["max_abs_diff"], d)
        if d < 1e-9:
            xchk["n_match"] += 1
        elif len(xchk["examples"]) < 5:
            xchk["examples"].append((cid, n, b, ref["score_error_in"]))
# e5_ctl also carries a baked column: is the control the same in both?
same = sum(1 for row in ctl_csv.values()
           if row["base_in"] != "" and row["base_in"] == row["baked_in"])
xchk["n_base_eq_baked"] = same
xchk["n_csv_rows_with_value"] = sum(1 for row in ctl_csv.values() if row["base_in"] != "")
xchk["n_clips_csv"] = len({k[0] for k in ctl_csv})


def ok(r):
    return r["status"] == "ok" and r["score_error_in"] is not None


def paired(method, sel, control_sel="last_n"):
    stable, died, new = [], [], []
    for cid in clips:
        for n in WINDOWS:
            a = cell[(method, sel, cid, n)]
            c = cell[(method, control_sel, cid, n)]
            if ok(a) and ok(c):
                stable.append((cid, n, c["score_error_in"], a["score_error_in"]))
            elif ok(c) and not ok(a):
                died.append({"clip": cid, "n": n, "control_in": c["score_error_in"],
                             "status": a["status"]})
            elif not ok(c) and ok(a):
                new.append({"clip": cid, "n": n, "arm_in": a["score_error_in"]})
    d = [b - a for _, _, a, b in stable]
    n = len(d)
    mean = sum(d) / n if n else None
    sd = (sum((x - mean) ** 2 for x in d) / (n - 1)) ** 0.5 if n > 1 else None
    sem = sd / n ** 0.5 if (sd is not None and n) else None
    # clip bootstrap: resample clips, keep all their stable cells
    by_clip = {}
    for cid, nn, a, b in stable:
        by_clip.setdefault(cid, []).append(b - a)
    ks = sorted(by_clip)
    rng = random.Random(20261125)
    boots = []
    for _ in range(4000):
        pick = [rng.choice(ks) for _ in ks]
        v = [x for k in pick for x in by_clip[k]]
        boots.append(sum(v) / len(v))
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    p_lt0 = sum(1 for x in boots if x < 0) / len(boots)
    return {
        "n_stable": n, "control_mean": (sum(a for _, _, a, _ in stable) / n) if n else None,
        "arm_mean": (sum(b for _, _, _, b in stable) / n) if n else None,
        "delta": mean, "sd": sd, "sem": sem,
        "ci95_analytic": [mean - 1.96 * sem, mean + 1.96 * sem] if sem is not None else None,
        "ci95_bootstrap": [lo, hi], "p_delta_lt0": p_lt0, "n_clips_boot": len(ks),
        "died": died, "new": new,
    }


def best_of(method, sel):
    "per-clip best-of-6 error, and whether the clip has any score at all"
    per = {}
    for cid in clips:
        vals = [cell[(method, sel, cid, n)]["score_error_in"] for n in WINDOWS
                if ok(cell[(method, sel, cid, n)])]
        per[cid] = min(vals) if vals else None
    return per


def retention(sel, method, n):
    "how many of the run-up accepted rows are inside the fitted window, and the mean fraction"
    hit = tot = 0
    for cid, v in runup.items():
        if not v["frames"]:
            continue
        sel_frames = set(cell[(method, sel, cid, n)]["selected_frames"])
        for f in v["frames"]:
            tot += 1
            hit += int(f in sel_frames)
    return {"in_runup": hit, "of": tot, "frac": (hit / tot) if tot else None}


res = {"control_crosscheck": xchk, "n_runup": doc["n_runup"],
       "n_runup_clips": sum(1 for v in runup.values() if v["frames"]),
       "n_clips": len(clips), "per": {}}

for method in methods:
    res["per"][method] = {}
    ctl_best = best_of(method, "last_n")
    for sel in selectors:
        p = paired(method, sel)
        b = best_of(method, sel)
        # §4.4: clips whose control best-of-6 is <=5 in and that lose their score entirely
        lost = [cid for cid in clips if ctl_best[cid] is not None and ctl_best[cid] <= 5.0
                and b[cid] is None]
        # clips with no score at all
        n_unscored = sum(1 for cid in clips if b[cid] is None)
        scored = [v for v in b.values() if v is not None]
        # per-clip delta of best-of-6
        bd = [b[cid] - ctl_best[cid] for cid in clips if b[cid] is not None and ctl_best[cid] is not None]
        res["per"][method][sel] = {
            "paired": p,
            "n_unscored_clips": n_unscored,
            "mean_best_of_6": sum(scored) / len(scored) if scored else None,
            "median_best_of_6": sorted(scored)[len(scored) // 2] if scored else None,
            "n_best_le_6": sum(1 for v in scored if v <= 6.0),
            "n_best_le_12": sum(1 for v in scored if v <= 12.0),
            "best_delta_mean": sum(bd) / len(bd) if bd else None,
            "n_best_improved": sum(1 for x in bd if x < -0.5),
            "n_best_worse": sum(1 for x in bd if x > 0.5),
            "lost_score_with_ctl_best_le_5": lost,
            "runup_retention": {str(n): retention(sel, method, n) for n in WINDOWS},
        }

json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)

# ---------------------------------------------------------------- print
print("control cross-check:", {k: v for k, v in xchk.items() if k != "examples"})
print("run-up rows:", res["n_runup"], "over", res["n_runup_clips"], "clips")
for method in methods:
    print("\n== %s ==" % method)
    for sel in selectors:
        p = res["per"][method][sel]["paired"]
        r = res["per"][method][sel]
        print("%-16s %5.3f -> %5.3f  D=%+7.3f +-%6.3f  CI[%+.3f,%+.3f] boot[%+.3f,%+.3f] "
              "P(D<0)=%.3f | cells n=%d died=%d new=%d | clips unscored=%d best<=6 %d/%d "
              "best_mean %.2f | lost(<=5in)=%d | runup all %s" % (
                  sel, p["control_mean"] or 0, p["arm_mean"] or 0, p["delta"] or 0,
                  p["sem"] or 0, p["ci95_analytic"][0] if p["ci95_analytic"] else 0,
                  p["ci95_analytic"][1] if p["ci95_analytic"] else 0,
                  p["ci95_bootstrap"][0], p["ci95_bootstrap"][1], p["p_delta_lt0"],
                  p["n_stable"], len(p["died"]), len(p["new"]), r["n_unscored_clips"],
                  r["n_best_le_6"], len(clips), r["mean_best_of_6"] or 0,
                  len(r["lost_score_with_ctl_best_le_5"]),
                  r["runup_retention"]["all"]["frac"]))
print("\nDONE")
