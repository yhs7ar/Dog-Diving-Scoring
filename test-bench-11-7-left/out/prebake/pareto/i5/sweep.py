"""I5 sweep — five never-swept arc_2d selectors x six windows, on the corpus copy.

Reads : out/prebake/pareto/i5/corpus/<clip>/{detections,manifest,ground_truth}.json
Writes: out/prebake/pareto/i5/results/sweep.json   (one row per method x selector x clip x window)
        out/prebake/pareto/i5/configs/<method>__<selector>.json  (the exact six-window config)
        out/prebake/pareto/i5/results/verify.json  (real _select path vs the fast path)

The fast path is exact, not an approximation: `_select` computes the run / inlier set from the
points alone and then applies the `n_points` cap as `sel[-cap:]` at the END
(arc_2d.py:107-108).  So one `_select(pts, sel, "all")` per clip plus a tail slice per window
produces the identical point list; the score is then taken with selection="all", n_points="all".
`verify.json` re-runs the literal code path (`run_suite` with the real configs) on sample clips
and compares cell by cell, so this claim is measured, not asserted.
"""
from __future__ import annotations

import json
import os
import sys
import time

REPO = r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7"
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np  # noqa: E402

from test_bench import manifest as man_mod  # noqa: E402
from test_bench import metrics as met  # noqa: E402
from test_bench import suite as suite_mod  # noqa: E402
from test_bench.scoring import registry  # noqa: E402
from test_bench.scoring.arc_2d import _select, _cap  # noqa: E402
from test_bench.deselection import features as F  # noqa: E402
from dog_diving import trajectory as traj_mod  # noqa: E402

OUT = os.path.join(REPO, "out", "prebake", "pareto", "i5")
CORPUS = os.path.join(OUT, "corpus")
WINDOWS = [4, 6, 8, 12, 20, "all"]
SELECTORS = ["last_n", "all", "top_kp_conf_n", "flight_run_only",
             "flight_run_drop", "ransac_inliers"]
METHODS = ["traj_1_2", "arc_2d"]


def load(cid):
    cd = man_mod.clip_dir(CORPUS, cid)
    man = man_mod.read_manifest(cd)
    records = man_mod.read_json(cd / "detections.json")
    gt = (man_mod.read_json(cd / "ground_truth.json")
          if (cd / "ground_truth.json").is_file() else {"gt_in": None, "judge_present": False})
    meta = man["meta"]
    return {"clip_id": cid, "points": traj_mod.assemble(records), "plane_doc": man_mod.clip_plane(man),
            "gt": gt, "frame_size": [int(meta["width"]), int(meta["height"])],
            "records": records}


clips = sorted(os.listdir(CORPUS))
clips = [c for c in clips if os.path.isdir(os.path.join(CORPUS, c))]
print("clips", len(clips), flush=True)

# ---------------------------------------------------------------- run-up rows (E5's rule)
# launch = first accepted row whose keypoint y is >8 px above the median y of the first
# five accepted rows (e5_study.py:79-87).  MUST-NOT-REMOVE = accepted rows before launch.
runup = {}
for cid in clips:
    cd = man_mod.clip_dir(CORPUS, cid)
    recs = man_mod.read_json(cd / "detections.json")
    acc = sorted((r for r in recs if r.get("accepted") and F.keypoint(r) is not None),
                 key=lambda r: int(r["frame"]))
    launch = None
    if len(acc) >= 5:
        plateau = float(np.median([float(F.keypoint(r)[1]) for r in acc[:5]]))
        for r in acc:
            if float(F.keypoint(r)[1]) < plateau - 8.0:
                launch = int(r["frame"])
                break
    runup[cid] = {"launch": launch,
                  "frames": [int(r["frame"]) for r in acc
                             if launch is not None and int(r["frame"]) < launch]}
n_runup = sum(len(v["frames"]) for v in runup.values())
print("run-up accepted rows (must-not-remove):", n_runup,
      "over", sum(1 for v in runup.values() if v["launch"] is not None), "clips with a launch",
      flush=True)

# ---------------------------------------------------------------- the sweep
rows = []
t_all0 = time.time()
for method in METHODS:
    for sel in SELECTORS:
        t0 = time.time()
        for cid in clips:
            clip = load(cid)
            base_sel = _select(list(clip["points"]), sel, "all")
            for n in WINDOWS:
                sub = base_sel if n == "all" else base_sel[-_cap(n, len(base_sel)):]
                cfg = {"selection": "all", "n_points": "all", "frame_size": clip["frame_size"]}
                score = registry.run(method, sub, clip["plane_doc"], cfg)
                err = met.compute_errors(score, clip["gt"])
                rows.append({
                    "method": method, "selection": sel, "clip": cid, "n_points": n,
                    "status": score["status"], "n_selected": len(sub),
                    "score_error_in": err.get("score_error_in"),
                    "pixel_error_px": err.get("pixel_error_px"),
                    "judge_error_in": err.get("judge_error_in"),
                    "accuracy_pct": err.get("accuracy_pct"),
                    "selected_frames": [int(p["frame"]) for p in sub],
                })
        print("  %-10s %-16s %6.1fs" % (method, sel, time.time() - t0), flush=True)
print("sweep total %.1fs" % (time.time() - t_all0), flush=True)

os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
json.dump({"windows": WINDOWS, "selectors": SELECTORS, "methods": METHODS,
           "n_clips": len(clips), "n_runup": n_runup, "runup": runup, "rows": rows},
          open(os.path.join(OUT, "results", "sweep.json"), "w"), indent=1)

# ---------------------------------------------------------------- the exact configs
os.makedirs(os.path.join(OUT, "configs"), exist_ok=True)
for method in METHODS:
    for sel in SELECTORS:
        cfg = {"config_id": "i5_%s_%s" % (method, sel), "clips": clips,
               "methods": [{"method": method, "n_points": n, "selection": sel} for n in WINDOWS]}
        json.dump(cfg, open(os.path.join(OUT, "configs", "%s__%s.json" % (method, sel)), "w"), indent=1)

# ---------------------------------------------------------------- verification of the fast path
sample = clips[:2]
diff = 0.0
n_cells = 0
mism = []
for method in METHODS:
    for sel in SELECTORS:
        cfgs = [{"method": method, "n_points": n, "selection": sel} for n in WINDOWS]
        sc = [load(c) for c in sample]
        res = suite_mod.run_suite(sc, cfgs)
        for row in res["rows"]:
            for run in row["runs"]:
                k = (method, sel, row["clip_id"], run["n_points"])
                ref = [r for r in rows if (r["method"], r["selection"], r["clip"], r["n_points"]) == k][0]
                a = run["score_error_in"]
                b = ref["score_error_in"]
                n_cells += 1
                if (a is None) != (b is None):
                    mism.append((k, a, b))
                    continue
                if a is not None:
                    d = abs(a - b)
                    diff = max(diff, d)
                    if d > 1e-9:
                        mism.append((k, a, b))
                if run["score"]["status"] != ref["status"]:
                    mism.append((k, "status", run["score"]["status"], ref["status"]))
json.dump({"sample_clips": sample, "n_cells": n_cells, "max_abs_diff_in": diff,
           "n_mismatch": len(mism), "mismatches": mism[:20]},
          open(os.path.join(OUT, "results", "verify.json"), "w"), indent=1)
print("verify: %d cells, max|diff| = %.3e in, %d mismatches" % (n_cells, diff, len(mism)), flush=True)
print("DONE", flush=True)
