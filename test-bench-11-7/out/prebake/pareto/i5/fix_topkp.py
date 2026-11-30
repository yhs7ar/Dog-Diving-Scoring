"""Fix: top_kp_conf_n is the ONE selector whose window is not a tail slice of one uncapped
selection — `_select` takes the top-k BY CONFIDENCE first and only then caps
(arc_2d.py:96-99,107-108), so the window changes WHICH points are kept, not just how many.
Recompute those 12 x 83 x 2 cells through the literal code path and patch sweep.json, then
re-verify every cell.
"""
from __future__ import annotations

import json
import os
import sys

REPO = r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7"
sys.path.insert(0, os.path.join(REPO, "src"))

from test_bench import manifest as man_mod  # noqa: E402
from test_bench import metrics as met  # noqa: E402
from test_bench import suite as suite_mod  # noqa: E402
from test_bench.scoring import registry  # noqa: E402
from test_bench.scoring.arc_2d import _select  # noqa: E402
from dog_diving import trajectory as traj_mod  # noqa: E402

OUT = os.path.join(REPO, "out", "prebake", "pareto", "i5")
CORPUS = os.path.join(OUT, "corpus")
WINDOWS = [4, 6, 8, 12, 20, "all"]
PW = os.path.join(OUT, "results", "sweep.json")
doc = json.load(open(PW))


def load(cid):
    cd = man_mod.clip_dir(CORPUS, cid)
    man = man_mod.read_manifest(cd)
    gt = (man_mod.read_json(cd / "ground_truth.json")
          if (cd / "ground_truth.json").is_file() else {"gt_in": None, "judge_present": False})
    meta = man["meta"]
    return {"clip_id": cid, "points": traj_mod.assemble(man_mod.read_json(cd / "detections.json")),
            "plane_doc": man_mod.clip_plane(man), "gt": gt,
            "frame_size": [int(meta["width"]), int(meta["height"])]}


clips = sorted(d for d in os.listdir(CORPUS) if os.path.isdir(os.path.join(CORPUS, d)))
fixed = 0
for method in doc["methods"]:
    for cid in clips:
        clip = load(cid)
        for n in WINDOWS:
            sub = _select(list(clip["points"]), "top_kp_conf_n", n)   # literal path
            score = registry.run(method, sub, clip["plane_doc"],
                                 {"selection": "all", "n_points": "all",
                                  "frame_size": clip["frame_size"]})
            err = met.compute_errors(score, clip["gt"])
            for r in doc["rows"]:
                if (r["method"] == method and r["selection"] == "top_kp_conf_n"
                        and r["clip"] == cid and r["n_points"] == n):
                    r.update({"status": score["status"], "n_selected": len(sub),
                              "score_error_in": err.get("score_error_in"),
                              "pixel_error_px": err.get("pixel_error_px"),
                              "judge_error_in": err.get("judge_error_in"),
                              "accuracy_pct": err.get("accuracy_pct"),
                              "selected_frames": [int(p["frame"]) for p in sub],
                              "path": "literal _select(pts, 'top_kp_conf_n', n)"})
                    fixed += 1
                    break
json.dump(doc, open(PW, "w"), indent=1)
print("patched", fixed, "top_kp_conf_n cells")

# full re-verification: real run_suite path vs the stored rows, 3 clips
rows = doc["rows"]
sample = clips[:3]
diff = 0.0
n_cells = 0
mism = []
for method in doc["methods"]:
    for sel in doc["selectors"]:
        cfgs = [{"method": method, "n_points": n, "selection": sel} for n in WINDOWS]
        res = suite_mod.run_suite([load(c) for c in sample], cfgs)
        for row in res["rows"]:
            for run in row["runs"]:
                ref = [r for r in rows if (r["method"], r["selection"], r["clip"], r["n_points"])
                       == (method, sel, row["clip_id"], run["n_points"])][0]
                a, b = run["score_error_in"], ref["score_error_in"]
                n_cells += 1
                if (a is None) != (b is None):
                    mism.append([method, sel, row["clip_id"], run["n_points"], a, b])
                    continue
                if a is not None:
                    diff = max(diff, abs(a - b))
                    if abs(a - b) > 1e-9:
                        mism.append([method, sel, row["clip_id"], run["n_points"], a, b])
                if run["score"]["status"] != ref["status"]:
                    mism.append([method, sel, row["clip_id"], run["n_points"], "status",
                                 run["score"]["status"], ref["status"]])
json.dump({"sample_clips": sample, "n_cells": n_cells, "max_abs_diff_in": diff,
           "n_mismatch": len(mism), "mismatches": mism[:20],
           "note": "top_kp_conf_n cells were recomputed through the literal _select path "
                   "(they are not a tail slice); every other selector is one uncapped "
                   "_select + a tail slice, which this table checks cell by cell."},
          open(os.path.join(OUT, "results", "verify.json"), "w"), indent=1)
print("verify: %d cells, max|diff| %.3e in, %d mismatches" % (n_cells, diff, len(mism)))
