"""Pilot: time one full selector x window grid on 3 clips; check last_n == e5_ctl base."""
from __future__ import annotations

import json
import os
import sys
import time

REPO = r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7"
sys.path.insert(0, os.path.join(REPO, "src"))

import csv  # noqa: E402

from test_bench import ingest as ingest_mod  # noqa: E402
from test_bench import manifest as man_mod  # noqa: E402
from test_bench import suite as suite_mod  # noqa: E402
from dog_diving import trajectory as traj_mod  # noqa: E402

CORPUS = os.path.join(REPO, "out", "prebake", "pareto", "i5", "corpus")
WINDOWS = [4, 6, 8, 12, 20, "all"]
SELECTORS = ["last_n", "all", "top_kp_conf_n", "flight_run_only",
             "flight_run_drop", "ransac_inliers"]
CLIPS = ["190321_camera0", "192025_camera0", "195818_camera0"]


def load(cid):
    cd = man_mod.clip_dir(CORPUS, cid)
    man = man_mod.read_manifest(cd)
    records = man_mod.read_json(cd / "detections.json")
    points = traj_mod.assemble(records)
    plane = man_mod.clip_plane(man)
    gt = man_mod.read_json(cd / "ground_truth.json") if (cd / "ground_truth.json").exists() else None
    meta = man.get("meta") or {}
    return {"clip_id": cid, "points": points, "plane_doc": plane, "gt": gt,
            "frame_size": meta.get("frame_size") or [960, 600]}


clips = [load(c) for c in CLIPS]
print("loaded", [(c["clip_id"], len(c["points"])) for c in clips])

for sel in SELECTORS:
    cfgs = [{"method": "traj_1_2", "n_points": n, "selection": sel} for n in WINDOWS]
    t0 = time.time()
    res = suite_mod.run_suite(clips, cfgs)
    dt = time.time() - t0
    errs = [[r["score_error_in"] for r in row["runs"]] for row in res["rows"]]
    print("%-16s %6.2fs  n=3clip x6win  first=%s" % (
        sel, dt, ["%.1f" % (e if e is not None else float('nan')) for e in errs[0]]))

# last_n vs e5_ctl base
ctl = {}
for r in csv.DictReader(open(os.path.join(REPO, "out", "prebake", "ab", "e5_ctl.csv"))):
    ctl[(r["clip"], r["n_points"])] = r
cfgs = [{"method": "traj_1_2", "n_points": n, "selection": "last_n"} for n in WINDOWS]
res = suite_mod.run_suite(clips, cfgs)
print("\nlast_n vs e5_ctl base_in:")
for row in res["rows"]:
    for run in row["runs"]:
        k = (row["clip_id"], str(run["n_points"]))
        b = ctl.get(k, {}).get("base_in", "")
        print(" %s n=%-4s mine=%8.3f ctl_base=%-10s baked=%-10s status=%s" % (
            row["clip_id"], run["n_points"],
            run["score_error_in"] if run["score_error_in"] is not None else float("nan"),
            b, ctl.get(k, {}).get("baked_in", ""), run["score"]["status"]))
