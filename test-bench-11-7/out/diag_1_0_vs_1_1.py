"""Diagnostic: centerline entry under 1.0 vs 1.1 fit, same clips + grid.

Does NOT modify any method — calls arc_2d_centerline directly with each traj_version
and averages score_error_in, so we can see whether the 1.1 mirror helps or hurts the
centerline landing (which the fix now uses).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from test_bench import ingest as ingest_mod  # noqa: E402
from test_bench import manifest as man_mod   # noqa: E402
from test_bench import metrics               # noqa: E402
from test_bench.scoring.arc_2d_centerline import arc_2d_centerline  # noqa: E402
from dog_diving import trajectory as traj_mod  # noqa: E402
from dog_diving import traj_centerline_1_1 as V11  # noqa: E402

ROOT = os.path.join(REPO, "analyzed-clips")
cfg_file = os.path.join(REPO, "out", "suite_traj_centerline_1_1.json")
cfg = json.load(open(cfg_file))
clips = cfg["clips"]
grid = cfg["methods"]

for version, label in (("traj_centerline_1.0", "1.0 (unconstrained)"),
                       (V11.VERSION, "1.1 (mirrored)")):
    errs = []
    for cid in clips:
        cdir = man_mod.clip_dir(ROOT, cid)
        man = man_mod.read_manifest(cdir)
        recs = man_mod.read_json(cdir / "detections.json")
        points = traj_mod.assemble(recs)
        plane = man_mod.clip_plane(man)
        gt = man_mod.read_json(cdir / "ground_truth.json")
        meta = man["meta"]
        fs = [int(meta["width"]), int(meta["height"])]
        for g in grid:
            res = arc_2d_centerline(points, plane,
                                    {"n_points": g["n_points"], "selection": g["selection"],
                                     "frame_size": fs, "traj_version": version})
            err = metrics.compute_errors(res, gt)
            if err["score_error_in"] is not None:
                errs.append(err["score_error_in"])
    print(f"{label:22}: mean score_error_in = {sum(errs)/len(errs):8.2f}  (n={len(errs)})")
