"""Build the M6 (T3) run-suite config: the baseline 83 clips, method swapped to
``traj_time_2d`` over the same 6 n_points × ``last_n`` grid.

Reads out/suite_traj_1_2.json (the baseline config) and rewrites every
``methods[].method`` to ``traj_time_2d`` so the A/B is identical in every other
axis (clips, n_points, selection).
"""
import json

base = json.load(open("out/suite_traj_1_2.json", encoding="utf-8"))
methods = [{"method": "traj_time_2d", "n_points": m["n_points"], "selection": m["selection"]}
           for m in base["methods"]]
cfg = {"clips": base["clips"], "methods": methods}
json.dump(cfg, open("out/suite_m6_traj_time_2d.json", "w", encoding="utf-8"), indent=2)
print(f"wrote out/suite_m6_traj_time_2d.json: {len(cfg['clips'])} clips, "
      f"{len(methods)} configs")
