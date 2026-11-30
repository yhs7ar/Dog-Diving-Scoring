"""M4 sweep config: flight-run selections x n_points for traj_1_2 (final)."""
import json

clips = json.load(open("out/suite_selection_sweep.json"))["clips"]

selections = ["last_n", "flight_run_only", "flight_run_drop"]
n_points = [4, 6, 8, 12, 20, "all"]

methods = [{"method": "traj_1_2", "n_points": n, "selection": s}
           for s in selections for n in n_points]

cfg = {"clips": clips, "methods": methods}
json.dump(cfg, open("out/suite_m4_flight_run.json", "w"), indent=1)
print(f"wrote out/suite_m4_flight_run.json: {len(methods)} configs x {len(clips)} clips")
