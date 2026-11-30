"""Build the two suite config files from the saved run's clips + n_points grid."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RES = os.path.join(REPO, "analyzed-clips", "results")

src = json.load(open(os.path.join(RES, "2026-11-24T04-02-15.775766Z00-00.json")))
clips = src["config"]["clips"]
# n_points grid + selection, shared by both runs
grid = [{"n_points": m["n_points"], "selection": m["selection"]}
        for m in src["config"]["methods"]]

for method in ("arc_2d_centerline", "traj_centerline_1_1"):
    cfg = {
        "clips": clips,
        "methods": [{"method": method, **g} for g in grid],
    }
    out = os.path.join(REPO, "out", f"suite_{method}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(cfg, open(out, "w"), indent=1)
    print("wrote", out, "clips=", len(clips), "methods=", len(cfg["methods"]))
