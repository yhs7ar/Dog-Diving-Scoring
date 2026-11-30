"""Record the I5 verdict in metrics.json + STATE.json, then drop LOCK."""
from __future__ import annotations

import json
import os
from collections import Counter

OUT = os.path.join(r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7",
                   "out", "prebake", "pareto")

mp = os.path.join(OUT, "i5", "metrics.json")
m = json.load(open(mp))
t = m["per"]["traj_1_2"]
m["verdict"] = {
    "status": "PARTIAL PASS",
    "summary": ("flight_run_drop is a safe coverage win (best-of-6 15.14 -> 14.43 in, clips <=6 in "
                "33 -> 34, 0 cell deaths, 0 §4.4 losses, 3 clips improve >0.5, 0 worsen) but NOT a "
                "§4.2 mean win (delta -0.293, CI95 [-0.601, +0.014] touches 0). top_kp_conf_n is "
                "killed: +2.166 in, CI [+0.461, +3.871] excludes 0, 1 clip loses its score, 7 "
                "unscored. `all` is not a selector: identical to last_n in 498/498 cells. "
                "ransac_inliers and flight_run_only fail §4.4 (1 clip each) and §4.3 (16 / 9 dead cells)."),
    "recommended_default": "flight_run_drop, n_points='all'",
    "cells_total": 5976,
    "control_mean_in": t["last_n"]["paired"]["control_mean"],
    "runup_rows": m["n_runup"],
    "runup_rows_removed_from_record": 0,
    "verify": {"cells": 216, "max_abs_diff_in": 0.0, "mismatches": 0},
}
json.dump(m, open(mp, "w"), indent=1)
print("metrics.json verdict written")

sp = os.path.join(OUT, "STATE.json")
st = json.load(open(sp))
st["items"]["I5"] = {
    "name": "I15(a)/I5 — selector sweep over cached records",
    "status": "DONE",
    "verdict": m["verdict"]["status"] + " — flight_run_drop is a safe coverage win, not a mean win; top_kp_conf_n killed",
    "report": "out/prebake/pareto/i5/report.md",
    "metrics": "out/prebake/pareto/i5/metrics.json",
    "gate": {
        "n_clips": 83, "cells": 5976,
        "control_mean_in": 15.421,
        "flight_run_drop_delta_in": -0.2931, "flight_run_drop_ci95": [-0.601, 0.014],
        "flight_run_drop_best_of_6": [15.14, 14.43], "flight_run_drop_le6": [33, 34],
        "flight_run_drop_dead_cells": 0, "flight_run_drop_lost_score": 0,
        "top_kp_conf_n_delta_in": 2.1658, "top_kp_conf_n_ci95": [0.461, 3.871],
        "top_kp_conf_n_lost_score": 1, "top_kp_conf_n_dead_cells": 26,
        "all_equals_last_n_cells": "498/498",
        "ransac_dead_cells": 16, "ransac_lost_score": 1,
        "flight_run_only_dead_cells": 9, "flight_run_only_lost_score": 1,
        "runup_rows": 96, "runup_removed_from_record": 0,
        "verification_max_abs_diff_in": 0.0,
    },
    "next": ("No further bake for I5. All three no-detect items are DONE: next fire writes "
             "COLAB-REDETECT.md for X5/I15(c) + I15(d) and stops (step 0 branch 4)."),
    "finished": "2026-11-25T19:05-05:00",
}
st["updated"] = "2026-11-25T19:05-05:00"
json.dump(st, open(sp, "w"), indent=1)
print("STATE.json:", {k: v["status"] for k, v in st["items"].items()})

lk = os.path.join(OUT, "LOCK")
if os.path.exists(lk):
    os.remove(lk)
print("LOCK removed:", not os.path.exists(lk))
