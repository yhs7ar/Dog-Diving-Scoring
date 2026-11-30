"""M8 diagnostic: inspect tailset_conf, nose_conf, theta & L smoothness on sel."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402


def main() -> None:
    rows, planes, bases = m1.load_dataset()
    t_confs, n_confs, dth_vals, env_vals, rev_cnt, tot_cnt = [], [], [], [], 0, 0
    for r in rows:
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        thetas, Ls, fs = [], [], []
        for p in r["sel"]:
            tot_cnt += 1
            f = int(p["frame"])
            rec = by_f.get(f, {})
            tc = float(p.get("kp_conf") or (rec["tailset"][2] if rec.get("tailset") else 1.0))
            t_confs.append(tc)
            if rec.get("nose") and rec.get("tailset"):
                nc = float(rec["nose"][2]) if len(rec["nose"]) > 2 else 1.0
                n_confs.append(nc)
                bx = float(rec["nose"][0]) - float(rec["tailset"][0])
                by = float(rec["nose"][1]) - float(rec["tailset"][1])
                b = np.array([bx, by])
                if float(np.dot(b, u_pool)) < 0.0:
                    rev_cnt += 1
                thetas.append(math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool)))))
                Ls.append(math.hypot(bx, by))
                fs.append(float(f))
        if len(thetas) >= 3:
            for i in range(1, len(thetas)):
                df = max(1.0, fs[i] - fs[i - 1])
                dth = abs((thetas[i] - thetas[i - 1] + 180.0) % 360.0 - 180.0) / df
                dth_vals.append(dth)
            med_L = float(np.median(Ls))
            for L in Ls:
                env_vals.append(abs(L - med_L) / max(med_L, 1.0))

    def pcts(arr):
        a = np.asarray(arr, dtype=float)
        return [round(float(np.percentile(a, q)), 4) for q in (1, 5, 10, 50, 90, 95, 99)]

    print(f"Total sel pts: {tot_cnt}, rev_heading: {rev_cnt}")
    print("tailset_conf p1/5/10/50/90/95/99:", pcts(t_confs))
    print("nose_conf    p1/5/10/50/90/95/99:", pcts(n_confs))
    print("|dtheta/dt|  p1/5/10/50/90/95/99:", pcts(dth_vals))
    print("|L-medL|/mL  p1/5/10/50/90/95/99:", pcts(env_vals))


if __name__ == "__main__":
    main()
