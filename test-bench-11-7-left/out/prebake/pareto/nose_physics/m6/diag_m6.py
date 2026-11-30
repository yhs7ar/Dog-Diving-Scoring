"""Diagnostic for M6: inspect tail-end kinematics of flight_run_drop."""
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
    rows, _, bases = m1.load_dataset()
    for r in rows:
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        sel = r["sel"]
        if len(sel) < 6:
            continue
        last_rec = by_f.get(int(sel[-1]["frame"]))
        is_nf = bool(
            last_rec and last_rec.get("nose") and last_rec.get("tailset")
            and float(last_rec["nose"][1]) >= float(last_rec["tailset"][1])
        )
        v_u = []
        for i in range(1, len(sel)):
            dt = max(1, int(sel[i]["frame"]) - int(sel[i - 1]["frame"]))
            dp = np.array([float(sel[i]["x"]) - float(sel[i - 1]["x"]), float(sel[i]["y"]) - float(sel[i - 1]["y"])])
            v_u.append(float(np.dot(dp, u_pool)) / dt)
        med_vu = float(np.median(v_u[:-2])) if len(v_u) > 3 else float(np.median(v_u))
        if is_nf or (med_vu > 1.0 and min(v_u[-2:]) < 0.5 * med_vu):
            print(f"=== {r['clip']} (n={len(sel)}, nf={is_nf}, base={r['base']['status']}, med_vu={med_vu:.1f}) ===")
            for i in range(max(0, len(sel) - 6), len(sel)):
                f = int(sel[i]["frame"])
                rec = by_f.get(f, {})
                n_pt, t_pt = rec.get("nose"), rec.get("tailset")
                th = 0.0
                if n_pt and t_pt:
                    b = np.array([float(n_pt[0]) - float(t_pt[0]), float(n_pt[1]) - float(t_pt[1])])
                    th = math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool))))
                vu_s = f"{v_u[i - 1]:.1f}" if i > 0 else "-"
                ny = f"{n_pt[1]:.1f}" if n_pt else "-"
                ty = f"{t_pt[1]:.1f}" if t_pt else "-"
                print(f"  f={f:3d} x={sel[i]['x']:6.1f} y={sel[i]['y']:6.1f} vu={vu_s:>5s} ty={ty:>5s} ny={ny:>5s} th={th:5.1f}")


if __name__ == "__main__":
    main()
