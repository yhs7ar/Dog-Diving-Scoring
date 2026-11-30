"""M9 diagnostic — Inspect signed error (d - gt) vs pitch angles, camera, and entry posture."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m9"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402


def body_theta(by_f: dict[int, dict], frames: list[int], u_pool: np.ndarray, v_up: np.ndarray) -> float | None:
    vals = []
    for f in frames:
        rec = by_f.get(f)
        if rec and rec.get("nose") and rec.get("tailset"):
            b = np.array([
                float(rec["nose"][0]) - float(rec["tailset"][0]),
                float(rec["nose"][1]) - float(rec["tailset"][1]),
            ])
            vals.append(math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool)))))
    return float(np.median(vals)) if vals else None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    ok_rows = []
    for r in rows:
        if r["base"]["status"] != "ok":
            continue
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        sel = r["sel"]
        th_take = body_theta(by_f, [int(p["frame"]) for p in sel[:3]], u_pool, v_up)
        th_ent = body_theta(by_f, [int(p["frame"]) for p in sel[-3:]], u_pool, v_up)
        # Trajectory tangent at entry
        c = r["base"]["fit"]["coeffs"]
        x_ent = float(r["base"]["entry_px"][0]) if r["base"].get("entry_px") else float(sel[-1]["x"])
        dydx_ent = 2.0 * float(c["a"]) * x_ent + float(c["b"])
        tv_ent = np.array([1.0, dydx_ent]) * (-1.0 if sel[-1]["x"] < sel[0]["x"] else 1.0)
        th_traj_ent = math.degrees(math.atan2(float(np.dot(tv_ent, v_up)), float(np.dot(tv_ent, u_pool))))
        err = float(r["base"]["distance_in"]) - r["gt_in"]  # d - gt
        ok_rows.append({
            "clip": r["clip"], "jump": r["jump"], "cam": r["cam"],
            "d": float(r["base"]["distance_in"]), "gt": r["gt_in"],
            "err": err, "abs_err": abs(err),
            "th_take": th_take, "th_ent": th_ent, "th_traj_ent": th_traj_ent,
        })

    print(f"ok_rows={len(ok_rows)}")
    for cam in ("all", "camera0", "camera1"):
        sub = ok_rows if cam == "all" else [x for x in ok_rows if x["cam"] == cam]
        errs = np.array([x["err"] for x in sub])
        print(
            f"[{cam:7s}] n={len(sub):2d} jumps={len({x['jump'] for x in sub}):2d} "
            f"mean(d-gt)={np.mean(errs):+.4f} med(d-gt)={np.median(errs):+.4f} "
            f"mean|d-gt|={np.mean(np.abs(errs)):.4f}"
        )

    # Correlations with d - gt
    for key in ("th_take", "th_ent", "th_traj_ent"):
        sub = [x for x in ok_rows if x[key] is not None]
        xs = np.array([x[key] for x in sub])
        ys = np.array([x["err"] for x in sub])
        r_p = float(np.corrcoef(xs, ys)[0, 1])
        # Spearman
        rx = np.argsort(np.argsort(xs)).astype(float)
        ry = np.argsort(np.argsort(ys)).astype(float)
        r_s = float(np.corrcoef(rx, ry)[0, 1])
        print(f"corr({key:11s}, d-gt): n={len(sub)} r={r_p:+.4f} rho={r_s:+.4f}")

    # Stratified by th_ent median & tertiles
    valid_ent = sorted([x for x in ok_rows if x["th_ent"] is not None], key=lambda z: z["th_ent"])
    med_th = float(np.median([x["th_ent"] for x in valid_ent]))
    print(f"\nth_ent median = {med_th:.2f} deg")
    for label, grp in [
        (f"th_ent <  {med_th:.2f}", [x for x in valid_ent if x["th_ent"] < med_th]),
        (f"th_ent >= {med_th:.2f}", [x for x in valid_ent if x["th_ent"] >= med_th]),
    ]:
        es = np.array([x["err"] for x in grp])
        print(f"  {label}: n={len(grp):2d} jumps={len({x['jump'] for x in grp}):2d} mean(d-gt)={np.mean(es):+.4f} med(d-gt)={np.median(es):+.4f}")

    for cam in ("camera0", "camera1"):
        sub = [x for x in valid_ent if x["cam"] == cam]
        m_c = float(np.median([x["th_ent"] for x in sub]))
        print(f"\n[{cam}] th_ent median = {m_c:.2f} deg")
        for label, grp in [
            (f"th_ent <  {m_c:.2f}", [x for x in sub if x["th_ent"] < m_c]),
            (f"th_ent >= {m_c:.2f}", [x for x in sub if x["th_ent"] >= m_c]),
        ]:
            es = np.array([x["err"] for x in grp])
            print(f"  {label}: n={len(grp):2d} jumps={len({x['jump'] for x in grp}):2d} mean(d-gt)={np.mean(es):+.4f} med(d-gt)={np.median(es):+.4f}")


if __name__ == "__main__":
    main()
