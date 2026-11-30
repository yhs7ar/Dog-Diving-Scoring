"""M7 diagnostic: camera geometry, dX/dY sensitivity, I1 Y_star, and L(t) cues."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"))

import run_m1 as m1  # noqa: E402
from dog_diving.pool import calib as Cmod  # noqa: E402
from test_bench.scoring import two_view  # noqa: E402


def pearson_spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    ax, ay = np.asarray(x, float), np.asarray(y, float)
    r = float(np.corrcoef(ax, ay)[0, 1])
    rx = np.argsort(np.argsort(ax)).astype(float)
    ry = np.argsort(np.argsort(ay)).astype(float)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return r, rho


def clip_lengths(r: dict) -> dict:
    dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
    recs = dets if isinstance(dets, list) else dets.get("records", [])
    by_f = {int(rec["frame"]): rec for rec in recs}
    ls, xs, ys = [], [], []
    for p in r["sel"]:
        rec = by_f.get(int(p["frame"]))
        if rec and rec.get("nose") and rec.get("tailset"):
            dx = float(rec["nose"][0]) - float(rec["tailset"][0])
            dy = float(rec["nose"][1]) - float(rec["tailset"][1])
            ls.append(math.hypot(dx, dy))
            xs.append(float(p["x"]))
            ys.append(float(p["y"]))
    return {
        "n_l": len(ls),
        "l_med": float(np.median(ls)) if ls else None,
        "l_takeoff": float(np.median(ls[:3])) if len(ls) >= 3 else (ls[0] if ls else None),
        "l_entry": float(np.median(ls[-3:])) if len(ls) >= 3 else (ls[-1] if ls else None),
    }


def main() -> None:
    rows, planes, _ = m1.load_dataset()
    for cam, pdoc in planes.items():
        pose = Cmod.pose_from_document(pdoc)
        cam_pos = -pose.R.T @ pose.t
        print(f"{cam} cam_pos (X,Y,Z ft): {cam_pos}")
    for r in rows:
        r["linfo"] = clip_lengths(r)
        if r["base"]["status"] == "ok":
            c = r["base"]["fit"]["coeffs"]
            d105 = two_view.cross_at_y(planes[r["cam"]], c, 10.5)
            d125 = two_view.cross_at_y(planes[r["cam"]], c, 12.5)
            d85 = two_view.cross_at_y(planes[r["cam"]], c, 8.5)
            r["d_105"] = d105
            r["dXdY"] = (d125 - d85) / 4.0 if (d125 is not None and d85 is not None) else None
        else:
            r["d_105"], r["dXdY"] = None, None

    for cam in ("camera0", "camera1"):
        sens = [r["dXdY"] for r in rows if r["cam"] == cam and r["dXdY"] is not None]
        ok_r = [r for r in rows if r["cam"] == cam and r["base"]["status"] == "ok" and r["linfo"]["l_takeoff"] and r["linfo"]["l_entry"]]
        errs = [r["base"]["distance_in"] - r["gt_in"] for r in ok_r]
        l_rat = [r["linfo"]["l_entry"] / r["linfo"]["l_takeoff"] for r in ok_r]
        l_med = [r["linfo"]["l_med"] for r in ok_r]
        print(f"{cam} dX/dY (in/ft): med={np.median(sens):.3f}, min={min(sens):.3f}, max={max(sens):.3f}")
        print(f"  {cam} (n={len(ok_r)}): err vs L_ent/L_to: r={pearson_spearman(errs, l_rat)[0]:.4f}, rho={pearson_spearman(errs, l_rat)[1]:.4f}")
        print(f"  {cam} (n={len(ok_r)}): err vs L_med:      r={pearson_spearman(errs, l_med)[0]:.4f}, rho={pearson_spearman(errs, l_med)[1]:.4f}")
        d84 = [abs(two_view.cross_at_y(planes[cam], r["base"]["fit"]["coeffs"], 8.4) - r["gt_in"]) for r in ok_r]
        d105 = [abs(r["base"]["distance_in"] - r["gt_in"]) for r in ok_r]
        print(f"  {cam} mean|d-gt| at Y=10.5: {np.mean(d105):.4f} vs Y=8.4: {np.mean(d84):.4f}")

    by_j: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_j.setdefault(r["jump"], {})[r["cam"]] = r
    y_stars, log_lratios, err_i1, err_p0, d_diffs = [], [], [], [], []
    cam0_lrat_y, cam1_lrat_y = [], []
    for jid, views in sorted(by_j.items()):
        r0, r1 = views.get("camera0"), views.get("camera1")
        if r0 and r1 and r0["base"]["status"] == "ok" and r1["base"]["status"] == "ok":
            tri = two_view.triangulate_landing_y(r0["base"], planes["camera0"], r1["base"], planes["camera1"])
            d0, d1 = r0["base"]["distance_in"], r1["base"]["distance_in"]
            d_diffs.append(d0 - d1)
            if tri is not None:
                y_stars.append(tri["y_ft"])
                err_i1.append(abs(tri["distance_in"] - r0["gt_in"]))
                err_p0.append(abs(d0 - r0["gt_in"]))
                l0, l1 = r0["linfo"]["l_med"], r1["linfo"]["l_med"]
                if l0 and l1:
                    log_lratios.append((tri["y_ft"], math.log(l0 / l1), r0["linfo"]["l_entry"] / r1["linfo"]["l_entry"]))
                if r0["linfo"]["l_takeoff"] and r0["linfo"]["l_entry"]:
                    cam0_lrat_y.append((tri["y_ft"], r0["linfo"]["l_entry"] / r0["linfo"]["l_takeoff"]))
                if r1["linfo"]["l_takeoff"] and r1["linfo"]["l_entry"]:
                    cam1_lrat_y.append((tri["y_ft"], r1["linfo"]["l_entry"] / r1["linfo"]["l_takeoff"]))
    print(f"Paired ok={len(d_diffs)}, I1 ok={len(y_stars)}, mean|d_i1-gt0|={np.mean(err_i1):.4f} vs p0={np.mean(err_p0):.4f}")
    print(f"I1 Y_star p10/p50/p90: {np.percentile(y_stars, [10, 50, 90])}")
    print(f"Y_star vs cam0 L_ent/L_to: r={pearson_spearman([t[0] for t in cam0_lrat_y], [t[1] for t in cam0_lrat_y])}")
    print(f"Y_star vs cam1 L_ent/L_to: r={pearson_spearman([t[0] for t in cam1_lrat_y], [t[1] for t in cam1_lrat_y])}")


if __name__ == "__main__":
    main()
