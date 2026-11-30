"""M1 diagnostic: baseline parity, takeoff slope vs parabola slope, failed clips."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving import trajectory as Tmod
from dog_diving.pool import calib as Cmod, homography as Hmod, lens as Lmod
from test_bench import manifest as Mmod
from test_bench.scoring import registry, two_view
from test_bench.scoring.arc_2d import _select as select_points

def cam_of(cid: str) -> str:
    return "camera0" if cid.endswith("_camera0") else "camera1"

def pool_basis(plane_doc: dict) -> tuple[np.ndarray, np.ndarray]:
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    lens = Cmod.lens_from_document(plane_doc)
    pts_u = Hmod.apply_homography(H, np.array([[0.0, 10.5], [35.0, 10.5]], dtype=float))
    pts_r = Lmod.distort_points(pts_u, lens) if lens is not None else pts_u
    u = pts_r[1] - pts_r[0]
    u = u / np.linalg.norm(u)
    v = np.array([-u[1], u[0]], dtype=float)
    if v[1] > 0:
        v = -v
    return u, v

def main() -> None:
    cids = sorted({r["clip"] for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))})
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    bases = {cam: pool_basis(doc) for cam, doc in planes.items()}
    ok_errs, failed, slope_diffs = [], [], []
    by_jump = {}
    for cid in cids:
        cdir = REPO / "analyzed-clips" / cid
        cam = cam_of(cid)
        u_pool, v_up = bases[cam]
        man = Mmod.read_manifest(cdir)
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        dets = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        fsize = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        pts = Tmod.assemble(recs)
        res = registry.run("traj_1_2", pts, planes[cam], {"selection": "flight_run_drop", "n_points": 20, "frame_size": fsize})
        by_jump.setdefault(cid.rsplit("_", 1)[0], {})[cam] = (res, gt)
        sel = select_points(pts, "flight_run_drop", 20)
        by_f = {int(r["frame"]): r for r in recs}
        thetas = []
        for p in sel[:3]:
            r = by_f.get(int(p["frame"]))
            if r and r.get("nose") and r.get("tailset"):
                b = np.array([float(r["nose"][0]) - float(r["tailset"][0]), float(r["nose"][1]) - float(r["tailset"][1])])
                thetas.append(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool))))
        theta0 = float(np.median(thetas)) if thetas else None
        if res["status"] == "ok":
            err = abs(res["distance_in"] - gt["gt_in"])
            ok_errs.append(err)
            c = res["fit"]["coeffs"]
            x0 = float(sel[0]["x"])
            dydx = 2.0 * c["a"] * x0 + c["b"]
            tan_vec = np.array([1.0, dydx]) * (-1.0 if sel[-1]["x"] < sel[0]["x"] else 1.0)
            theta_fit = math.atan2(float(np.dot(tan_vec, v_up)), float(np.dot(tan_vec, u_pool)))
            if theta0 is not None:
                slope_diffs.append((cid, math.degrees(theta0), math.degrees(theta_fit), err, len(sel)))
        else:
            failed.append((cid, res["status"], len(sel), math.degrees(theta0) if theta0 is not None else None, res.get("failure", {}).get("reason")))
    print(f"ok={len(ok_errs)}/{len(cids)} mean={np.mean(ok_errs):.4f} med={np.median(ok_errs):.4f} le5={sum(e<=5 for e in ok_errs)} le6={sum(e<=6 for e in ok_errs)}")
    print("Failed clips:", len(failed))
    for f in failed:
        print(" ", f)
    diffs = [t_fit - t0 for _, t0, t_fit, _, _ in slope_diffs]
    print(f"theta_fit - theta_body_takeoff (deg): n={len(diffs)}, mean={np.mean(diffs):.2f}, med={np.median(diffs):.2f}, std={np.std(diffs):.2f}")

if __name__ == "__main__":
    main()
