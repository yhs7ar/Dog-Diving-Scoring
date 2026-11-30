"""Inspect H/K decomposition and re-solve options for camera0 and camera1."""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))
from dog_diving.pool import homography as Hmod, calib as Cmod

PLANES = [
    ("camera0", REPO / "planes/camera0_2026-11-20_01-44-19.pool.json"),
    ("camera1", REPO / "planes/camera1_2026-11-20_01-48-37.pool.json"),
]

def find_best_f(H, cx, cy):
    fs = np.geomspace(150.0, 3000.0, 2000)
    vals = [Hmod.decompose_plane_homography(H, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])).info["orthonormality"] for f in fs]
    i = int(np.argmin(vals))
    lo, hi = fs[max(0, i - 2)], fs[min(len(fs) - 1, i + 2)]
    for f in np.linspace(lo, hi, 2000):
        v = Hmod.decompose_plane_homography(H, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])).info["orthonormality"]
        if v < vals[i]:
            vals[i] = v
            fs[i] = f
    return float(fs[i])

for cam, ppath in PLANES:
    d = json.loads(ppath.read_text(encoding="utf-8"))
    H = Hmod.normalise_homography(np.array(d["homography"], float))
    K0 = np.array(d["lens"]["K"], float)
    cx, cy = K0[0, 2], K0[1, 2]
    f_opt = find_best_f(H, cx, cy)
    K_opt = np.array([[f_opt, 0, cx], [0, f_opt, cy], [0, 0, 1.0]])
    p960 = Hmod.decompose_plane_homography(H, K0)
    popt = Hmod.decompose_plane_homography(H, K_opt)
    H960 = Hmod.homography_from_pose(K0, p960.R, p960.t)
    Hopt = Hmod.homography_from_pose(K_opt, popt.R, popt.t)

    pl = d["plane"]
    off, L, Wd = pl["dock_offset_ft"], pl["length_ft"], pl["width_ft"]
    W_pts = np.array([[off + int(t[0]) * L, int(t[1]) * Wd] for t in ("00", "10", "11", "01")])
    I_pts = np.array([pl["corners"][t] for t in ("00", "10", "11", "01")])
    print(f"=== {cam} ===")
    print(f"  f_opt={f_opt:.4f}, ortho960={p960.info['orthonormality']:.6f}, ortho_opt={popt.info['orthonormality']:.6f}")
    print(f"  C_960={np.round(p960.camera_centre, 3)}, C_opt={np.round(popt.camera_centre, 3)}")
    for lbl, Hx in [("H_orig", H), ("H_pose_960", H960), ("H_pose_opt", Hopt)]:
        rec = Hmod.apply_homography_inv(Hx, I_pts)
        rep = Hmod.apply_homography(Hx, W_pts)
        dx = float(rec[1, 0] - rec[0, 0])
        dy_near = float(rec[3, 1] - rec[0, 1])
        dy_far = float(rec[2, 1] - rec[1, 1])
        rms_ft = float(np.sqrt(np.mean(np.sum((rec - W_pts) ** 2, 1))))
        rms_px = float(np.sqrt(np.mean(np.sum((rep - I_pts) ** 2, 1))))
        print(f"  {lbl:11s}: rms_ft={rms_ft:.6f} rms_px={rms_px:.4f} far_dx={dx:.6f} (true={L}) dy0={dy_near:.4f} dy1={dy_far:.4f}")
        # Probe along centerline Y=10.5
        px_c = Hmod.apply_homography(H, np.array([[x, 10.5] for x in (5, 10, 15, 20, 25, 30)]))
        xw_c = Hmod.apply_homography_inv(Hx, px_c)[:, 0]
        print(f"    centerline X([5..30]): {[round(float(v), 4) for v in xw_c]}")
