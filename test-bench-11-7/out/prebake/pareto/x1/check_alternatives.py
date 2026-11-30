"""Check joint (f, R, t) solve, Route A' solve, and why cam1 has +18 in bias."""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))
from dog_diving.pool import homography as Hmod, vanishing as Vmod
from test_bench import manifest as Mmod

# 1. Check joint (f, rvec, t) fit and Route A' for camera1
d1 = json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8"))
H1 = Hmod.normalise_homography(np.array(d1["homography"], float))
pl1 = d1["plane"]
off, L, Wd = pl1["dock_offset_ft"], pl1["length_ft"], pl1["width_ft"]
W1 = np.array([[off + int(t[0]) * L, int(t[1]) * Wd] for t in ("00", "10", "11", "01")])
I1 = np.array([pl1["corners"][t] for t in ("00", "10", "11", "01")])

# Route A' from the quad's two edge pairs
l_a0 = Vmod.line_from_points(I1[0], I1[1])
l_a1 = Vmod.line_from_points(I1[3], I1[2])
l_t0 = Vmod.line_from_points(I1[0], I1[3])
l_t1 = Vmod.line_from_points(I1[1], I1[2])
vp_along = np.cross(l_a0, l_a1)
vp_trans = np.cross(l_t0, l_t1)
cx, cy = d1["lens"]["K"][0][2], d1["lens"]["K"][1][2]
K446 = np.array([[446.3, 0, cx], [0, 446.3, cy], [0, 0, 1.0]])
R_ap, t_ap, info_ap = Hmod.pose_from_vps_and_points(K446, vp_along, vp_trans, W1[:2], I1[:2])
H_ap = Hmod.homography_from_pose(K446, R_ap, t_ap)
rec_ap = Hmod.apply_homography_inv(H_ap, I1)
print("Route A' at f=446.3: rms_px=", info_ap["rms_px"], "far_dx=", float(rec_ap[1, 0] - rec_ap[0, 0]))
px_c = Hmod.apply_homography(H1, np.array([[x, 10.5] for x in (5, 10, 15, 20, 25, 30)]))
print("  Route A' X([5..30]):", [round(float(v), 4) for v in Hmod.apply_homography_inv(H_ap, px_c)[:, 0]])

# 2. Check gt_in and gt (X, Y) across cam0 vs cam1 on paired jumps
RES_PATH = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
res_doc = json.loads(RES_PATH.read_text(encoding="utf-8"))
by_jump = {}
for row in res_doc["rows"]:
    cid = row["clip_id"]
    j, cam = cid.rsplit("_", 1)
    cd = REPO / "analyzed-clips" / cid
    gt = Mmod.read_json(cd / "ground_truth.json")
    run_all = [r for r in row["runs"] if str(r["n_points"]) == "all"][0]
    by_jump.setdefault(j, {})[cam] = {"gt": gt, "run": run_all}

d0 = json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8"))
H0 = Hmod.normalise_homography(np.array(d0["homography"], float))

gt_diffs, d_diffs, gt_y0, gt_y1 = [], [], [], []
for j, cams in sorted(by_jump.items()):
    if "camera0" not in cams or "camera1" not in cams:
        continue
    g0, g1 = cams["camera0"]["gt"], cams["camera1"]["gt"]
    r0, r1 = cams["camera0"]["run"], cams["camera1"]["run"]
    xy0 = Hmod.apply_homography_inv(H0, [[g0["x_px"], g0["y_px"]]])[0]
    xy1 = Hmod.apply_homography_inv(H1, [[g1["x_px"], g1["y_px"]]])[0]
    gt_y0.append(float(xy0[1]))
    gt_y1.append(float(xy1[1]))
    if g0.get("gt_in") is not None and g1.get("gt_in") is not None:
        gt_diffs.append(g1["gt_in"] - g0["gt_in"])
    if r0["score"]["status"] == "ok" and r1["score"]["status"] == "ok":
        d_diffs.append(r1["score"]["distance_in"] - r0["score"]["distance_in"])

print(f"Paired jumps={len(by_jump)}: gt1-gt0 mean={np.mean(gt_diffs):+.2f} median={np.median(gt_diffs):+.2f} in (n={len(gt_diffs)})")
print(f"Paired ok (all): d1-d0 mean={np.mean(d_diffs):+.2f} median={np.median(d_diffs):+.2f} in (n={len(d_diffs)})")
print(f"GT Y_ft: cam0 median={np.median(gt_y0):.2f} (iqr {np.percentile(gt_y0,25):.2f}..{np.percentile(gt_y0,75):.2f}), cam1 median={np.median(gt_y1):.2f} (iqr {np.percentile(gt_y1,25):.2f}..{np.percentile(gt_y1,75):.2f})")
