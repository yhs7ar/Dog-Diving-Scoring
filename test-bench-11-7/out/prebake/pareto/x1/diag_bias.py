"""Decompose camera0 and camera1 |d - gt| bias into Y-centerline parallax vs parabola/contact."""
import json, math, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))
from dog_diving.pool import homography as Hmod
from test_bench import manifest as Mmod

RES_PATH = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
res_doc = json.loads(RES_PATH.read_text(encoding="utf-8"))

planes = {
    "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
    "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
}

def cross_at_y(H, coeffs, yc):
    p = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]]))
    line = np.cross([p[0, 0], p[0, 1], 1.0], [p[1, 0], p[1, 1], 1.0])
    a, b, c = coeffs["a"], coeffs["b"], coeffs["c"]
    A, B, C = a * line[1], b * line[1] + line[0], c * line[1] + line[2]
    disc = B * B - 4 * A * C
    if abs(A) < 1e-12 or disc < 0:
        return None
    sq = math.sqrt(disc)
    best = None
    for xr in [(-B + sq) / (2 * A), (-B - sq) / (2 * A)]:
        yr = a * xr * xr + b * xr + c
        Xw = float(Hmod.apply_homography_inv(H, [[xr, yr]])[0, 0])
        if -5.0 <= Xw <= 40.0 and (best is None or Xw > best):
            best = Xw
    return best * 12.0

for cam in ("camera0", "camera1"):
    H = np.array(planes[cam]["homography"], float)
    d_minus_gt, y_gt_list, term_y, term_para = [], [], [], []
    entry_x_gt_x, entry_y_gt_y = [], []
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        if not cid.endswith("_" + cam):
            continue
        r_all = [r for r in row["runs"] if str(r["n_points"]) == "all"][0]
        sc = r_all["score"]
        if sc["status"] != "ok":
            continue
        gt = Mmod.read_json(REPO / "analyzed-clips" / cid / "ground_truth.json")
        gt_in = gt["gt_in"]
        xy_gt = Hmod.apply_homography_inv(H, [[gt["x_px"], gt["y_px"]]])[0]
        y_gt = float(xy_gt[1])
        y_gt_list.append(y_gt)
        d0 = float(sc["distance_in"])
        d_minus_gt.append(d0 - gt_in)
        entry_x_gt_x.append(sc["entry_px"][0] - gt["x_px"])
        entry_y_gt_y.append(sc["entry_px"][1] - gt["y_px"])
        dy_d = cross_at_y(H, sc["fit"]["coeffs"], y_gt)
        if dy_d is not None:
            term_y.append(d0 - dy_d)
            term_para.append(dy_d - gt_in)
    print(f"=== {cam} (n_ok={len(d_minus_gt)}, n_y_cross={len(term_y)}) ===")
    print(f"  gt Y_ft: mean={np.mean(y_gt_list):.2f}, median={np.median(y_gt_list):.2f}")
    print(f"  d(10.5) - gt: mean={np.mean(d_minus_gt):+.2f}, median={np.median(d_minus_gt):+.2f}, |·| mean={np.mean(np.abs(d_minus_gt)):.2f}")
    print(f"  Y-term (d(10.5) - d(Y_gt)): mean={np.mean(term_y):+.2f}, median={np.median(term_y):+.2f}")
    print(f"  Para/contact term (d(Y_gt) - gt): mean={np.mean(term_para):+.2f}, median={np.median(term_para):+.2f}, |·| mean={np.mean(np.abs(term_para)):.2f}")
    print(f"  entry_px - gt_px: dx mean={np.mean(entry_x_gt_x):+.1f} px, dy mean={np.mean(entry_y_gt_y):+.1f} px")
