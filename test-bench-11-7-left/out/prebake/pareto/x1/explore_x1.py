"""Explore X1: H/K re-solve effects on camera0 and camera1 window='all' scores."""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))
from dog_diving import trajectory as traj_mod
from dog_diving.pool import homography as Hmod, calib as Cmod
from test_bench import manifest as Mmod
from test_bench.scoring import registry

RES_PATH = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
res_doc = json.loads(RES_PATH.read_text(encoding="utf-8"))
clip_ids = [r["clip_id"] for r in res_doc["rows"]]

def best_f_and_pose(H, cx, cy):
    fs = np.geomspace(150.0, 3000.0, 2000)
    vals = [Hmod.decompose_plane_homography(H, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])).info["orthonormality"] for f in fs]
    i = int(np.argmin(vals))
    lo, hi = fs[max(0, i - 2)], fs[min(len(fs) - 1, i + 2)]
    best_f, best_v = float(fs[i]), vals[i]
    for f in np.linspace(lo, hi, 2000):
        v = Hmod.decompose_plane_homography(H, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])).info["orthonormality"]
        if v < best_v:
            best_v, best_f = v, float(f)
    K = np.array([[best_f, 0, cx], [0, best_f, cy], [0, 0, 1.0]])
    pose = Hmod.decompose_plane_homography(H, K)
    return best_f, K, pose

# Build re-solved plane docs
planes = {}
for cam, fn in [("camera0", "camera0_2026-11-20_01-44-19.pool.json"),
                ("camera1", "camera1_2026-11-20_01-48-37.pool.json")]:
    d = json.loads((REPO / "planes" / fn).read_text(encoding="utf-8"))
    H = Hmod.normalise_homography(np.array(d["homography"], float))
    cx, cy = d["lens"]["K"][0][2], d["lens"]["K"][1][2]
    f_imp, K_imp, pose_imp = best_f_and_pose(H, cx, cy)
    H_imp = Hmod.homography_from_pose(K_imp, pose_imp.R, pose_imp.t)
    d_imp = json.loads(json.dumps(d))
    d_imp["homography"] = H_imp.tolist()
    d_imp["lens"]["K"] = K_imp.tolist()
    d_imp["lens"]["source"] = "implied_focal"
    d_imp["pose"]["R"] = pose_imp.R.tolist()
    d_imp["pose"]["t"] = pose_imp.t.tolist()
    d_imp["pose"]["orthonormality"] = pose_imp.info["orthonormality"]
    planes[cam] = {"orig": d, "imp": d_imp, "f_imp": f_imp}

for cam in ("camera0", "camera1"):
    sub = [c for c in clip_ids if c.endswith("_" + cam)]
    diffs, abs_orig, abs_imp, j_orig, j_imp = [], [], [], [], []
    ok_orig = ok_imp = 0
    for cid in sub:
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        gt = Mmod.read_json(cd / "ground_truth.json")
        pts = traj_mod.assemble(recs)
        meta = man["meta"]
        cfg = {"selection": "last_n", "n_points": "all", "frame_size": [int(meta["width"]), int(meta["height"])]}
        s0 = registry.run("traj_1_2", pts, planes[cam]["orig"], cfg)
        s1 = registry.run("traj_1_2", pts, planes[cam]["imp"], cfg)
        if s0["status"] == "ok": ok_orig += 1
        if s1["status"] == "ok": ok_imp += 1
        if s0["status"] == "ok" and s1["status"] == "ok":
            d0, d1 = s0["distance_in"], s1["distance_in"]
            g, j = gt["gt_in"], gt.get("judge_in")
            diffs.append(d1 - d0)
            abs_orig.append(abs(d0 - g))
            abs_imp.append(abs(d1 - g))
            if gt.get("judge_present") and j is not None:
                j_orig.append(abs(d0 - j))
                j_imp.append(abs(d1 - j))
    print(f"{cam}: n={len(sub)}, ok={ok_orig}/{ok_imp}, mean(d1-d0)={np.mean(diffs):+.4f}, max|d1-d0|={np.max(np.abs(diffs)):.4f}")
    print(f"  |d-gt|: orig={np.mean(abs_orig):.4f} -> imp={np.mean(abs_imp):.4f} (delta={np.mean(abs_imp)-np.mean(abs_orig):+.4f})")
    print(f"  |d-judge|: orig={np.mean(j_orig):.4f} -> imp={np.mean(j_imp):.4f}")
