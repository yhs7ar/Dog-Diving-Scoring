"""Diagnostic probe for I1 two-view landing-Y triangulation."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(
    r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7"
)
sys.path.insert(0, str(REPO / "src"))

from dog_diving.pool import homography as Hmod  # noqa: E402
from test_bench import manifest as Mmod         # noqa: E402
from test_bench.scoring import registry         # noqa: E402


def make_pose(doc: dict, f_new: float | None = None) -> dict:
    H0 = Hmod.normalise_homography(np.array(doc["homography"], float))
    K = np.array(doc["lens"]["K"], float)
    if f_new is not None:
        K = np.array([[f_new, 0.0, K[0, 2]],
                      [0.0, f_new, K[1, 2]],
                      [0.0, 0.0, 1.0]])
        dec = Hmod.decompose_plane_homography(H0, K)
        R, t = dec.R, dec.t
        Hp = Hmod.homography_from_pose(K, R, t)
    else:
        R = np.array(doc["pose"]["R"], float)
        t = np.array(doc["pose"]["t"], float)
        Hp = H0
    C = -(R.T @ t)
    return {"K": K, "R": R, "t": t, "C": C, "H": Hp}


def tri_mid(pA: dict, pB: dict, uv0, uv1):
    d0 = pA["R"].T @ np.linalg.solve(pA["K"], [uv0[0], uv0[1], 1.0])
    d0 /= np.linalg.norm(d0)
    d1 = pB["R"].T @ np.linalg.solve(pB["K"], [uv1[0], uv1[1], 1.0])
    d1 /= np.linalg.norm(d1)
    C0, C1 = pA["C"], pB["C"]
    w0 = C0 - C1
    b, d, e = float(d0 @ d1), float(d0 @ w0), float(d1 @ w0)
    denom = 1.0 - b * b
    if denom < 1e-12:
        return None, None
    s0, s1 = (b * e - d) / denom, (e - b * d) / denom
    p = 0.5 * ((C0 + s0 * d0) + (C1 + s1 * d1))
    gap = float(np.linalg.norm((C0 + s0 * d0) - (C1 + s1 * d1)))
    return p, gap


def cross_at_y(H: np.ndarray, coeffs: dict, yc: float) -> float | None:
    p = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]], float))
    line = np.cross([p[0, 0], p[0, 1], 1.0], [p[1, 0], p[1, 1], 1.0])
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    A, B, C = a * line[1], b * line[1] + line[0], c * line[1] + line[2]
    disc = B * B - 4.0 * A * C
    if abs(A) < 1e-12 or disc < 0.0:
        return None
    sq = math.sqrt(disc)
    best = None
    for xr in [(-B + sq) / (2.0 * A), (-B - sq) / (2.0 * A)]:
        yr = a * xr * xr + b * xr + c
        Xw = float(Hmod.apply_homography_inv(H, [[xr, yr]])[0, 0])
        if -5.0 <= Xw <= 40.0 and (best is None or Xw > best):
            best = Xw
    return None if best is None else best * 12.0


def solve_x0_eq_x1(H0, c0, H1, c1):
    ys = np.linspace(-5.0, 26.0, 621)
    diffs = []
    for y in ys:
        d0, d1 = cross_at_y(H0, c0, y), cross_at_y(H1, c1, y)
        diffs.append(None if (d0 is None or d1 is None) else (d0 - d1))
    roots = []
    for k in range(len(ys) - 1):
        if diffs[k] is not None and diffs[k + 1] is not None:
            if diffs[k] == 0 or diffs[k] * diffs[k + 1] < 0:
                lo, hi, flo = ys[k], ys[k + 1], diffs[k]
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    d0m, d1m = cross_at_y(H0, c0, mid), cross_at_y(H1, c1, mid)
                    if d0m is None or d1m is None:
                        break
                    fm = d0m - d1m
                    if flo * fm <= 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                roots.append(0.5 * (lo + hi))
    if not roots:
        return None, None
    in_pool = [y for y in roots if 0.0 <= y <= 21.0]
    y_star = min(in_pool, key=lambda y: abs(y - 10.5)) if in_pool else min(
        roots, key=lambda y: abs(y - 10.5)
    )
    return y_star, cross_at_y(H0, c0, y_star)


def main():
    p0 = json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text())
    p1 = json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text())
    pose_orig = {"camera0": make_pose(p0), "camera1": make_pose(p1)}
    pose_x1 = {"camera0": make_pose(p0, 362.2215), "camera1": make_pose(p1, 446.1398)}

    res = json.loads(next((REPO / "out/prebake/copies").glob("*/results/*.json")).read_text())
    jumps = {}
    for r in res["rows"]:
        j, c = r["clip_id"].rsplit("_", 1)
        jumps.setdefault(j, {})[c] = r
    dc = {j: v for j, v in sorted(jumps.items()) if len(v) == 2}

    for sel, npw in [("flight_run_drop", 20), ("last_n", 20), ("last_n", "all")]:
        rows = []
        for j, v in dc.items():
            g0 = json.loads((REPO / "analyzed-clips" / v["camera0"]["clip_id"] / "ground_truth.json").read_text())
            g1 = json.loads((REPO / "analyzed-clips" / v["camera1"]["clip_id"] / "ground_truth.json").read_text())
            pt_x, _ = tri_mid(pose_x1["camera0"], pose_x1["camera1"], [g0["x_px"], g0["y_px"]], [g1["x_px"], g1["y_px"]])
            outs, pts_by = {}, {}
            for cam, plane in [("camera0", p0), ("camera1", p1)]:
                cd = REPO / "analyzed-clips" / v[cam]["clip_id"]
                man = Mmod.read_manifest(cd)
                recs = Mmod.read_json(cd / "detections.json")
                pts = [
                    {"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
                     "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
                    for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None
                ]
                pts_by[cam] = pts
                outs[cam] = registry.run(
                    "traj_1_2", pts, plane,
                    {"selection": sel, "n_points": npw,
                     "frame_size": [man["meta"]["width"], man["meta"]["height"]]},
                )
            if outs["camera0"]["status"] == "ok" and outs["camera1"]["status"] == "ok":
                y_star, d_star = solve_x0_eq_x1(
                    pose_orig["camera0"]["H"], outs["camera0"]["fit"]["coeffs"],
                    pose_orig["camera1"]["H"], outs["camera1"]["fit"]["coeffs"],
                )
                y_x1, d_x1 = solve_x0_eq_x1(
                    pose_x1["camera0"]["H"], outs["camera0"]["fit"]["coeffs"],
                    pose_x1["camera1"]["H"], outs["camera1"]["fit"]["coeffs"],
                )
                f0 = {p["frame"]: [p["x"], p["y"]] for p in pts_by["camera0"]}
                f1 = {p["frame"]: [p["x"], p["y"]] for p in pts_by["camera1"]}
                common = sorted(set(f0) & set(f1))
                y3d_o, y3d_x = [], []
                for f in common:
                    po, _ = tri_mid(pose_orig["camera0"], pose_orig["camera1"], f0[f], f1[f])
                    px, _ = tri_mid(pose_x1["camera0"], pose_x1["camera1"], f0[f], f1[f])
                    if po is not None:
                        y3d_o.append(po[1])
                    if px is not None:
                        y3d_x.append(px[1])
                y3dx_med = float(np.median(y3d_x)) if y3d_x else None
                y3do_med = float(np.median(y3d_o)) if y3d_o else None
                rows.append({
                    "j": j, "y_star": y_star, "d_star": d_star, "y_x1": y_x1, "d_x1": d_x1,
                    "y_gt_x1": pt_x[1], "x_gt_x1_in": pt_x[0] * 12.0,
                    "gt0": g0["gt_in"], "gt1": g1["gt_in"], "jg": g0["judge_in"],
                    "d0": outs["camera0"]["distance_in"], "d1": outs["camera1"]["distance_in"],
                    "y3d_o": y3do_med, "y3d_x": y3dx_med, "n_common": len(common),
                    "d0_at_y3dx": cross_at_y(pose_orig["camera0"]["H"], outs["camera0"]["fit"]["coeffs"], y3dx_med) if y3dx_med is not None else None,
                    "d0_at_y3do": cross_at_y(pose_orig["camera0"]["H"], outs["camera0"]["fit"]["coeffs"], y3do_med) if y3do_med is not None else None,
                })
        print(f"--- {sel} n={npw}: both_ok={len(rows)} ---")
        for key, label in [
            ("d0", "cam0(10.5)"), ("d1", "cam1(10.5)"),
            ("d_star", "parab_orig"), ("d_x1", "parab_x1"),
            ("d0_at_y3do", "cam0(Y3d_orig)"), ("d0_at_y3dx", "cam0(Y3d_x1)"),
        ]:
            sub = [r for r in rows if r[key] is not None]
            eg0 = [abs(r[key] - r["gt0"]) for r in sub]
            egx = [abs(r[key] - r["x_gt_x1_in"]) for r in sub]
            ejg = [abs(r[key] - r["jg"]) for r in sub]
            sg0 = [r[key] - r["gt0"] for r in sub]
            sjg = [r[key] - r["jg"] for r in sub]
            print(
                f"  {label:14s} n={len(sub):2d} | gt0:{np.mean(eg0):5.2f} (med {np.median(eg0):5.2f}, sgn {np.mean(sg0):+6.2f}, <=6:{sum(x<=6 for x in eg0):2d}) "
                f"| gt_x1:{np.mean(egx):5.2f} | jg:{np.mean(ejg):5.2f} (sgn {np.mean(sjg):+6.2f}, <=6:{sum(x<=6 for x in ejg):2d})"
            )
        sub_p = [r for r in rows if r["y_star"] is not None]
        print("  Y_err vs Y_gt_x1: parab_orig med/mean=", np.median([abs(r["y_star"] - r["y_gt_x1"]) for r in sub_p]), np.mean([abs(r["y_star"] - r["y_gt_x1"]) for r in sub_p]))
        sub_3 = [r for r in rows if r["y3d_x"] is not None]
        print("  Y_err vs Y_gt_x1: Y3d_x1     med/mean=", np.median([abs(r["y3d_x"] - r["y_gt_x1"]) for r in sub_3]), np.mean([abs(r["y3d_x"] - r["y_gt_x1"]) for r in sub_3]))
        print("  Y_err vs Y_gt_x1: Y3d_orig   med/mean=", np.median([abs(r["y3d_o"] - r["y_gt_x1"]) for r in sub_3]), np.mean([abs(r["y3d_o"] - r["y_gt_x1"]) for r in sub_3]))
        if sel == "flight_run_drop":
            for r in sorted(sub_p, key=lambda x: -abs(x["d_star"] - x["gt0"]))[:10]:
                print(
                    f"    {r['j']}: Y*={r['y_star']:5.2f} Y3x={r['y3d_x'] if r['y3d_x'] else -1:5.2f} Ygt_x1={r['y_gt_x1']:5.2f} | "
                    f"d0={r['d0']:6.1f} d1={r['d1']:6.1f} d*={r['d_star']:6.1f} d3x={r['d0_at_y3dx'] if r['d0_at_y3dx'] else -1:6.1f} | "
                    f"gt0={r['gt0']:6.1f} gt1={r['gt1']:6.1f} jg={r['jg']:6.1f}"
                )


if __name__ == "__main__":
    main()
