"""Probe 3D triangulation + ballistic trajectory fits for I1."""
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
sys.path.insert(0, str(REPO / "out/prebake/pareto/i1"))

import probe_i1 as P  # noqa: E402
from dog_diving.pool import lens as Lmod  # noqa: E402
from test_bench import manifest as Mmod  # noqa: E402
from test_bench.scoring import registry  # noqa: E402
from test_bench.scoring.arc_2d import _select  # noqa: E402


def proj_uv(pose: dict, X: np.ndarray) -> np.ndarray:
    Xc = pose["R"] @ X + pose["t"]
    return np.array([
        pose["K"][0, 0] * Xc[0] / Xc[2] + pose["K"][0, 2],
        pose["K"][1, 1] * Xc[1] / Xc[2] + pose["K"][1, 2],
    ])


def fit_3d_from_tri_pts(pts3: list[tuple[float, np.ndarray]]):
    """Fit X(t), Y(t), Z(t) to triangulated 3D points and intersect Z=0."""
    if len(pts3) < 4:
        return None
    ts = np.array([t for t, _ in pts3], float)
    t0 = ts.mean()
    tc = ts - t0
    X = np.array([p[0] for _, p in pts3], float)
    Y = np.array([p[1] for _, p in pts3], float)
    Z = np.array([p[2] for _, p in pts3], float)
    cx = np.polyfit(tc, X, 1)
    cy = np.polyfit(tc, Y, 1)
    cz = np.polyfit(tc, Z, 2)
    # Solve cz[0]*tc^2 + cz[1]*tc + cz[2] = 0, pick descending root (>= 0 or largest)
    a, b, c = cz
    if abs(a) < 1e-12:
        return None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    roots = [(-b + sq) / (2.0 * a), (-b - sq) / (2.0 * a)]
    # Pick descending root: dz/dtc = 2*a*tc + b < 0, or larger tc if a < 0
    desc = [r for r in roots if (2.0 * a * r + b) < 0]
    t_land = max(desc) if desc else max(roots)
    x_land = float(np.polyval(cx, t_land))
    y_land = float(np.polyval(cy, t_land))
    if not (-5.0 <= x_land <= 40.0):
        return None
    return x_land * 12.0, y_land, float(np.median(Y))


def fit_3d_bundle(p0: dict, p1: dict, pts0: list[dict], pts1: list[dict],
                  const_y: bool = True, dt_shift: float = 0.0):
    """Fit 3D ballistic curve directly to 2D observations in both views."""
    t0 = float(np.mean([p["frame"] for p in pts0] + [p["frame"] for p in pts1]))
    f0 = np.array([p["frame"] - t0 for p in pts0], float)
    u0 = np.array([[p["x"], p["y"]] for p in pts0], float)
    f1 = np.array([p["frame"] - t0 + dt_shift for p in pts1], float)
    u1 = np.array([[p["x"], p["y"]] for p in pts1], float)

    # Init from (x=12, y=8.5, z=1.5)
    if const_y:
        x_init = np.array([12.0, 0.5, 8.5, 1.5, 0.0, -0.018])
    else:
        x_init = np.array([12.0, 0.5, 8.5, 0.0, 1.5, 0.0, -0.018])

    def eval_xyz(par, ts):
        if const_y:
            x0, vx, y0, z0, vz, az = par
            X = x0 + vx * ts
            Y = np.full_like(ts, y0)
            Z = z0 + vz * ts + az * ts * ts
        else:
            x0, vx, y0, vy, z0, vz, az = par
            X = x0 + vx * ts
            Y = y0 + vy * ts
            Z = z0 + vz * ts + az * ts * ts
        return np.stack([X, Y, Z], axis=1)

    def resid(par):
        P0w = eval_xyz(par, f0)
        P1w = eval_xyz(par, f1)
        r = []
        for pose, Pw, uv in [(p0, P0w, u0), (p1, P1w, u1)]:
            Xc = (pose["R"] @ Pw.T + pose["t"][:, None]).T
            zz = np.where(np.abs(Xc[:, 2]) < 1e-6, 1e-6, Xc[:, 2])
            up = pose["K"][0, 0] * Xc[:, 0] / zz + pose["K"][0, 2]
            vp = pose["K"][1, 1] * Xc[:, 1] / zz + pose["K"][1, 2]
            r.append((up - uv[:, 0]).ravel())
            r.append((vp - uv[:, 1]).ravel())
        return np.concatenate(r)

    res = Lmod._least_squares(resid, x_init, max_iter=200)
    par = np.asarray(res.x, dtype=float)
    if const_y:
        x0, vx, y0, z0, vz, az = par
        vy = 0.0
    else:
        x0, vx, y0, vy, z0, vz, az = par
    if abs(az) < 1e-12:
        return None
    disc = vz * vz - 4.0 * az * z0
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    roots = [(-vz + sq) / (2.0 * az), (-vz - sq) / (2.0 * az)]
    desc = [r for r in roots if (2.0 * az * r + vz) < 0]
    t_land = max(desc) if desc else max(roots)
    x_land = float(x0 + vx * t_land)
    y_land = float(y0 + vy * t_land)
    rms = float(np.sqrt(np.mean(res.fun ** 2)))
    if not (-5.0 <= x_land <= 40.0):
        return None
    return x_land * 12.0, y_land, rms


def main():
    p0 = json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text())
    p1 = json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text())
    pose_orig = {"camera0": P.make_pose(p0), "camera1": P.make_pose(p1)}
    pose_x1 = {"camera0": P.make_pose(p0, 362.2215), "camera1": P.make_pose(p1, 446.1398)}
    res = json.loads(next((REPO / "out/prebake/copies").glob("*/results/*.json")).read_text())
    jumps = {}
    for r in res["rows"]:
        j, c = r["clip_id"].rsplit("_", 1)
        jumps.setdefault(j, {})[c] = r
    dc = {j: v for j, v in sorted(jumps.items()) if len(v) == 2}

    rows = []
    for j, v in dc.items():
        g0 = json.loads((REPO / "analyzed-clips" / v["camera0"]["clip_id"] / "ground_truth.json").read_text())
        g1 = json.loads((REPO / "analyzed-clips" / v["camera1"]["clip_id"] / "ground_truth.json").read_text())
        pt_x, _ = P.tri_mid(pose_x1["camera0"], pose_x1["camera1"], [g0["x_px"], g0["y_px"]], [g1["x_px"], g1["y_px"]])
        sel_pts = {}
        outs = {}
        for cam, plane in [("camera0", p0), ("camera1", p1)]:
            cd = REPO / "analyzed-clips" / v[cam]["clip_id"]
            man = Mmod.read_manifest(cd)
            recs = Mmod.read_json(cd / "detections.json")
            pts = [
                {"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
                 "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
                for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None
            ]
            sel_pts[cam] = _select(pts, "flight_run_drop", 20)
            outs[cam] = registry.run("traj_1_2", pts, plane, {"selection": "flight_run_drop", "n_points": 20, "frame_size": [man["meta"]["width"], man["meta"]["height"]]})

        f0 = {p["frame"]: [p["x"], p["y"]] for p in sel_pts["camera0"]}
        f1 = {p["frame"]: [p["x"], p["y"]] for p in sel_pts["camera1"]}
        common = sorted(set(f0) & set(f1))
        pts3_x1 = []
        for f in common:
            px, _ = P.tri_mid(pose_x1["camera0"], pose_x1["camera1"], f0[f], f1[f])
            if px is not None:
                pts3_x1.append((float(f), px))
        fit3 = fit_3d_from_tri_pts(pts3_x1)
        b_cy_x1 = fit_3d_bundle(pose_x1["camera0"], pose_x1["camera1"], sel_pts["camera0"], sel_pts["camera1"], const_y=True)
        b_lin_x1 = fit_3d_bundle(pose_x1["camera0"], pose_x1["camera1"], sel_pts["camera0"], sel_pts["camera1"], const_y=False)
        b_cy_orig = fit_3d_bundle(pose_orig["camera0"], pose_orig["camera1"], sel_pts["camera0"], sel_pts["camera1"], const_y=True)
        # Also test dt_shift = g0["frame"] - g1["frame"] if |diff| <= 2
        df = g0["frame"] - g1["frame"]
        b_cy_sync = fit_3d_bundle(pose_x1["camera0"], pose_x1["camera1"], sel_pts["camera0"], sel_pts["camera1"], const_y=True, dt_shift=float(df) if abs(df) <= 2 else 0.0)
        rows.append({
            "j": j, "gt0": g0["gt_in"], "gt1": g1["gt_in"], "jg": g0["judge_in"],
            "x_gt_x1": pt_x[0] * 12.0, "y_gt_x1": pt_x[1],
            "ok0": outs["camera0"]["status"] == "ok", "ok1": outs["camera1"]["status"] == "ok",
            "d0": outs["camera0"]["distance_in"] if outs["camera0"]["status"] == "ok" else None,
            "fit3": fit3, "b_cy_x1": b_cy_x1, "b_lin_x1": b_lin_x1, "b_cy_orig": b_cy_orig, "b_cy_sync": b_cy_sync,
            "n_c": len(common),
        })

    print(f"Double-cam jumps: {len(rows)}")
    for name, fn in [
        ("cam0(10.5)", lambda r: (r["d0"], 10.5) if r["d0"] is not None else None),
        ("fit3_x1", lambda r: (r["fit3"][0], r["fit3"][1]) if r["fit3"] else None),
        ("bundle_constY_x1", lambda r: (r["b_cy_x1"][0], r["b_cy_x1"][1]) if r["b_cy_x1"] else None),
        ("bundle_linY_x1", lambda r: (r["b_lin_x1"][0], r["b_lin_x1"][1]) if r["b_lin_x1"] else None),
        ("bundle_constY_orig", lambda r: (r["b_cy_orig"][0], r["b_cy_orig"][1]) if r["b_cy_orig"] else None),
        ("bundle_constY_sync", lambda r: (r["b_cy_sync"][0], r["b_cy_sync"][1]) if r["b_cy_sync"] else None),
    ]:
        vals = [(r, fn(r)) for r in rows]
        ok = [(r, v) for r, v in vals if v is not None and -60 <= v[0] <= 480]
        eg0 = [abs(v[0] - r["gt0"]) for r, v in ok]
        egx = [abs(v[0] - r["x_gt_x1"]) for r, v in ok]
        ejg = [abs(v[0] - r["jg"]) for r, v in ok]
        ye = [abs(v[1] - r["y_gt_x1"]) for r, v in ok]
        print(f"  {name:20s} ok={len(ok):2d}/38 | gt0:{np.mean(eg0):6.2f} (med {np.median(eg0):5.2f}, <=6:{sum(x<=6 for x in eg0):2d}) | gtx1:{np.mean(egx):6.2f} | jg:{np.mean(ejg):6.2f} (<=6:{sum(x<=6 for x in ejg):2d}) | |Y-Ygtx1| med:{np.median(ye):5.2f} mean:{np.mean(ye):5.2f}")


if __name__ == "__main__":
    main()
