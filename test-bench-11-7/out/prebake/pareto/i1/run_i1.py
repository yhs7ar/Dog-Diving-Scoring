"""I1 — two-view landing-Y triangulation (replace assumed Y_c = 10.5 ft).

Evaluates across the 38 double-camera jumps (and full 45-jump suite with
prefer_cam0 fallback) using both original plane geometry (K/R/t/H) and X1
implied-focal geometry (f_opt: camera0=362.2215 px, camera1=446.1398 px):
  1. Control verification vs results JSON + ab/e5_ctl.csv (max_diff = 0.0 in).
  2. Stereo GT validation (orig vs X1 K/R/t on clicked gt0/gt1 pixels).
  3. Sync-free water-plane parabola intersection X_0(Y) = X_1(Y) (traj_1_2 and
     traj_time_2d), plus Y=8.2 empirical constant baseline.
  4. 3D ray-pair triangulation (matched frames -> median Y and 3D ballistic
     Z(t)=0 crossing) and 3D ballistic bundle adjustment (orig vs X1 K/R/t).
  5. Full 45-jump comparison vs prefer_cam0 (I7) and I10 LOO output calibration.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving.pool import homography as Hmod  # noqa: E402
from dog_diving.pool import lens as Lmod        # noqa: E402
from test_bench import manifest as Mmod         # noqa: E402
from test_bench.scoring import registry         # noqa: E402
from test_bench.scoring.arc_2d import _select   # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "i1"
F_OPT = {"camera0": 362.2215, "camera1": 446.1398}


def jump_of(cid: str) -> str:
    return cid.rsplit("_", 1)[0]


def cam_of(cid: str) -> str:
    return "camera0" if cid.endswith("_camera0") else "camera1"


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
        ortho = float(dec.info["orthonormality"])
    else:
        R = np.array(doc["pose"]["R"], float)
        t = np.array(doc["pose"]["t"], float)
        Hp = H0
        ortho = float(doc["pose"]["orthonormality"])
    C = -(R.T @ t)
    return {"K": K, "R": R, "t": t, "C": C, "H": Hp, "ortho": ortho}


def tri_midpoint(pA: dict, pB: dict, uv0, uv1) -> tuple[np.ndarray | None, float | None]:
    d0 = pA["R"].T @ np.linalg.solve(pA["K"], [float(uv0[0]), float(uv0[1]), 1.0])
    d0 /= np.linalg.norm(d0)
    d1 = pB["R"].T @ np.linalg.solve(pB["K"], [float(uv1[0]), float(uv1[1]), 1.0])
    d1 /= np.linalg.norm(d1)
    C0, C1 = pA["C"], pB["C"]
    w0 = C0 - C1
    b, d, e = float(d0 @ d1), float(d0 @ w0), float(d1 @ w0)
    denom = 1.0 - b * b
    if denom < 1e-12:
        return None, None
    s0, s1 = (b * e - d) / denom, (e - b * d) / denom
    p0_hit, p1_hit = C0 + s0 * d0, C1 + s1 * d1
    return 0.5 * (p0_hit + p1_hit), float(np.linalg.norm(p0_hit - p1_hit))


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


def cross_t2d_at_y(H: np.ndarray, fit: dict, yc: float) -> float | None:
    p = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]], float))
    line = np.cross([p[0, 0], p[0, 1], 1.0], [p[1, 0], p[1, 1], 1.0])
    cx, cy = fit["coeffs"]["x"], fit["coeffs"]["y"]
    A = line[0] * cx[0] + line[1] * cy[0]
    B = line[0] * cx[1] + line[1] * cy[1]
    C = line[0] * cx[2] + line[1] * cy[2] + line[2]
    if abs(A) < 1e-12:
        return None
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    best = None
    for tc in [(-B + sq) / (2.0 * A), (-B - sq) / (2.0 * A)]:
        xr = cx[0] * tc * tc + cx[1] * tc + cx[2]
        yr = cy[0] * tc * tc + cy[1] * tc + cy[2]
        Xw = float(Hmod.apply_homography_inv(H, [[xr, yr]])[0, 0])
        if -5.0 <= Xw <= 40.0 and (best is None or Xw > best):
            best = Xw
    return None if best is None else best * 12.0


def solve_y_intersection(fn0, fn1) -> tuple[float | None, float | None, int]:
    ys = np.linspace(-5.0, 26.0, 621)
    diffs = []
    for y in ys:
        d0, d1 = fn0(float(y)), fn1(float(y))
        diffs.append(None if (d0 is None or d1 is None) else (d0 - d1))
    roots: list[float] = []
    for k in range(len(ys) - 1):
        if diffs[k] is not None and diffs[k + 1] is not None:
            if diffs[k] == 0.0 or diffs[k] * diffs[k + 1] < 0.0:
                lo, hi, flo = float(ys[k]), float(ys[k + 1]), float(diffs[k])
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    d0m, d1m = fn0(mid), fn1(mid)
                    if d0m is None or d1m is None:
                        break
                    fm = d0m - d1m
                    if flo * fm <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                roots.append(0.5 * (lo + hi))
    if not roots:
        return None, None, 0
    in_pool = [y for y in roots if 0.0 <= y <= 21.0]
    y_star = min(in_pool, key=lambda y: abs(y - 10.5)) if in_pool else min(
        roots, key=lambda y: abs(y - 10.5)
    )
    return float(y_star), fn0(float(y_star)), len(roots)


def fit_3d_points(pts3: list[tuple[float, np.ndarray]]) -> tuple[float, float, float] | None:
    if len(pts3) < 4:
        return None
    ts = np.array([t for t, _ in pts3], float)
    tc = ts - ts.mean()
    X = np.array([p[0] for _, p in pts3], float)
    Y = np.array([p[1] for _, p in pts3], float)
    Z = np.array([p[2] for _, p in pts3], float)
    cx = np.polyfit(tc, X, 1)
    cy = np.polyfit(tc, Y, 1)
    cz = np.polyfit(tc, Z, 2)
    a, b, c = cz
    if abs(a) < 1e-12:
        return None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    roots = [(-b + sq) / (2.0 * a), (-b - sq) / (2.0 * a)]
    desc = [r for r in roots if (2.0 * a * r + b) < 0.0]
    t_land = max(desc) if desc else max(roots)
    x_land = float(np.polyval(cx, t_land))
    y_land = float(np.polyval(cy, t_land))
    if not (-5.0 <= x_land <= 40.0):
        return None
    return x_land * 12.0, y_land, float(np.median(Y))


def fit_3d_bundle(p0: dict, p1: dict, pts0: list[dict], pts1: list[dict],
                  const_y: bool = True, dt_shift: float = 0.0) -> tuple[float, float, float] | None:
    if len(pts0) < 3 or len(pts1) < 3:
        return None
    t0 = float(np.mean([p["frame"] for p in pts0] + [p["frame"] for p in pts1]))
    f0 = np.array([p["frame"] - t0 for p in pts0], float)
    u0 = np.array([[p["x"], p["y"]] for p in pts0], float)
    f1 = np.array([p["frame"] - t0 + dt_shift for p in pts1], float)
    u1 = np.array([[p["x"], p["y"]] for p in pts1], float)
    x_init = np.array([12.0, 0.5, 8.5, 1.5, 0.0, -0.018]) if const_y else np.array(
        [12.0, 0.5, 8.5, 0.0, 1.5, 0.0, -0.018]
    )

    def resid(par: np.ndarray) -> np.ndarray:
        out = []
        for pose, ts, uv in [(p0, f0, u0), (p1, f1, u1)]:
            if const_y:
                x0, vx, y0, z0, vz, az = par
                Pw = np.stack([x0 + vx * ts, np.full_like(ts, y0), z0 + vz * ts + az * ts * ts], axis=1)
            else:
                x0, vx, y0, vy, z0, vz, az = par
                Pw = np.stack([x0 + vx * ts, y0 + vy * ts, z0 + vz * ts + az * ts * ts], axis=1)
            Xc = (pose["R"] @ Pw.T + pose["t"][:, None]).T
            zz = np.where(np.abs(Xc[:, 2]) < 1e-6, 1e-6, Xc[:, 2])
            out.append(pose["K"][0, 0] * Xc[:, 0] / zz + pose["K"][0, 2] - uv[:, 0])
            out.append(pose["K"][1, 1] * Xc[:, 1] / zz + pose["K"][1, 2] - uv[:, 1])
        return np.concatenate(out)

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
    desc = [r for r in roots if (2.0 * az * r + vz) < 0.0]
    t_land = max(desc) if desc else max(roots)
    x_land = float(x0 + vx * t_land)
    y_land = float(y0 + vy * t_land)
    if not (-5.0 <= x_land <= 40.0):
        return None
    rms = float(np.sqrt(np.mean(res.fun ** 2)))
    return x_land * 12.0, y_land, rms


def summarize_method(rows: list[dict], key: str, y_key: str | None = None) -> dict:
    sub = [r for r in rows if r.get(key) is not None]
    if not sub:
        return {"n_ok": 0}
    d = np.array([r[key] for r in sub], float)
    out: dict = {"n_ok": int(len(sub))}
    for ref_k, label in [("gt0", "gt0"), ("gt1", "gt1"), ("x_gt_x1", "gt_x1"), ("jg", "judge")]:
        has = [i for i, r in enumerate(sub) if r.get(ref_k) is not None]
        if not has:
            continue
        di = d[has]
        ri = np.array([sub[i][ref_k] for i in has], float)
        diff = di - ri
        adiff = np.abs(diff)
        out[label] = {
            "n": int(len(has)),
            "mean_abs": float(adiff.mean()),
            "median_abs": float(np.median(adiff)),
            "signed_mean": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
            "le_3": int((adiff <= 3.0).sum()),
            "le_6": int((adiff <= 6.0).sum()),
            "le_12": int((adiff <= 12.0).sum()),
        }
    if y_key:
        ys = np.array([r[y_key] for r in sub if r.get(y_key) is not None], float)
        y_x1 = np.array([r["y_gt_x1"] for r in sub if r.get(y_key) is not None], float)
        y_0 = np.array([r["y_gt0"] for r in sub if r.get(y_key) is not None], float)
        y_1 = np.array([r["y_gt1"] for r in sub if r.get(y_key) is not None], float)
        out["y_ft"] = {
            "mean": float(ys.mean()),
            "median": float(np.median(ys)),
            "err_vs_y_gt_x1_abs_med": float(np.median(np.abs(ys - y_x1))),
            "err_vs_y_gt_x1_abs_mean": float(np.mean(np.abs(ys - y_x1))),
            "err_vs_y_gt_x1_signed_mean": float(np.mean(ys - y_x1)),
            "err_vs_y_gt_x1_signed_med": float(np.median(ys - y_x1)),
            "err_vs_y_gt0_abs_med": float(np.median(np.abs(ys - y_0))),
            "err_vs_y_gt1_abs_med": float(np.median(np.abs(ys - y_1))),
        }
    return out


def paired_delta_ci(rows: list[dict], key_a: str, key_ref: str, target_k: str,
                    n_boot: int = 4000, seed: int = 2026) -> dict:
    sub = [r for r in rows if r.get(key_a) is not None and r.get(key_ref) is not None and r.get(target_k) is not None]
    if not sub:
        return {"n": 0}
    deltas = np.array([abs(r[key_a] - r[target_k]) - abs(r[key_ref] - r[target_k]) for r in sub], float)
    rng = random.Random(seed)
    n = len(deltas)
    boots = sorted(
        float(np.mean([deltas[rng.randrange(n)] for _ in range(n)]))
        for _ in range(n_boot)
    )
    return {
        "n": int(n),
        "mean_delta_in": float(deltas.mean()),
        "median_delta_in": float(np.median(deltas)),
        "ci95": [float(boots[int(0.025 * n_boot)]), float(boots[int(0.975 * n_boot)])],
        "improved_n": int((deltas < 0.0).sum()),
        "worsened_n": int((deltas > 0.0).sum()),
    }


def loo_judge_trim(rows: list[dict], key: str, mode: str) -> dict:
    sub = [r for r in rows if r.get(key) is not None and r.get("jg") is not None]
    errs, preds = [], []
    for i, r in enumerate(sub):
        tr = [sub[k] for k in range(len(sub)) if k != i]
        x = np.array([t[key] for t in tr], float)
        y = np.array([t["jg"] for t in tr], float)
        if mode == "offset":
            pred = r[key] + float(np.mean(y - x))
        elif mode == "scale":
            pred = r[key] * float(np.dot(x, y) / np.dot(x, x))
        elif mode == "affine":
            A = np.column_stack([x, np.ones(len(x), float)])
            a, b = np.linalg.lstsq(A, y, rcond=None)[0]
            pred = float(a * r[key] + b)
        else:
            raise ValueError(mode)
        preds.append(pred)
        errs.append(abs(pred - r["jg"]))
    arr = np.asarray(errs, float)
    return {
        "n": int(len(arr)),
        "mean_abs_judge_in": float(arr.mean()),
        "median_abs_judge_in": float(np.median(arr)),
        "le_3": int((arr <= 3.0).sum()),
        "le_6": int((arr <= 6.0).sum()),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    ctl_csv = {
        (r["clip"], r["n_points"]): r
        for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))
    }
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    pose_orig = {cam: make_pose(planes[cam]) for cam in ("camera0", "camera1")}
    pose_x1 = {cam: make_pose(planes[cam], F_OPT[cam]) for cam in ("camera0", "camera1")}

    # 1. Verify exact control reproduction on last_n across all 498 cells
    max_diff_res, max_diff_csv, status_mismatch = 0.0, 0.0, 0
    clip_data: dict[str, dict] = {}
    jump_clips: dict[str, dict[str, str]] = {}
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        jid, cam = jump_of(cid), cam_of(cid)
        jump_clips.setdefault(jid, {})[cam] = cid
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        gt = json.loads((cd / "ground_truth.json").read_text(encoding="utf-8"))
        pts = [
            {"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
             "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
            for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None
        ]
        wh = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        clip_data[cid] = {"pts": pts, "wh": wh, "gt": gt, "cam": cam}
        stored_by_w = {str(r["n_points"]): r["score"] for r in row["runs"]}
        for w in [4, 6, 8, 12, 20, "all"]:
            wk = str(w)
            out = registry.run("traj_1_2", pts, planes[cam], {"selection": "last_n", "n_points": w, "frame_size": wh})
            st = stored_by_w[wk]
            if out["status"] != st["status"] or out["status"] != ctl_csv[(cid, wk)]["status"]:
                status_mismatch += 1
            if out["status"] == "ok":
                max_diff_res = max(max_diff_res, abs(float(out["distance_in"]) - float(st["distance_in"])))
                max_diff_csv = max(max_diff_csv, abs(abs(float(out["distance_in"]) - float(gt["gt_in"])) - float(ctl_csv[(cid, wk)]["base_in"])))

    dc_jumps = sorted(j for j, v in jump_clips.items() if len(v) == 2)
    all_jumps = sorted(jump_clips)

    # 2. GT stereo validation across the 38 double-camera jumps
    gt_stereo_rows = []
    for j in dc_jumps:
        g0 = clip_data[jump_clips[j]["camera0"]]["gt"]
        g1 = clip_data[jump_clips[j]["camera1"]]["gt"]
        w0 = Hmod.apply_homography_inv(pose_orig["camera0"]["H"], [[g0["x_px"], g0["y_px"]]])[0]
        w1 = Hmod.apply_homography_inv(pose_orig["camera1"]["H"], [[g1["x_px"], g1["y_px"]]])[0]
        pt_o, gap_o = tri_midpoint(pose_orig["camera0"], pose_orig["camera1"], [g0["x_px"], g0["y_px"]], [g1["x_px"], g1["y_px"]])
        pt_x, gap_x = tri_midpoint(pose_x1["camera0"], pose_x1["camera1"], [g0["x_px"], g0["y_px"]], [g1["x_px"], g1["y_px"]])
        gt_stereo_rows.append({
            "jump_id": j, "fdiff": int(g0["frame"] - g1["frame"]),
            "gt0_in": float(g0["gt_in"]), "gt1_in": float(g1["gt_in"]), "judge_in": float(g0["judge_in"]),
            "y_gt0": float(w0[1]), "y_gt1": float(w1[1]),
            "orig_xyz": [float(v) for v in pt_o], "orig_gap_ft": float(gap_o),
            "x1_xyz": [float(v) for v in pt_x], "x1_gap_ft": float(gap_x),
        })

    gt_by_j = {r["jump_id"]: r for r in gt_stereo_rows}

    def eval_config(sel: str, npw: int | str) -> dict:
        dc_rows, full_rows = [], []
        root_counts: dict[int, int] = {}
        dis_105, dis_y3dx = [], []
        for j in all_jumps:
            jc = jump_clips[j]
            outs, spts = {}, {}
            for cam, cid in jc.items():
                cd = clip_data[cid]
                cfg = {"selection": sel, "n_points": npw, "frame_size": cd["wh"]}
                outs[cam] = registry.run("traj_1_2", cd["pts"], planes[cam], cfg)
                spts[cam] = _select(cd["pts"], sel, npw)
            ok0 = "camera0" in outs and outs["camera0"]["status"] == "ok"
            ok1 = "camera1" in outs and outs["camera1"]["status"] == "ok"
            d0 = float(outs["camera0"]["distance_in"]) if ok0 else None
            d1 = float(outs["camera1"]["distance_in"]) if ok1 else None
            c0_gt = float(clip_data[jc["camera0"]]["gt"]["gt_in"]) if "camera0" in jc else None
            c1_gt = float(clip_data[jc["camera1"]]["gt"]["gt_in"]) if "camera1" in jc else None
            jg = float(clip_data[jc.get("camera0") or jc["camera1"]]["gt"]["judge_in"])
            gt0_ref = c0_gt if c0_gt is not None else c1_gt
            pref_d = d0 if ok0 else (d1 if ok1 else None)
            pref_gt_own = c0_gt if ok0 else (c1_gt if ok1 else None)
            row = {
                "jump_id": j, "double": len(jc) == 2, "ok0": ok0, "ok1": ok1,
                "cam0_105": d0, "cam1_105": d1,
                "prefer_cam0": pref_d, "gt_own": pref_gt_own,
                "gt0": gt0_ref, "gt1": c1_gt, "jg": jg,
                "x_gt_x1": gt_by_j[j]["x1_xyz"][0] * 12.0 if j in gt_by_j else None,
                "y_gt_x1": gt_by_j[j]["x1_xyz"][1] if j in gt_by_j else None,
                "y_gt0": gt_by_j[j]["y_gt0"] if j in gt_by_j else None,
                "y_gt1": gt_by_j[j]["y_gt1"] if j in gt_by_j else None,
            }
            if len(jc) == 2 and ok0 and ok1:
                cf0, cf1 = outs["camera0"]["fit"]["coeffs"], outs["camera1"]["fit"]["coeffs"]
                dis_105.append(abs(d1 - d0))
                ys_o, ds_o, nr = solve_y_intersection(
                    lambda y: cross_at_y(pose_orig["camera0"]["H"], cf0, y),
                    lambda y: cross_at_y(pose_orig["camera1"]["H"], cf1, y),
                )
                root_counts[nr] = root_counts.get(nr, 0) + 1
                ys_x, ds_x, _ = solve_y_intersection(
                    lambda y: cross_at_y(pose_x1["camera0"]["H"], cf0, y),
                    lambda y: cross_at_y(pose_x1["camera1"]["H"], cf1, y),
                )
                row.update({
                    "parab_orig": ds_o, "y_parab_orig": ys_o,
                    "parab_x1": ds_x, "y_parab_x1": ys_x,
                    "cam0_y82": cross_at_y(pose_orig["camera0"]["H"], cf0, 8.2),
                    "cam1_y82": cross_at_y(pose_orig["camera1"]["H"], cf1, 8.2),
                    "cam0_ygtx1": cross_at_y(pose_orig["camera0"]["H"], cf0, row["y_gt_x1"]),
                    "cam1_ygtx1": cross_at_y(pose_orig["camera1"]["H"], cf1, row["y_gt_x1"]),
                })
                f0 = {p["frame"]: [p["x"], p["y"]] for p in spts["camera0"]}
                f1 = {p["frame"]: [p["x"], p["y"]] for p in spts["camera1"]}
                common = sorted(set(f0) & set(f1))
                p3_o, p3_x = [], []
                for f in common:
                    po, _ = tri_midpoint(pose_orig["camera0"], pose_orig["camera1"], f0[f], f1[f])
                    px, _ = tri_midpoint(pose_x1["camera0"], pose_x1["camera1"], f0[f], f1[f])
                    if po is not None:
                        p3_o.append((float(f), po))
                    if px is not None:
                        p3_x.append((float(f), px))
                if p3_o:
                    yo_m = float(np.median([p[1] for _, p in p3_o]))
                    row["y3d_orig"] = yo_m
                    row["cam0_y3d_orig"] = cross_at_y(pose_orig["camera0"]["H"], cf0, yo_m)
                if p3_x:
                    yx_m = float(np.median([p[1] for _, p in p3_x]))
                    row["y3d_x1"] = yx_m
                    c0_yx = cross_at_y(pose_orig["camera0"]["H"], cf0, yx_m)
                    c1_yx = cross_at_y(pose_orig["camera1"]["H"], cf1, yx_m)
                    row["cam0_y3d_x1"] = c0_yx
                    row["cam1_y3d_x1"] = c1_yx
                    if c0_yx is not None and c1_yx is not None:
                        dis_y3dx.append(abs(c1_yx - c0_yx))
                f3x = fit_3d_points(p3_x)
                if f3x is not None:
                    row["fit3_x1"], row["y_fit3_x1"] = f3x[0], f3x[1]
                bo = fit_3d_bundle(pose_orig["camera0"], pose_orig["camera1"], spts["camera0"], spts["camera1"], True)
                bx = fit_3d_bundle(pose_x1["camera0"], pose_x1["camera1"], spts["camera0"], spts["camera1"], True)
                blx = fit_3d_bundle(pose_x1["camera0"], pose_x1["camera1"], spts["camera0"], spts["camera1"], False)
                if bo is not None and -60.0 <= bo[0] <= 480.0:
                    row["bundle_cy_orig"], row["y_bundle_cy_orig"] = bo[0], bo[1]
                if bx is not None and -60.0 <= bx[0] <= 480.0:
                    row["bundle_cy_x1"], row["y_bundle_cy_x1"] = bx[0], bx[1]
                if blx is not None and -60.0 <= blx[0] <= 480.0:
                    row["bundle_ly_x1"], row["y_bundle_ly_x1"] = blx[0], blx[1]
                dc_rows.append(row)
            row["i1_prefer_cam0"] = row.get("parab_orig") if (len(jc) == 2 and ok0 and ok1 and row.get("parab_orig") is not None) else pref_d
            full_rows.append(row)
        return dc_rows, full_rows, root_counts, dis_105, dis_y3dx

    configs_out = {}
    for sel, npw in [("flight_run_drop", 20), ("last_n", 20), ("last_n", "all")]:
        ckey = f"{sel}_{npw}"
        dc_rows, full_rows, root_counts, dis_105, dis_y3dx = eval_config(sel, npw)
        methods = {
            "cam0_105": summarize_method(dc_rows, "cam0_105"),
            "cam1_105": summarize_method(dc_rows, "cam1_105"),
            "cam0_y82": summarize_method(dc_rows, "cam0_y82"),
            "cam1_y82": summarize_method(dc_rows, "cam1_y82"),
            "cam0_ygtx1": summarize_method(dc_rows, "cam0_ygtx1"),
            "cam1_ygtx1": summarize_method(dc_rows, "cam1_ygtx1"),
            "parab_orig": summarize_method(dc_rows, "parab_orig", "y_parab_orig"),
            "parab_x1": summarize_method(dc_rows, "parab_x1", "y_parab_x1"),
            "cam0_y3d_orig": summarize_method(dc_rows, "cam0_y3d_orig", "y3d_orig"),
            "cam0_y3d_x1": summarize_method(dc_rows, "cam0_y3d_x1", "y3d_x1"),
            "cam1_y3d_x1": summarize_method(dc_rows, "cam1_y3d_x1", "y3d_x1"),
            "fit3_x1": summarize_method(dc_rows, "fit3_x1", "y_fit3_x1"),
            "bundle_cy_orig": summarize_method(dc_rows, "bundle_cy_orig", "y_bundle_cy_orig"),
            "bundle_cy_x1": summarize_method(dc_rows, "bundle_cy_x1", "y_bundle_cy_x1"),
            "bundle_ly_x1": summarize_method(dc_rows, "bundle_ly_x1", "y_bundle_ly_x1"),
        }
        full_suite = {
            "prefer_cam0": summarize_method(full_rows, "prefer_cam0"),
            "i1_prefer_cam0": summarize_method(full_rows, "i1_prefer_cam0"),
            "delta_i1_vs_prefer_cam0_gt0": paired_delta_ci(full_rows, "i1_prefer_cam0", "prefer_cam0", "gt0"),
            "delta_i1_vs_prefer_cam0_jg": paired_delta_ci(full_rows, "i1_prefer_cam0", "prefer_cam0", "jg"),
            "delta_i1_vs_cam1_both_gt1": paired_delta_ci(dc_rows, "parab_orig", "cam1_105", "gt1"),
            "delta_i1_vs_cam1_both_gt0": paired_delta_ci(dc_rows, "parab_orig", "cam1_105", "gt0"),
            "delta_i1_vs_cam0_both_gt0": paired_delta_ci(dc_rows, "parab_orig", "cam0_105", "gt0"),
            "i10_loo_prefer_cam0": {m: loo_judge_trim(full_rows, "prefer_cam0", m) for m in ("offset", "scale", "affine")},
            "i10_loo_i1_prefer_cam0": {m: loo_judge_trim(full_rows, "i1_prefer_cam0", m) for m in ("offset", "scale", "affine")},
        }
        configs_out[ckey] = {
            "both_ok_n": len(dc_rows),
            "parab_root_counts": {str(k): v for k, v in root_counts.items()},
            "cross_view_disagreement_105_med_in": float(np.median(dis_105)),
            "cross_view_disagreement_y3dx_med_in": float(np.median(dis_y3dx)) if dis_y3dx else None,
            "double_cam_both_ok": methods,
            "full_45_jumps": full_suite,
            "per_jump_frd20": dc_rows if ckey == "flight_run_drop_20" else None,
        }

    # 3. traj_time_2d parabola intersection check on flight_run_drop, n=20
    t2d_rows = []
    for j in dc_jumps:
        jc = jump_clips[j]
        o0 = registry.run("traj_time_2d", clip_data[jc["camera0"]]["pts"], planes["camera0"],
                          {"selection": "flight_run_drop", "n_points": 20, "frame_size": clip_data[jc["camera0"]]["wh"]})
        o1 = registry.run("traj_time_2d", clip_data[jc["camera1"]]["pts"], planes["camera1"],
                          {"selection": "flight_run_drop", "n_points": 20, "frame_size": clip_data[jc["camera1"]]["wh"]})
        if o0["status"] == "ok" and o1["status"] == "ok":
            yt, dt, _ = solve_y_intersection(
                lambda y: cross_t2d_at_y(pose_orig["camera0"]["H"], o0["fit"], y),
                lambda y: cross_t2d_at_y(pose_orig["camera1"]["H"], o1["fit"], y),
            )
            t2d_rows.append({
                "jump_id": j, "parab_t2d": dt, "y_t2d": yt,
                "gt0": gt_by_j[j]["gt0_in"], "gt1": gt_by_j[j]["gt1_in"],
                "x_gt_x1": gt_by_j[j]["x1_xyz"][0] * 12.0, "y_gt_x1": gt_by_j[j]["x1_xyz"][1],
                "y_gt0": gt_by_j[j]["y_gt0"], "y_gt1": gt_by_j[j]["y_gt1"], "jg": gt_by_j[j]["judge_in"],
            })

    metrics = {
        "control": {"max_diff_results_in": max_diff_res, "max_diff_e5_ctl_in": max_diff_csv, "status_mismatches": status_mismatch},
        "plane_poses": {
            "orig_ortho": {c: pose_orig[c]["ortho"] for c in ("camera0", "camera1")},
            "x1_opt_f": F_OPT,
            "x1_ortho": {c: pose_x1[c]["ortho"] for c in ("camera0", "camera1")},
        },
        "gt_stereo_38_jumps": {
            "n_jumps": len(gt_stereo_rows),
            "orig_z_med_ft": float(np.median([r["orig_xyz"][2] for r in gt_stereo_rows])),
            "orig_z_mean_ft": float(np.mean([r["orig_xyz"][2] for r in gt_stereo_rows])),
            "orig_gap_med_ft": float(np.median([r["orig_gap_ft"] for r in gt_stereo_rows])),
            "x1_z_med_ft": float(np.median([r["x1_xyz"][2] for r in gt_stereo_rows])),
            "x1_z_mean_ft": float(np.mean([r["x1_xyz"][2] for r in gt_stereo_rows])),
            "x1_gap_med_ft": float(np.median([r["x1_gap_ft"] for r in gt_stereo_rows])),
            "y_gt_x1_med_ft": float(np.median([r["x1_xyz"][1] for r in gt_stereo_rows])),
            "y_gt_x1_mean_ft": float(np.mean([r["x1_xyz"][1] for r in gt_stereo_rows])),
            "y_gt0_med_ft": float(np.median([r["y_gt0"] for r in gt_stereo_rows])),
            "y_gt1_med_ft": float(np.median([r["y_gt1"] for r in gt_stereo_rows])),
            "x_gt_x1_minus_gt0_mean_in": float(np.mean([r["x1_xyz"][0] * 12.0 - r["gt0_in"] for r in gt_stereo_rows])),
            "x_gt_x1_minus_judge_mean_in": float(np.mean([r["x1_xyz"][0] * 12.0 - r["judge_in"] for r in gt_stereo_rows])),
            "gt0_minus_judge_mean_in": float(np.mean([r["gt0_in"] - r["judge_in"] for r in gt_stereo_rows])),
        },
        "configs": configs_out,
        "traj_time_2d_frd20": summarize_method(t2d_rows, "parab_t2d", "y_t2d"),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({
        "control": metrics["control"],
        "gt_stereo": metrics["gt_stereo_38_jumps"],
        "frd20_parab": configs_out["flight_run_drop_20"]["double_cam_both_ok"]["parab_orig"],
        "frd20_full": configs_out["flight_run_drop_20"]["full_45_jumps"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
