"""M1 — Pool-parallel takeoff angle + launch speed ballistic prior under 5-fold CV."""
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

from dog_diving import traj_centerline_1_1 as V11, trajectory as Tmod  # noqa: E402
from dog_diving.pool import calib as Cmod, homography as Hmod, intersection as Imod, lens as Lmod  # noqa: E402
from test_bench import manifest as Mmod  # noqa: E402
from test_bench.scoring import contract, registry, two_view  # noqa: E402
from test_bench.scoring.arc_2d import _select as select_points  # noqa: E402
from test_bench.scoring.arc_2d_centerline import SPLASH_MARGIN_FT, _centerline_ft, _real_roots  # noqa: E402
from test_bench.scoring.traj_1_2 import classify_postfit_failure  # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"


def cam_of(cid: str) -> str:
    return "camera0" if cid.endswith("_camera0") else "camera1"


def jump_of(cid: str) -> str:
    return cid.rsplit("_", 1)[0]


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


def boot_delta_ci(pairs: list[tuple[str, float, float]], seed: int = 20261126) -> dict:
    by_j: dict[str, list[float]] = {}
    for jid, raw_e, new_e in pairs:
        by_j.setdefault(jid, []).append(new_e - raw_e)
    jids = sorted(by_j)
    if not jids:
        return {"n_clips": 0, "n_jumps": 0, "delta": None, "ci95": None, "p_lt0": None}
    all_diffs = [d for ds in by_j.values() for d in ds]
    mean_d = sum(all_diffs) / len(pairs)
    rng = random.Random(seed)
    draws = []
    for _ in range(4000):
        tot, cnt = 0.0, 0
        for _ in range(len(jids)):
            ds = by_j[rng.choice(jids)]
            tot += sum(ds)
            cnt += len(ds)
        draws.append(tot / cnt)
    draws.sort()
    return {
        "n_clips": len(pairs), "n_jumps": len(jids), "delta": float(mean_d),
        "ci95": [float(draws[int(0.025 * len(draws))]), float(draws[int(0.975 * len(draws)) - 1])],
        "p_lt0": float(sum(1 for x in draws if x < 0.0) / len(draws)),
    }


def score_with_coeffs(sel: list[dict], a: float, b: float, c: float, plane_doc: dict, fsize: list[int]) -> dict:
    w, h = int(fsize[0]), int(fsize[1])
    res = contract.new_result("traj_1_2", {"selection": "flight_run_drop", "n_points": 20, "frame_size": fsize})
    res["fit"]["n_selected"] = len(sel)
    res["fit"]["selected_frames"] = [int(p["frame"]) for p in sel]
    res["fit"]["coeffs"] = {"a": a, "b": b, "c": c}
    if a < 0.0:
        res["status"] = "no_crossing"
        st, fail = classify_postfit_failure(res, sel, {"selection": "flight_run_drop", "n_points": 20})
        res["status"], res["failure"] = st, fail
        return res
    lens = Cmod.lens_from_document(plane_doc)
    pose = Cmod.pose_from_document(plane_doc)
    water = Cmod.water_from_document(plane_doc)
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    _, _, yc = _centerline_ft(plane_doc)
    ext = plane_doc.get("extent") or {}
    x0 = float(ext.get("x_min", 0.0))
    x1 = float(ext.get("x_max") or (plane_doc.get("plane") or {}).get("length_ft") or 50.0)
    px_r = Lmod.distort_points(Hmod.apply_homography(H, np.array([[x0, yc], [x1, yc]])), lens)
    line = np.cross(np.array([px_r[0][0], px_r[0][1], 1.0]), np.array([px_r[1][0], px_r[1][1], 1.0]))
    roots = _real_roots(a * line[1], b * line[1] + line[0], c * line[1] + line[2])
    entry_px, best_x = None, float("-inf")
    for xr in roots:
        yr = a * xr * xr + b * xr + c
        pxu = Lmod.undistort_points(np.array([[xr, yr]]), lens)[0]
        Xw = float(Hmod.apply_homography_inv(H, np.array([[pxu[0], pxu[1]]]))[0, 0])
        if (x0 - SPLASH_MARGIN_FT) <= Xw <= (x1 + SPLASH_MARGIN_FT) and Xw > best_x:
            best_x, entry_px = Xw, (float(xr), float(yr))
    if entry_px is None:
        res["status"] = "no_crossing"
        st, fail = classify_postfit_failure(res, sel, {"selection": "flight_run_drop", "n_points": 20})
        res["status"], res["failure"] = st, fail
        return res
    entry = Imod.entry_coordinate(pose, water, entry_px, homography=H, extent=ext, lens=lens)
    if entry.get("X_ft") is None:
        res["status"] = "no_crossing"
        st, fail = classify_postfit_failure(res, sel, {"selection": "flight_run_drop", "n_points": 20})
        res["status"], res["failure"] = st, fail
        return res
    res["distance_in"] = float(entry["distance_in"])
    res["distance_ft"] = float(entry["X_ft"])
    res["entry_px"] = [float(entry_px[0]), float(entry_px[1])]
    return res


def fit_prior_parabola(
    sel: list[dict],
    s0: float | None = None,
    lam_slope: float = 0.0,
    a_prior: float | None = None,
    lam_a: float = 0.0,
) -> tuple[float, float, float] | None:
    if len(sel) < 3:
        return None
    x = np.asarray([float(p["x"]) for p in sel], dtype=float)
    y = np.asarray([float(p["y"]) for p in sel], dtype=float)
    if float(np.max(x) - np.min(x)) < 40.0:
        return None
    x0 = float(x[0])
    dx = x - x0
    A = np.column_stack([dx * dx, dx, np.ones_like(dx)])
    rows = [A]
    rhs = [y]
    if s0 is not None and lam_slope > 0.0:
        w = math.sqrt(lam_slope)
        rows.append(np.array([[0.0, w, 0.0]]))
        rhs.append(np.array([w * s0]))
    if a_prior is not None and lam_a > 0.0:
        # Scale dx^2 residual to pixel-comparable units using (100 px)^2
        w_a = math.sqrt(lam_a) * 1e4
        rows.append(np.array([[w_a, 0.0, 0.0]]))
        rhs.append(np.array([w_a * a_prior]))
    M = np.vstack(rows)
    b_vec = np.concatenate(rhs)
    try:
        ap, bp, cp = np.linalg.lstsq(M, b_vec, rcond=None)[0]
    except Exception:
        return None
    a = float(ap)
    b = float(bp - 2.0 * ap * x0)
    c = float(ap * x0 * x0 - bp * x0 + cp)
    return a, b, c


def slope_from_theta(theta_rad: float, u_pool: np.ndarray, v_up: np.ndarray, dx_sign: float) -> float | None:
    d = math.cos(theta_rad) * u_pool + math.sin(theta_rad) * v_up
    if abs(float(d[0])) < 1e-6:
        return None
    return float(d[1] / d[0])


def load_dataset() -> tuple[list[dict], dict[str, dict], dict[str, tuple[np.ndarray, np.ndarray]]]:
    cids = sorted({r["clip"] for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))})
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    bases = {cam: pool_basis(doc) for cam, doc in planes.items()}
    rows = []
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
        sel = select_points(pts, "flight_run_drop", 20)
        base = registry.run("traj_1_2", pts, planes[cam], {"selection": "flight_run_drop", "n_points": 20, "frame_size": fsize})
        by_f = {int(r["frame"]): r for r in recs}
        thetas = []
        for p in sel[:3]:
            r = by_f.get(int(p["frame"]))
            if r and r.get("nose") and r.get("tailset"):
                b = np.array([float(r["nose"][0]) - float(r["tailset"][0]), float(r["nose"][1]) - float(r["tailset"][1])])
                thetas.append(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool))))
        theta_body = float(np.median(thetas)) if thetas else None
        v0_x = None
        if len(sel) >= 3:
            dt = max(1, int(sel[min(3, len(sel) - 1)]["frame"]) - int(sel[0]["frame"]))
            v0_x = abs(float(sel[min(3, len(sel) - 1)]["x"]) - float(sel[0]["x"])) / dt
        x_span = float(max(p["x"] for p in sel) - min(p["x"] for p in sel)) if sel else 0.0
        rows.append({
            "clip": cid, "jump": jump_of(cid), "cam": cam, "pts": pts, "sel": sel,
            "fsize": fsize, "gt_in": float(gt["gt_in"]), "judge_in": float(gt["judge_in"]),
            "base": base, "theta_body": theta_body, "v0_x": v0_x, "x_span": x_span,
        })
    return rows, planes, bases


def eval_variant(
    rows: list[dict], planes: dict, bases: dict, fold_of: dict[str, int],
    lam_slope: float, lam_a: float, sparse_only: bool, use_offset: bool, curv_mode: str,
) -> dict:
    preds: dict[str, dict] = {}
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        # Fit unsupervised priors on training fold (no gt_in!)
        dtheta_by_cam: dict[str, float] = {}
        amed_by_cam: dict[str, float] = {}
        geff_by_cam: dict[str, float] = {}
        for cam in ("camera0", "camera1"):
            u_pool, v_up = bases[cam]
            dthetas, a_vals, g_vals = [], [], []
            for r in tr:
                if r["base"]["status"] == "ok" and r["cam"] == cam and len(r["sel"]) >= 12:
                    c = r["base"]["fit"]["coeffs"]
                    if c["a"] > 0:
                        a_vals.append(float(c["a"]))
                        if r["v0_x"] and r["v0_x"] > 1.0:
                            g_vals.append(float(c["a"]) * (r["v0_x"] ** 2))
                        if r["theta_body"] is not None:
                            x0 = float(r["sel"][0]["x"])
                            dydx = 2.0 * c["a"] * x0 + c["b"]
                            tv = np.array([1.0, dydx]) * (-1.0 if r["sel"][-1]["x"] < x0 else 1.0)
                            tf = math.atan2(float(np.dot(tv, v_up)), float(np.dot(tv, u_pool)))
                            dthetas.append(tf - r["theta_body"])
            dtheta_by_cam[cam] = float(np.median(dthetas)) if dthetas else 0.0
            amed_by_cam[cam] = float(np.median(a_vals)) if a_vals else 0.0
            geff_by_cam[cam] = float(np.median(g_vals)) if g_vals else 0.0

        for r in te:
            is_sparse = (len(r["sel"]) <= 10) or (r["x_span"] < 180.0) or (r["base"]["status"] != "ok")
            if sparse_only and not is_sparse:
                preds[r["clip"]] = r["base"]
                continue
            u_pool, v_up = bases[r["cam"]]
            s0 = None
            if r["theta_body"] is not None and lam_slope > 0.0:
                th = r["theta_body"] + (dtheta_by_cam[r["cam"]] if use_offset else 0.0)
                s0 = slope_from_theta(th, u_pool, v_up, -1.0)
            ap = None
            if lam_a > 0.0:
                if curv_mode == "med":
                    ap = amed_by_cam[r["cam"]]
                elif curv_mode == "speed" and r["v0_x"] and r["v0_x"] > 1.0:
                    ap = geff_by_cam[r["cam"]] / (r["v0_x"] ** 2)
            fit_abc = fit_prior_parabola(r["sel"], s0=s0, lam_slope=lam_slope, a_prior=ap, lam_a=lam_a)
            if fit_abc is None:
                preds[r["clip"]] = r["base"]
            else:
                preds[r["clip"]] = score_with_coeffs(r["sel"], *fit_abc, planes[r["cam"]], r["fsize"])
    return summarize_preds(rows, preds)


def summarize_preds(rows: list[dict], preds: dict[str, dict]) -> dict:
    ok_errs, base_ok_errs, pairs, judge_errs = [], [], [], []
    lost_le5, gained_le5, new_dead, revived = [], [], [], []
    by_jump: dict[str, dict[str, tuple[dict, float]]] = {}
    for r in rows:
        cid, jid, cam = r["clip"], r["jump"], r["cam"]
        pr, br = preds[cid], r["base"]
        by_jump.setdefault(jid, {})[cam] = (pr, r["gt_in"])
        p_ok, b_ok = pr["status"] == "ok", br["status"] == "ok"
        if p_ok:
            e = abs(pr["distance_in"] - r["gt_in"])
            ok_errs.append(e)
            judge_errs.append(abs(pr["distance_in"] - r["judge_in"]))
        if b_ok:
            be = abs(br["distance_in"] - r["gt_in"])
            base_ok_errs.append(be)
        if p_ok and b_ok:
            pe, be = abs(pr["distance_in"] - r["gt_in"]), abs(br["distance_in"] - r["gt_in"])
            pairs.append((jid, be, pe))
            if be <= 5.0 and pe > 5.0:
                lost_le5.append(cid)
            if be > 5.0 and pe <= 5.0:
                gained_le5.append(cid)
        elif b_ok and not p_ok:
            new_dead.append(cid)
            if abs(br["distance_in"] - r["gt_in"]) <= 5.0:
                lost_le5.append(cid)
        elif p_ok and not b_ok:
            revived.append(cid)
    tv_errs = []
    for jid, cams in by_jump.items():
        c0 = cams.get("camera0", ({"status": "missing"}, 0.0))[0]
        c1 = cams.get("camera1", ({"status": "missing"}, 0.0))[0]
        gt0 = cams.get("camera0", (None, None))[1] or cams.get("camera1", (None, None))[1]
        if c0.get("status") == "ok":
            tv_errs.append(abs(c0["distance_in"] - gt0))
        elif c1.get("status") == "ok":
            tv_errs.append(abs(c1["distance_in"] - gt0))
    return {
        "ok": len(ok_errs), "total": len(rows),
        "mean_abs_gt": round(float(np.mean(ok_errs)), 4) if ok_errs else None,
        "median_abs_gt": round(float(np.median(ok_errs)), 4) if ok_errs else None,
        "le_5": int(sum(1 for e in ok_errs if e <= 5.0)),
        "le_6": int(sum(1 for e in ok_errs if e <= 6.0)),
        "mean_abs_judge": round(float(np.mean(judge_errs)), 4) if judge_errs else None,
        "paired": boot_delta_ci(pairs),
        "lost_le5": lost_le5, "gained_le5": gained_le5,
        "new_dead": new_dead, "revived": revived,
        "twoview_ok": len(tv_errs), "twoview_total": len(by_jump),
        "twoview_mean_abs_gt0": round(float(np.mean(tv_errs)), 4) if tv_errs else None,
    }


def check_legacy_last_n(rows: list[dict], planes: dict) -> float:
    ctl = {(r["clip"], r["n_points"]): r for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))}
    max_diff = 0.0
    for r in rows:
        for w in (4, 6, 8, 12, 20, "all"):
            res = registry.run("traj_1_2", r["pts"], planes[r["cam"]], {"selection": "last_n", "n_points": w, "frame_size": r["fsize"]})
            row = ctl[(r["clip"], str(w))]
            if res["status"] == "ok" and row["status"] == "ok":
                max_diff = max(max_diff, abs(abs(res["distance_in"] - r["gt_in"]) - float(row["base_in"])))
    return max_diff


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = load_dataset()
    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}
    base_preds = {r["clip"]: r["base"] for r in rows}
    base_sum = summarize_preds(rows, base_preds)
    legacy_diff = check_legacy_last_n(rows, planes)
    print(f"Baseline: {base_sum['ok']}/{base_sum['total']} ok, mean={base_sum['mean_abs_gt']}, le5={base_sum['le_5']}, tv={base_sum['twoview_ok']}/{base_sum['twoview_total']} ({base_sum['twoview_mean_abs_gt0']}), legacy_diff={legacy_diff:.6f}")

    configs = [
        ("slope_all_l1", 1.0, 0.0, False, True, "med"),
        ("slope_all_l10", 10.0, 0.0, False, True, "med"),
        ("slope_all_l100", 100.0, 0.0, False, True, "med"),
        ("slope_all_l1000", 1000.0, 0.0, False, True, "med"),
        ("slope_sparse_l10", 10.0, 0.0, True, True, "med"),
        ("slope_sparse_l100", 100.0, 0.0, True, True, "med"),
        ("slope_sparse_l1000", 1000.0, 0.0, True, True, "med"),
        ("slope_nooff_sparse_l100", 100.0, 0.0, True, False, "med"),
        ("curv_med_sparse_l1", 0.0, 1.0, True, True, "med"),
        ("curv_med_sparse_l10", 0.0, 10.0, True, True, "med"),
        ("curv_spd_sparse_l1", 0.0, 1.0, True, True, "speed"),
        ("curv_spd_sparse_l10", 0.0, 10.0, True, True, "speed"),
        ("both_med_sparse_l100_l1", 100.0, 1.0, True, True, "med"),
        ("both_med_all_l100_l1", 100.0, 1.0, False, True, "med"),
        ("both_spd_sparse_l100_l1", 100.0, 1.0, True, True, "speed"),
    ]
    results = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for name, ls, la, sp, uo, cm in configs:
        res = eval_variant(rows, planes, bases, fold_of, ls, la, sp, uo, cm)
        results["variants"][name] = res
        d = res["paired"]["delta"]
        ci = res["paired"]["ci95"]
        print(f"{name:26s} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:7.4f} le5={res['le_5']:2d} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} rev={len(res['revived'])} d={d:+.4f} ci=[{ci[0]:+.3f},{ci[1]:+.3f}] tv={res['twoview_ok']}/{res['twoview_total']}({res['twoview_mean_abs_gt0']})")

    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
