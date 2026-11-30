"""M7 — Apparent body-length perspective scale for lateral offset Y in cross_at_y."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m7"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from dog_diving.pool import calib as Cmod, homography as Hmod, intersection as Imod, lens as Lmod  # noqa: E402
from test_bench.scoring import two_view  # noqa: E402


def extract_l_features(r: dict, plane_doc: dict) -> dict:
    """Extract zero-leakage body-length and dX/dY geometry features."""
    dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
    recs = dets if isinstance(dets, list) else dets.get("records", [])
    by_f = {int(rec["frame"]): rec for rec in recs}
    ls = []
    for p in r["sel"]:
        rec = by_f.get(int(p["frame"]))
        if rec and rec.get("nose") and rec.get("tailset"):
            dx = float(rec["nose"][0]) - float(rec["tailset"][0])
            dy = float(rec["nose"][1]) - float(rec["tailset"][1])
            ls.append(math.hypot(dx, dy))
    l_med = float(np.median(ls)) if ls else None
    l_to = float(np.median(ls[:3])) if len(ls) >= 3 else (ls[0] if ls else None)
    l_ent = float(np.median(ls[-3:])) if len(ls) >= 3 else (ls[-1] if ls else None)
    l_rat = math.log(l_ent / l_to) if (l_ent and l_to and l_ent > 0 and l_to > 0) else 0.0
    d_xdy = None
    if r["base"]["status"] == "ok":
        c = r["base"]["fit"]["coeffs"]
        d125 = two_view.cross_at_y(plane_doc, c, 12.5)
        d85 = two_view.cross_at_y(plane_doc, c, 8.5)
        if d125 is not None and d85 is not None:
            d_xdy = (d125 - d85) / 4.0
    return {"l_med": l_med, "l_to": l_to, "l_ent": l_ent, "log_lrat": l_rat, "dXdY": d_xdy}


def rescore_at_y(r: dict, plane_doc: dict, y_ft: float) -> dict:
    """Re-evaluate an ok baseline ScoreResult at lateral offset Y = y_ft."""
    if r["base"]["status"] != "ok":
        return r["base"]
    c = r["base"]["fit"]["coeffs"]
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    lens = Cmod.lens_from_document(plane_doc)
    pose = Cmod.pose_from_document(plane_doc)
    water = Cmod.water_from_document(plane_doc)
    ext = plane_doc.get("extent") or {}
    x0 = float(ext.get("x_min", 0.0))
    x1 = float(ext.get("x_max") or (plane_doc.get("plane") or {}).get("length_ft") or 50.0)
    px_r = Lmod.distort_points(Hmod.apply_homography(H, np.array([[x0, y_ft], [x1, y_ft]])), lens)
    line = np.cross(np.array([px_r[0][0], px_r[0][1], 1.0]), np.array([px_r[1][0], px_r[1][1], 1.0]))
    roots = m1._real_roots(c["a"] * line[1], c["b"] * line[1] + line[0], c["c"] * line[1] + line[2])
    entry_px, best_x = None, float("-inf")
    for xr in roots:
        yr = c["a"] * xr * xr + c["b"] * xr + c["c"]
        pxu = Lmod.undistort_points(np.array([[xr, yr]]), lens)[0]
        Xw = float(Hmod.apply_homography_inv(H, np.array([[pxu[0], pxu[1]]]))[0, 0])
        if (x0 - m1.SPLASH_MARGIN_FT) <= Xw <= (x1 + m1.SPLASH_MARGIN_FT) and Xw > best_x:
            best_x, entry_px = Xw, (float(xr), float(yr))
    if entry_px is None:
        return r["base"]
    entry = Imod.entry_coordinate(pose, water, entry_px, homography=H, extent=ext, lens=lens)
    if entry.get("X_ft") is None:
        return r["base"]
    out = json.loads(json.dumps(r["base"]))
    out["distance_in"] = float(entry["distance_in"])
    out["distance_ft"] = float(entry["X_ft"])
    out["entry_px"] = [float(entry_px[0]), float(entry_px[1])]
    return out


def fit_ridge_y(xs: np.ndarray, ys: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Fit ridge regression y = w0 + w @ x with intercept unpenalized."""
    n, d = xs.shape
    X = np.column_stack([np.ones(n), xs])
    P = np.diag([0.0] + [lam] * d)
    return np.linalg.solve(X.T @ X + P, X.T @ ys)


def eval_cv_variant(
    rows: list[dict], planes: dict, fold_of: dict[str, int],
    mode: str, scope: str, shrink: float,
) -> dict:
    preds: dict[str, dict] = {}
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        # Unsupervised Y_star targets from I1 triangulation on training fold (ZERO gt_in!)
        by_j: dict[str, dict[str, dict]] = {}
        for r in tr:
            by_j.setdefault(r["jump"], {})[r["cam"]] = r
        y_stars_all, tr_feats = [], []
        for views in by_j.values():
            r0, r1 = views.get("camera0"), views.get("camera1")
            if r0 and r1 and r0["base"]["status"] == "ok" and r1["base"]["status"] == "ok":
                tri = two_view.triangulate_landing_y(r0["base"], planes["camera0"], r1["base"], planes["camera1"])
                if tri is not None and 2.0 <= tri["y_ft"] <= 19.0:
                    y_stars_all.append(float(tri["y_ft"]))
                    for rc in (r0, r1):
                        if rc["m7"]["l_med"]:
                            tr_feats.append((rc["cam"], float(tri["y_ft"]), rc["m7"]["log_lrat"], math.log(rc["m7"]["l_med"])))
        y_med = float(np.median(y_stars_all)) if y_stars_all else 10.5

        models: dict[str, tuple[str, np.ndarray | float]] = {}
        for cam in ("camera0", "camera1"):
            sub = [t for t in tr_feats if t[0] == cam]
            if mode == "const" or len(sub) < 6:
                models[cam] = ("const", y_med)
            elif mode == "lrat":
                X = np.array([[t[2]] for t in sub], float)
                Y = np.array([t[1] for t in sub], float)
                models[cam] = ("lin", fit_ridge_y(X, Y, lam=0.5))
            elif mode == "lmed":
                X = np.array([[t[3]] for t in sub], float)
                Y = np.array([t[1] for t in sub], float)
                models[cam] = ("lin", fit_ridge_y(X, Y, lam=0.5))
            else:
                X = np.array([[t[2], t[3]] for t in sub], float)
                Y = np.array([t[1] for t in sub], float)
                models[cam] = ("lin", fit_ridge_y(X, Y, lam=1.0))

        for r in te:
            if r["base"]["status"] != "ok":
                preds[r["clip"]] = r["base"]
                continue
            d_xdy = r["m7"]["dXdY"]
            if scope == "cam1" and r["cam"] != "camera1":
                preds[r["clip"]] = r["base"]
                continue
            if scope == "highsens" and (d_xdy is None or abs(d_xdy) < 3.0):
                preds[r["clip"]] = r["base"]
                continue
            kind, mdl = models[r["cam"]]
            if kind == "const" or not r["m7"]["l_med"]:
                y_hat = float(mdl) if kind == "const" else y_med
            elif mode == "lrat":
                y_hat = float(mdl[0] + mdl[1] * r["m7"]["log_lrat"])
            elif mode == "lmed":
                y_hat = float(mdl[0] + mdl[1] * math.log(r["m7"]["l_med"]))
            else:
                y_hat = float(mdl[0] + mdl[1] * r["m7"]["log_lrat"] + mdl[2] * math.log(r["m7"]["l_med"]))
            y_use = float(np.clip(10.5 + shrink * (y_hat - 10.5), 4.0, 17.0))
            preds[r["clip"]] = rescore_at_y(r, planes[r["cam"]], y_use)
    return m1.summarize_preds(rows, preds)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, _ = m1.load_dataset()
    for r in rows:
        r["m7"] = extract_l_features(r, planes[r["cam"]])
    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}

    variants = [
        ("const_all_s0.5", "const", "all", 0.5),
        ("const_all_s1.0", "const", "all", 1.0),
        ("const_cam1_s0.5", "const", "cam1", 0.5),
        ("const_cam1_s1.0", "const", "cam1", 1.0),
        ("const_hs_s1.0", "const", "highsens", 1.0),
        ("lrat_all_s0.5", "lrat", "all", 0.5),
        ("lrat_all_s1.0", "lrat", "all", 1.0),
        ("lrat_cam1_s0.5", "lrat", "cam1", 0.5),
        ("lrat_cam1_s1.0", "lrat", "cam1", 1.0),
        ("lrat_hs_s1.0", "lrat", "highsens", 1.0),
        ("lmed_cam1_s0.5", "lmed", "cam1", 0.5),
        ("lmed_cam1_s1.0", "lmed", "cam1", 1.0),
        ("both_cam1_s0.5", "both", "cam1", 0.5),
        ("both_cam1_s1.0", "both", "cam1", 1.0),
    ]
    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for name, mode, scope, shrink in variants:
        res = eval_cv_variant(rows, planes, fold_of, mode, scope, shrink)
        out["variants"][name] = res
        p = res["paired"]
        print(
            f"{name:18s} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:.4f} "
            f"med={res['median_abs_gt']:.4f} le5={res['le_5']:2d} le6={res['le_6']:2d} "
            f"lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} "
            f"d={p['delta']:+.4f} ci=[{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] p={p['p_lt0']:.3f} "
            f"tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})"
        )
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
