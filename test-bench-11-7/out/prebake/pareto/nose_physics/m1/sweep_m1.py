"""Focused M1 sweep + nested 5-fold CV on speed-scaled curvature & takeoff slope."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

M1_DIR = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7/out/prebake/pareto/nose_physics/m1")
sys.path.insert(0, str(M1_DIR))
import run_m1 as m1  # noqa: E402


def eval_nested_cv(rows, planes, bases, fold_of, grid):
    """Outer 5-fold CV: each fold picks best grid config on 4 training folds' |d - gt|."""
    # Precompute all grid predictions (each config itself only uses unsupervised fold stats)
    grid_preds = {}
    for name, ls, la, sp, uo, cm in grid:
        res = m1.eval_variant(rows, planes, bases, fold_of, ls, la, sp, uo, cm)
        grid_preds[name] = res
    # For true nested selection, run per-fold selection on training clips
    preds = {}
    chosen = []
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        best_score, best_cfg = float("inf"), grid[0]
        for cfg in grid:
            name, ls, la, sp, uo, cm = cfg
            # Evaluate cfg on tr using inner 4-fold unsupervised stats
            sub_res = m1.eval_variant(tr, planes, bases, fold_of, ls, la, sp, uo, cm)
            if sub_res["mean_abs_gt"] is not None and not sub_res["lost_le5"] and not sub_res["new_dead"]:
                if sub_res["mean_abs_gt"] < best_score:
                    best_score, best_cfg = sub_res["mean_abs_gt"], cfg
        chosen.append((f, best_cfg[0], best_score))
        # Score te using best_cfg fit on tr
        _, ls, la, sp, uo, cm = best_cfg
        te_res_all = m1.eval_variant(rows, planes, bases, fold_of, ls, la, sp, uo, cm)
        # Re-extract te predictions by running fold f directly
        dtheta, amed, geff = {}, {}, {}
        for cam in ("camera0", "camera1"):
            u_pool, v_up = bases[cam]
            dt_l, a_l, g_l = [], [], []
            for r in tr:
                if r["base"]["status"] == "ok" and r["cam"] == cam and len(r["sel"]) >= 12:
                    c = r["base"]["fit"]["coeffs"]
                    if c["a"] > 0:
                        a_l.append(float(c["a"]))
                        if r["v0_x"] and r["v0_x"] > 1.0:
                            g_l.append(float(c["a"]) * (r["v0_x"] ** 2))
                        if r["theta_body"] is not None:
                            x0 = float(r["sel"][0]["x"])
                            dydx = 2.0 * c["a"] * x0 + c["b"]
                            tv = np.array([1.0, dydx]) * (-1.0 if r["sel"][-1]["x"] < x0 else 1.0)
                            tf = float(np.arctan2(np.dot(tv, v_up), np.dot(tv, u_pool)))
                            dt_l.append(tf - r["theta_body"])
            dtheta[cam] = float(np.median(dt_l)) if dt_l else 0.0
            amed[cam] = float(np.median(a_l)) if a_l else 0.0
            geff[cam] = float(np.median(g_l)) if g_l else 0.0
        for r in te:
            is_sp = (len(r["sel"]) <= 10) or (r["x_span"] < 180.0) or (r["base"]["status"] != "ok")
            if sp and not is_sp:
                preds[r["clip"]] = r["base"]
                continue
            u_pool, v_up = bases[r["cam"]]
            s0 = m1.slope_from_theta(r["theta_body"] + (dtheta[r["cam"]] if uo else 0.0), u_pool, v_up, -1.0) if (r["theta_body"] is not None and ls > 0) else None
            ap = (geff[r["cam"]] / (r["v0_x"] ** 2)) if (la > 0 and cm == "speed" and r["v0_x"] and r["v0_x"] > 1.0) else None
            abc = m1.fit_prior_parabola(r["sel"], s0=s0, lam_slope=ls, a_prior=ap, lam_a=la)
            preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(r["sel"], *abc, planes[r["cam"]], r["fsize"])
    return m1.summarize_preds(rows, preds), chosen


def main():
    rows, planes, bases = m1.load_dataset()
    fold_of = {j: i % 5 for i, j in enumerate(sorted({r["jump"] for r in rows}))}
    grid = [
        ("curv_spd_sp_l0.25", 0.0, 0.25, True, True, "speed"),
        ("curv_spd_sp_l0.5", 0.0, 0.5, True, True, "speed"),
        ("curv_spd_sp_l1.0", 0.0, 1.0, True, True, "speed"),
        ("curv_spd_sp_l2.0", 0.0, 2.0, True, True, "speed"),
        ("both_spd_sp_l50_l0.5", 50.0, 0.5, True, True, "speed"),
        ("both_spd_sp_l100_l0.5", 100.0, 0.5, True, True, "speed"),
        ("both_spd_sp_l100_l1.0", 100.0, 1.0, True, True, "speed"),
        ("both_spd_sp_l200_l1.0", 200.0, 1.0, True, True, "speed"),
    ]
    out = {"grid": {}}
    for name, ls, la, sp, uo, cm in grid:
        res = m1.eval_variant(rows, planes, bases, fold_of, ls, la, sp, uo, cm)
        out["grid"][name] = res
        p = res["paired"]
        print(f"{name:24s} ok={res['ok']}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']} le6={res['le_6']} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} d={p['delta']:+.4f} p_lt0={p['p_lt0']:.3f} ci=[{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")
    nested_res, chosen = eval_nested_cv(rows, planes, bases, fold_of, grid)
    out["nested_cv"] = {"summary": nested_res, "chosen_per_fold": chosen}
    p = nested_res["paired"]
    print(f"NESTED_CV                ok={nested_res['ok']}/83 mean={nested_res['mean_abs_gt']:.4f} med={nested_res['median_abs_gt']:.4f} le5={nested_res['le_5']} le6={nested_res['le_6']} lost5={len(nested_res['lost_le5'])} dead={len(nested_res['new_dead'])} d={p['delta']:+.4f} p_lt0={p['p_lt0']:.3f} ci=[{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] tv={nested_res['twoview_ok']}/45({nested_res['twoview_mean_abs_gt0']:.4f})")
    print("Chosen per fold:", chosen)
    (M1_DIR / "sweep_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
