"""P2: Compose KEEP methods (M1 both_spd_sp_l200_l1.0 + M5 failed_w0.5) under 5-fold CV."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
M5_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m5"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "p2"
sys.path.insert(0, str(M1_DIR))
sys.path.insert(0, str(M5_DIR))
import run_m1 as m1  # noqa: E402
import run_m5 as m5  # noqa: E402


def fit_coupled_prior(sel, by_f, w_nose, s0=None, lam_slope=0.0, a_prior=None, lam_a=0.0):
    if len(sel) < 3:
        return None
    xt = np.asarray([float(p["x"]) for p in sel], dtype=float)
    yt = np.asarray([float(p["y"]) for p in sel], dtype=float)
    if float(np.max(xt) - np.min(xt)) < 40.0:
        return None
    x0 = float(xt[0])
    dxt = xt - x0
    rows_A, rows_b = [], []
    for dx, y in zip(dxt, yt):
        rows_A.append([dx * dx, dx, 1.0, 0.0, 0.0])
        rows_b.append(y)
    xn_l, yn_l = [], []
    for p in sel:
        rec = by_f.get(int(p["frame"]))
        if rec and rec.get("nose"):
            xn_l.append(float(rec["nose"][0]))
            yn_l.append(float(rec["nose"][1]))
    if len(xn_l) >= 3 and w_nose > 0.0:
        wn = float(np.sqrt(w_nose))
        xn = np.asarray(xn_l, dtype=float)
        xn0 = float(np.mean(xn))
        for dx, y in zip(xn - xn0, yn_l):
            rows_A.append([wn * dx * dx, 0.0, 0.0, wn * dx, wn])
            rows_b.append(wn * y)
    if s0 is not None and lam_slope > 0.0:
        ws = float(np.sqrt(lam_slope))
        rows_A.append([0.0, ws, 0.0, 0.0, 0.0])
        rows_b.append(ws * float(s0))
    if a_prior is not None and lam_a > 0.0:
        wa = float(np.sqrt(lam_a)) * 1e4
        rows_A.append([wa, 0.0, 0.0, 0.0, 0.0])
        rows_b.append(wa * float(a_prior))
    try:
        a, b_p, c_p, _, _ = np.linalg.lstsq(np.asarray(rows_A), np.asarray(rows_b), rcond=None)[0]
    except Exception:
        return None
    return float(a), float(b_p - 2.0 * a * x0), float(a * x0 * x0 - b_p * x0 + c_p)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    for r in rows:
        if "by_f" not in r:
            det = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
            frames = det.get("frames", []) if isinstance(det, dict) else det
            r["by_f"] = {int(f["frame"]): f for f in frames}
    fold_of = {j: i % 5 for i, j in enumerate(sorted({r["jump"] for r in rows}))}

    # Fold priors for M1 and coupled variants
    fold_stats = {}
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        fold_stats[f] = {}
        for cam in ("camera0", "camera1"):
            u_pool, v_up = bases[cam]
            dt_l, g_l = [], []
            for r in tr:
                if r["base"]["status"] == "ok" and r["cam"] == cam and len(r["sel"]) >= 12:
                    c = r["base"]["fit"]["coeffs"]
                    if c["a"] > 0:
                        if r["v0_x"] and r["v0_x"] > 1.0:
                            g_l.append(float(c["a"]) * (r["v0_x"] ** 2))
                        if r["theta_body"] is not None:
                            x0 = float(r["sel"][0]["x"])
                            dydx = 2.0 * c["a"] * x0 + c["b"]
                            tv = np.array([1.0, dydx]) * (-1.0 if r["sel"][-1]["x"] < x0 else 1.0)
                            dt_l.append(float(np.arctan2(np.dot(tv, v_up), np.dot(tv, u_pool))) - r["theta_body"])
            fold_stats[f][cam] = (float(np.median(dt_l)) if dt_l else 0.0, float(np.median(g_l)) if g_l else 0.0)

    m1_preds, m5_preds = {}, {}
    for r in rows:
        is_sp = (len(r["sel"]) <= 10) or (r["x_span"] < 180.0) or (r["base"]["status"] != "ok")
        if not is_sp:
            m1_preds[r["clip"]] = r["base"]
        else:
            dt, ge = fold_stats[fold_of[r["jump"]]][r["cam"]]
            u_pool, v_up = bases[r["cam"]]
            s0 = m1.slope_from_theta(r["theta_body"] + dt, u_pool, v_up, -1.0) if r["theta_body"] is not None else None
            ap = (ge / (r["v0_x"] ** 2)) if (r["v0_x"] and r["v0_x"] > 1.0) else None
            abc = m1.fit_prior_parabola(r["sel"], s0=s0, lam_slope=200.0, a_prior=ap, lam_a=1.0)
            m1_preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(r["sel"], *abc, planes[r["cam"]], r["fsize"])
        if r["base"]["status"] == "ok":
            m5_preds[r["clip"]] = r["base"]
        else:
            fit5 = m5.fit_shared_curvature(r["sel"], r["by_f"], w_nose=0.5, use_conf=False)
            m5_preds[r["clip"]] = r["base"] if fit5 is None else m1.score_with_coeffs(r["sel"], fit5[0], fit5[1], fit5[2], planes[r["cam"]], r["fsize"])

    variants = {
        "baseline": {r["clip"]: r["base"] for r in rows},
        "m1_only": m1_preds,
        "m5_only": m5_preds,
        "m1_then_m5_fallback": {r["clip"]: (m1_preds[r["clip"]] if m1_preds[r["clip"]]["status"] == "ok" else m5_preds[r["clip"]]) for r in rows},
        "m5_then_m1_fallback": {r["clip"]: (m5_preds[r["clip"]] if (r["base"]["status"] != "ok" and m5_preds[r["clip"]]["status"] == "ok") else m1_preds[r["clip"]]) for r in rows},
    }
    for vname, wn, only_failed in [("coupled_sp_w0.25", 0.25, False), ("coupled_sp_w0.5", 0.5, False), ("coupled_failed_w0.5", 0.5, True)]:
        vp = {}
        for r in rows:
            is_sp = (len(r["sel"]) <= 10) or (r["x_span"] < 180.0) or (r["base"]["status"] != "ok")
            if not is_sp:
                vp[r["clip"]] = r["base"]
            elif only_failed and r["base"]["status"] == "ok":
                vp[r["clip"]] = m1_preds[r["clip"]]
            else:
                dt, ge = fold_stats[fold_of[r["jump"]]][r["cam"]]
                u_pool, v_up = bases[r["cam"]]
                s0 = m1.slope_from_theta(r["theta_body"] + dt, u_pool, v_up, -1.0) if r["theta_body"] is not None else None
                ap = (ge / (r["v0_x"] ** 2)) if (r["v0_x"] and r["v0_x"] > 1.0) else None
                abc = fit_coupled_prior(r["sel"], r["by_f"], wn, s0=s0, lam_slope=200.0, a_prior=ap, lam_a=1.0)
                vp[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(r["sel"], *abc, planes[r["cam"]], r["fsize"])
        variants[vname] = vp

    out = {}
    for k, preds in variants.items():
        s = m1.summarize_preds(rows, preds)
        s.pop("preds", None)
        out[k] = s
        print(f"{k:22s} ok={s['ok']}/83 mean={s['mean_abs_gt']:.4f} med={s['median_abs_gt']:.4f} le5={s['le_5']} le6={s['le_6']} lost5={s['lost_le5']} dead={s['new_dead']} d={s.get('paired_delta', 0.0):.4f} tv={s['twoview_ok']}/45({s.get('twoview_mean_abs_gt0', 0.0):.4f})")
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
