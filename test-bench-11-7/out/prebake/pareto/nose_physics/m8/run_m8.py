"""M8 — Physics-consistency weighted quadratic fit (_fit_weights)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m8"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from test_bench.scoring import registry  # noqa: E402

FIT_WEIGHT_EPS = 1e-9


def extract_physics_features(
    sel: list[dict], by_f: dict[int, dict], u_pool: np.ndarray, v_up: np.ndarray
) -> list[dict]:
    """Compute tailset_conf, nose_conf, dtheta_dt, rev_heading, and L env_rel per point."""
    feats = []
    thetas, Ls, fs = [], [], []
    for i, p in enumerate(sel):
        f = int(p["frame"])
        rec = by_f.get(f, {})
        tc = float(p.get("kp_conf") or (rec["tailset"][2] if rec.get("tailset") else 1.0))
        nc = 1.0
        th, L, rev = None, None, False
        if rec.get("nose") and rec.get("tailset"):
            nc = float(rec["nose"][2]) if len(rec["nose"]) > 2 else 1.0
            bx = float(rec["nose"][0]) - float(rec["tailset"][0])
            by = float(rec["nose"][1]) - float(rec["tailset"][1])
            b = np.array([bx, by], dtype=float)
            rev = float(np.dot(b, u_pool)) < 0.0
            th = math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool))))
            L = math.hypot(bx, by)
        thetas.append(th)
        Ls.append(L)
        fs.append(float(f))
        feats.append({"tc": tc, "nc": nc, "th": th, "L": L, "rev": rev, "rank": i, "n": len(sel)})

    # Angular continuity: max |dtheta/dt| to adjacent valid neighbors
    for i, q in enumerate(feats):
        if q["th"] is None:
            q["dth"] = 0.0
            continue
        diffs = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(feats) and feats[j]["th"] is not None:
                df = max(1.0, abs(fs[i] - fs[j]))
                d = abs((q["th"] - feats[j]["th"] + 180.0) % 360.0 - 180.0) / df
                diffs.append(d)
        q["dth"] = max(diffs) if diffs else 0.0

    # Length continuity: Huber IRLS linear envelope on L(f)
    valid_idx = [i for i, v in enumerate(Ls) if v is not None]
    env = [None] * len(feats)
    if len(valid_idx) >= 4:
        fv = np.array([fs[i] for i in valid_idx], dtype=float)
        Lv = np.array([Ls[i] for i in valid_idx], dtype=float)
        f0 = fv[0]
        df = fv - f0
        w = np.ones_like(Lv)
        b1, b0 = 0.0, float(np.median(Lv))
        for _ in range(5):
            A = np.column_stack([df, np.ones_like(df)]) * np.sqrt(w)[:, None]
            b1, b0 = np.linalg.lstsq(A, Lv * np.sqrt(w), rcond=None)[0]
            res = np.abs(Lv - (b1 * df + b0))
            mad = max(float(np.median(res)) * 1.4826, 5.0)
            w = np.where(res <= 1.5 * mad, 1.0, (1.5 * mad) / np.maximum(res, 1e-6))
        for i in range(len(feats)):
            env[i] = float(b1 * (fs[i] - f0) + b0)

    for i, q in enumerate(feats):
        if q["L"] is None or env[i] is None or env[i] <= 1.0:
            q["env_rel"] = 0.0
        else:
            q["env_rel"] = abs(q["L"] - env[i]) / env[i]
    return feats


def compute_weights(feats: list[dict], scheme: str) -> list[float]:
    ws = []
    for q in feats:
        tc = max(q["tc"], 0.05)
        nc = max(q["nc"], 0.05)
        n = max(1, q["n"])
        rec_lin = float(q["rank"] + 1)
        rec_mild = 0.5 + 0.5 * (q["rank"] / max(1, n - 1))
        w_rev = 0.1 if q["rev"] else 1.0
        if scheme == "conf":
            w = tc
        elif scheme == "recency_linear":
            w = rec_lin
        elif scheme == "conf_recency":
            w = tc * rec_lin
        elif scheme == "tc_p4":
            w = tc ** 4
        elif scheme == "tc_p8":
            w = tc ** 8
        elif scheme == "nc_p4":
            w = nc ** 4
        elif scheme == "tnc_p2":
            w = (tc * nc) ** 2
        elif scheme == "tnc_p4":
            w = (tc * nc) ** 4
        elif scheme == "min_conf_p4":
            w = min(tc, nc) ** 4
        elif scheme == "theta_10":
            w = math.exp(-0.5 * (q["dth"] / 10.0) ** 2) * w_rev
        elif scheme == "theta_15":
            w = math.exp(-0.5 * (q["dth"] / 15.0) ** 2) * w_rev
        elif scheme == "theta_20":
            w = math.exp(-0.5 * (q["dth"] / 20.0) ** 2) * w_rev
        elif scheme == "L_env_0.15":
            w = math.exp(-0.5 * (q["env_rel"] / 0.15) ** 2)
        elif scheme == "L_env_0.25":
            w = math.exp(-0.5 * (q["env_rel"] / 0.25) ** 2)
        elif scheme == "smooth_15_0.20":
            w = math.exp(-0.5 * (q["dth"] / 15.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.20) ** 2) * w_rev
        elif scheme == "phys_15_0.20_p2":
            w = ((tc * nc) ** 2) * math.exp(-0.5 * (q["dth"] / 15.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.20) ** 2) * w_rev
        elif scheme == "phys_15_0.20_p4":
            w = ((tc * nc) ** 4) * math.exp(-0.5 * (q["dth"] / 15.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.20) ** 2) * w_rev
        elif scheme == "phys_10_0.15_p4":
            w = ((tc * nc) ** 4) * math.exp(-0.5 * (q["dth"] / 10.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.15) ** 2) * w_rev
        elif scheme == "phys_20_0.25_p4":
            w = ((tc * nc) ** 4) * math.exp(-0.5 * (q["dth"] / 20.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.25) ** 2) * w_rev
        elif scheme == "phys_rec_15_0.20_p4":
            w = ((tc * nc) ** 4) * math.exp(-0.5 * (q["dth"] / 15.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.20) ** 2) * w_rev * rec_lin
        elif scheme == "phys_recm_15_0.20_p4":
            w = ((tc * nc) ** 4) * math.exp(-0.5 * (q["dth"] / 15.0) ** 2) * math.exp(-0.5 * (q["env_rel"] / 0.20) ** 2) * w_rev * rec_mild
        else:
            raise ValueError(scheme)
        ws.append(max(float(w), FIT_WEIGHT_EPS))
    return ws


def eval_scheme(rows: list[dict], planes: dict, scheme: str) -> tuple[dict[str, dict], float]:
    from dog_diving import traj_centerline_1_1 as v11
    preds: dict[str, dict] = {}
    rmses = []
    for r in rows:
        sel = r["sel"]
        if len(sel) < 6:
            preds[r["clip"]] = r["base"]
            continue
        ws = compute_weights(r["feats"], scheme)
        w, h = int(r["fsize"][0]), int(r["fsize"][1])
        fit = v11.fit_centerline(
            sel, w, h, version="traj_centerline_1.0", min_points=6,
            x_end=float(sel[-1]["x"]), weights=ws,
        )
        rc = fit.get("raw_coeffs")
        if rc is None:
            preds[r["clip"]] = r["base"]
            continue
        a, b, c = float(rc["a"]), float(rc["b"]), float(rc["c"])
        xs = np.asarray([float(p["x"]) for p in sel])
        ys = np.asarray([float(p["y"]) for p in sel])
        rmses.append(float(np.sqrt(np.mean((a * xs * xs + b * xs + c - ys) ** 2))))
        preds[r["clip"]] = m1.score_with_coeffs(sel, a, b, c, planes[r["cam"]], r["fsize"])
    return preds, (float(np.mean(rmses)) if rmses else 1e9)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    for r in rows:
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        r["feats"] = extract_physics_features(r["sel"], by_f, u_pool, v_up)

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    schemes = [
        "conf", "recency_linear", "conf_recency",
        "tc_p4", "tc_p8", "nc_p4", "tnc_p2", "tnc_p4", "min_conf_p4",
        "theta_10", "theta_15", "theta_20", "L_env_0.15", "L_env_0.25", "smooth_15_0.20",
        "phys_15_0.20_p2", "phys_15_0.20_p4", "phys_10_0.15_p4", "phys_20_0.25_p4",
        "phys_rec_15_0.20_p4", "phys_recm_15_0.20_p4",
    ]
    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for sc in schemes:
        preds, m_rmse = eval_scheme(rows, planes, sc)
        res = m1.summarize_preds(rows, preds)
        res["mean_tail_rmse_px"] = round(m_rmse, 4)
        out["variants"][sc] = res
        p = res["paired"]
        d_s = f"{p['delta']:+.4f}" if p["delta"] is not None else "None"
        p_s = f"{p['p_lt0']:.3f}" if p["p_lt0"] is not None else "None"
        print(f"{sc:22s} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']:2d} le6={res['le_6']:2d} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} d={d_s} p={p_s} tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")

    # Jump-grouped 5-fold unsupervised CV over physics schemes (excluding recency_linear/conf_recency)
    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}
    phys_grid = [s for s in schemes if s not in ("recency_linear", "conf_recency")]
    cv_preds, fold_choices = {}, []
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        best_sc, best_key = phys_grid[0], (-1, -1e9)
        for sc in phys_grid:
            tr_p, tr_rmse = eval_scheme(tr, planes, sc)
            n_ok = sum(1 for r in tr if tr_p[r["clip"]]["status"] == "ok")
            key = (n_ok, -tr_rmse)
            if key > best_key:
                best_key, best_sc = key, sc
        fold_choices.append(best_sc)
        te_p, _ = eval_scheme(te, planes, best_sc)
        cv_preds.update(te_p)
    cv_res = m1.summarize_preds(rows, cv_preds)
    cv_res["fold_choices"] = fold_choices
    out["variants"]["cv_unsup_ok_rmse"] = cv_res
    p = cv_res["paired"]
    print(f"{'cv_unsup_ok_rmse':22s} ok={cv_res['ok']:2d}/83 mean={cv_res['mean_abs_gt']:.4f} med={cv_res['median_abs_gt']:.4f} le5={cv_res['le_5']:2d} le6={cv_res['le_6']:2d} lost5={len(cv_res['lost_le5'])} dead={len(cv_res['new_dead'])} d={p['delta']:+.4f} p={p['p_lt0']:.3f} tv={cv_res['twoview_ok']}/45({cv_res['twoview_mean_abs_gt0']:.4f})")
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
