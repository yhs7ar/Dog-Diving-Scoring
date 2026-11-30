"""M5 — Shared-curvature (a) coupled (tailset, nose) parabola fit."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m5"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402


def fit_shared_curvature(
    sel: list[dict],
    by_f: dict[int, dict],
    w_nose: float,
    use_conf: bool = False,
) -> tuple[float, float, float, float] | None:
    """Fit y_t(x)=a(x-xt0)^2+bt(x-xt0)+ct and y_n(x)=a(x-xn0)^2+bn(x-xn0)+cn."""
    if len(sel) < 3:
        return None
    xt = np.asarray([float(p["x"]) for p in sel], dtype=float)
    yt = np.asarray([float(p["y"]) for p in sel], dtype=float)
    if float(np.max(xt) - np.min(xt)) < 40.0:
        return None
    xn_l, yn_l, cn_l = [], [], []
    for p in sel:
        rec = by_f.get(int(p["frame"]))
        if rec and rec.get("nose"):
            n = rec["nose"]
            xn_l.append(float(n[0]))
            yn_l.append(float(n[1]))
            cn_l.append(float(n[2]) if len(n) > 2 else 1.0)
    if len(xn_l) < 3 or w_nose <= 0.0:
        return None
    xn = np.asarray(xn_l, dtype=float)
    yn = np.asarray(yn_l, dtype=float)
    cn = np.asarray(cn_l, dtype=float)
    xt0 = float(np.mean(xt))
    xn0 = float(np.mean(xn))
    dxt = xt - xt0
    dxn = xn - xn0

    nt, nn = len(xt), len(xn)
    # Unknowns: [a, bt, ct, bn, cn]
    M = np.zeros((nt + nn, 5), dtype=float)
    rhs = np.zeros(nt + nn, dtype=float)
    M[:nt, 0] = dxt * dxt
    M[:nt, 1] = dxt
    M[:nt, 2] = 1.0
    rhs[:nt] = yt

    wn = np.sqrt(w_nose * (np.clip(cn, 0.05, 1.0) if use_conf else 1.0))
    M[nt:, 0] = wn * (dxn * dxn)
    M[nt:, 3] = wn * dxn
    M[nt:, 4] = wn
    rhs[nt:] = wn * yn

    try:
        a, bt, ct, _bn, _cn = np.linalg.lstsq(M, rhs, rcond=None)[0]
    except Exception:
        return None
    pred_t = a * dxt * dxt + bt * dxt + ct
    rmse_t = float(np.sqrt(np.mean((yt - pred_t) ** 2)))
    a_f = float(a)
    b_f = float(bt - 2.0 * a * xt0)
    c_f = float(a * xt0 * xt0 - bt * xt0 + ct)
    return a_f, b_f, c_f, rmse_t


def apply_variant(
    rows: list[dict],
    planes: dict,
    scope: str,
    w_nose: float,
    use_conf: bool = False,
) -> tuple[dict[str, dict], int, float | None]:
    preds: dict[str, dict] = {}
    n_changed = 0
    rmses = []
    for r in rows:
        sel = r["sel"]
        is_sparse = (len(sel) <= 10) or (r["x_span"] < 180.0) or (r["base"]["status"] != "ok")
        is_failed = (r["base"]["status"] != "ok")
        if (scope == "sparse" and not is_sparse) or (scope == "failed" and not is_failed):
            preds[r["clip"]] = r["base"]
            continue
        fit = fit_shared_curvature(sel, r["by_f"], w_nose=w_nose, use_conf=use_conf)
        if fit is None:
            preds[r["clip"]] = r["base"]
            continue
        a, b, c, rmse_t = fit
        rmses.append(rmse_t)
        n_changed += 1
        preds[r["clip"]] = m1.score_with_coeffs(sel, a, b, c, planes[r["cam"]], r["fsize"])
    return preds, n_changed, (round(float(np.mean(rmses)), 4) if rmses else None)


def eval_cv_unsup(rows: list[dict], planes: dict, fold_of: dict[str, int], grid: list[tuple[str, float, bool]]) -> dict:
    preds: dict[str, dict] = {}
    chosen = []
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        best_cfg, best_key = grid[0], (-1, -float("inf"))
        for sc, wn, uc in grid:
            tr_preds, _, tr_rmse = apply_variant(tr, planes, sc, wn, uc)
            n_ok = sum(1 for r in tr if tr_preds[r["clip"]]["status"] == "ok")
            key = (n_ok, -(tr_rmse if tr_rmse is not None else 1e9))
            if key > best_key:
                best_key = key
                best_cfg = (sc, wn, uc)
        chosen.append({"scope": best_cfg[0], "w_nose": best_cfg[1], "use_conf": best_cfg[2]})
        te_preds, _, _ = apply_variant(te, planes, *best_cfg)
        preds.update(te_preds)
    res = m1.summarize_preds(rows, preds)
    res["fold_choices"] = chosen
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, _ = m1.load_dataset()
    for r in rows:
        dets = json.loads((m1.REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        r["by_f"] = {int(rec["frame"]): rec for rec in recs}

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}

    variants = []
    for wn in (0.1, 0.25, 0.5, 1.0, 2.0):
        variants.append((f"all_w{wn:g}", "all", wn, False))
    for wn in (0.25, 0.5, 1.0, 2.0):
        variants.append((f"sparse_w{wn:g}", "sparse", wn, False))
        variants.append((f"failed_w{wn:g}", "failed", wn, False))
    for wn in (0.5, 1.0):
        variants.append((f"conf_all_w{wn:g}", "all", wn, True))
        variants.append((f"conf_sparse_w{wn:g}", "sparse", wn, True))

    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for name, sc, wn, uc in variants:
        preds, n_chg, mean_rmse = apply_variant(rows, planes, sc, wn, uc)
        res = m1.summarize_preds(rows, preds)
        res["n_clips_changed"] = n_chg
        res["mean_tail_rmse_px"] = mean_rmse
        out["variants"][name] = res
        p = res["paired"]
        d_s = f"{p['delta']:+.4f}" if p["delta"] is not None else "None"
        p_s = f"{p['p_lt0']:.3f}" if p["p_lt0"] is not None else "None"
        print(f"{name:18s} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']:2d} le6={res['le_6']:2d} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} d={d_s} p={p_s} tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")

    cv_grid = [(sc, wn, uc) for _, sc, wn, uc in variants]
    cv_res = eval_cv_unsup(rows, planes, fold_of, cv_grid)
    out["variants"]["cv_unsup_ok_rmse"] = cv_res
    p = cv_res["paired"]
    print(f"{'cv_unsup_ok_rmse':18s} ok={cv_res['ok']:2d}/83 mean={cv_res['mean_abs_gt']:.4f} med={cv_res['median_abs_gt']:.4f} le5={cv_res['le_5']:2d} le6={cv_res['le_6']:2d} lost5={len(cv_res['lost_le5'])} dead={len(cv_res['new_dead'])} d={p['delta']:+.4f} p={p['p_lt0']:.3f} tv={cv_res['twoview_ok']}/45({cv_res['twoview_mean_abs_gt0']:.4f})")

    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
