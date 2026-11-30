"""M3 — Deformation-aware nose-tailset length continuity envelope."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m3"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from test_bench.scoring import registry  # noqa: E402


def annotate_length(pts: list[dict], by_f: dict[int, dict]) -> list[dict]:
    out = []
    prev_L, prev_f = None, None
    for p in pts:
        f = int(p["frame"])
        rec = by_f.get(f)
        L, dL_rel = None, 0.0
        if rec and rec.get("nose") and rec.get("tailset"):
            dx = float(rec["nose"][0]) - float(rec["tailset"][0])
            dy = float(rec["nose"][1]) - float(rec["tailset"][1])
            L = math.hypot(dx, dy)
            if prev_L is not None and f > prev_f and prev_L > 1.0:
                dL_rel = abs(L - prev_L) / (float(f - prev_f) * prev_L)
            prev_L, prev_f = L, f
        out.append({**p, "L": L, "dL_rel": dL_rel})

    Ls = [q["L"] for q in out]
    fs = [float(q["frame"]) for q in out]
    valid_idx = [i for i, v in enumerate(Ls) if v is not None]
    # Smooth linear envelope on L(f) using robust IRLS (Huber) if >= 4 valid points
    env = [None] * len(out)
    if len(valid_idx) >= 4:
        fv = np.array([fs[i] for i in valid_idx], dtype=float)
        Lv = np.array([Ls[i] for i in valid_idx], dtype=float)
        f0 = fv[0]
        df = fv - f0
        w = np.ones_like(Lv)
        for _ in range(5):
            A = np.column_stack([df, np.ones_like(df)]) * np.sqrt(w)[:, None]
            b1, b0 = np.linalg.lstsq(A, Lv * np.sqrt(w), rcond=None)[0]
            res = np.abs(Lv - (b1 * df + b0))
            mad = max(float(np.median(res)) * 1.4826, 5.0)
            w = np.where(res <= 1.5 * mad, 1.0, (1.5 * mad) / np.maximum(res, 1e-6))
        for i in range(len(out)):
            env[i] = float(b1 * (fs[i] - f0) + b0)

    for i, q in enumerate(out):
        if q["L"] is None:
            q["med3_rel"] = 0.0
            q["med5_rel"] = 0.0
            q["env_rel"] = 0.0
            continue
        n3 = [Ls[j] for j in range(max(0, i - 1), min(len(Ls), i + 2)) if Ls[j] is not None]
        n5 = [Ls[j] for j in range(max(0, i - 2), min(len(Ls), i + 3)) if Ls[j] is not None]
        m3 = float(np.median(n3)) if n3 else q["L"]
        m5 = float(np.median(n5)) if n5 else q["L"]
        q["med3_rel"] = abs(q["L"] - m3) / max(m3, 1.0)
        q["med5_rel"] = abs(q["L"] - m5) / max(m5, 1.0)
        q["env_rel"] = abs(q["L"] - env[i]) / max(env[i], 1.0) if env[i] and env[i] > 1.0 else 0.0
    return out


def fit_weighted_parabola(sel: list[dict], weights: list[float]) -> tuple[float, float, float] | None:
    if len(sel) < 3:
        return None
    x = np.asarray([float(p["x"]) for p in sel], dtype=float)
    y = np.asarray([float(p["y"]) for p in sel], dtype=float)
    w = np.sqrt(np.asarray(weights, dtype=float))
    if float(np.max(x) - np.min(x)) < 40.0 or float(np.sum(w > 0)) < 3:
        return None
    x0 = float(x[0])
    dx = x - x0
    A = np.column_stack([dx * dx, dx, np.ones_like(dx)]) * w[:, None]
    try:
        ap, bp, cp = np.linalg.lstsq(A, y * w, rcond=None)[0]
    except Exception:
        return None
    return float(ap), float(bp - 2.0 * ap * x0), float(ap * x0 * x0 - bp * x0 + cp)


def eval_m3(rows: list[dict], planes: dict, mode: str, metric: str, tau: float, w_bad: float = 0.1) -> dict:
    preds: dict[str, dict] = {}
    n_changed = 0
    for r in rows:
        pts_a, sel_a = r["pts_a"], r["sel_a"]
        if mode == "pre_drop":
            filt = [p for p in pts_a if p[metric] <= tau]
            use_pts = filt if len(filt) >= 6 else pts_a
            if len(use_pts) != len(pts_a):
                n_changed += 1
            preds[r["clip"]] = registry.run(
                "traj_1_2", use_pts, planes[r["cam"]],
                {"selection": "flight_run_drop", "n_points": 20, "frame_size": r["fsize"]},
            )
        elif mode == "sel_drop":
            keep = [p for p in sel_a if p[metric] <= tau]
            use_sel = keep if len(keep) >= 6 else sel_a
            if len(use_sel) == len(sel_a):
                preds[r["clip"]] = r["base"]
            else:
                n_changed += 1
                abc = fit_weighted_parabola(use_sel, [1.0] * len(use_sel))
                preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(use_sel, *abc, planes[r["cam"]], r["fsize"])
        elif mode == "wt":
            ws = [w_bad if p[metric] > tau else 1.0 for p in sel_a]
            if all(w == 1.0 for w in ws):
                preds[r["clip"]] = r["base"]
            else:
                n_changed += 1
                abc = fit_weighted_parabola(sel_a, ws)
                preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(sel_a, *abc, planes[r["cam"]], r["fsize"])
        elif mode == "cont_wt":
            ws = [math.exp(-0.5 * (p[metric] / tau) ** 2) for p in sel_a]
            n_changed += 1
            abc = fit_weighted_parabola(sel_a, ws)
            preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(sel_a, *abc, planes[r["cam"]], r["fsize"])
    res = m1.summarize_preds(rows, preds)
    res["n_clips_changed"] = n_changed
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, _ = m1.load_dataset()
    for r in rows:
        dets = json.loads((m1.REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        r["pts_a"] = annotate_length(r["pts"], by_f)
        r["sel_a"] = annotate_length(r["sel"], by_f)

    # Diagnostic counts
    diag = {}
    for m in ("dL_rel", "med3_rel", "med5_rel", "env_rel"):
        vals_pts = [p[m] for r in rows for p in r["pts_a"] if p["L"] is not None]
        vals_sel = [p[m] for r in rows for p in r["sel_a"] if p["L"] is not None]
        diag[m] = {
            "pts_gt_0.20": sum(v > 0.20 for v in vals_pts),
            "pts_gt_0.30": sum(v > 0.30 for v in vals_pts),
            "pts_gt_0.40": sum(v > 0.40 for v in vals_pts),
            "sel_gt_0.20": sum(v > 0.20 for v in vals_sel),
            "sel_gt_0.30": sum(v > 0.30 for v in vals_sel),
            "sel_gt_0.40": sum(v > 0.40 for v in vals_sel),
            "sel_p95": round(float(np.percentile(vals_sel, 95)), 4),
            "sel_p99": round(float(np.percentile(vals_sel, 99)), 4),
        }
    print("Diagnostics:", json.dumps(diag, indent=2))

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    variants = [
        ("pre_med3_0.40", "pre_drop", "med3_rel", 0.40, 0.1),
        ("pre_med3_0.25", "pre_drop", "med3_rel", 0.25, 0.1),
        ("pre_env_0.30", "pre_drop", "env_rel", 0.30, 0.1),
        ("pre_env_0.20", "pre_drop", "env_rel", 0.20, 0.1),
        ("sel_med3_0.40", "sel_drop", "med3_rel", 0.40, 0.1),
        ("sel_med3_0.25", "sel_drop", "med3_rel", 0.25, 0.1),
        ("sel_med3_0.15", "sel_drop", "med3_rel", 0.15, 0.1),
        ("sel_med5_0.25", "sel_drop", "med5_rel", 0.25, 0.1),
        ("sel_med5_0.15", "sel_drop", "med5_rel", 0.15, 0.1),
        ("sel_env_0.30", "sel_drop", "env_rel", 0.30, 0.1),
        ("sel_env_0.20", "sel_drop", "env_rel", 0.20, 0.1),
        ("sel_env_0.15", "sel_drop", "env_rel", 0.15, 0.1),
        ("sel_dL_0.25", "sel_drop", "dL_rel", 0.25, 0.1),
        ("sel_dL_0.15", "sel_drop", "dL_rel", 0.15, 0.1),
        ("wt_env_0.20_0.1", "wt", "env_rel", 0.20, 0.1),
        ("wt_env_0.15_0.1", "wt", "env_rel", 0.15, 0.1),
        ("wt_med5_0.20_0.1", "wt", "med5_rel", 0.20, 0.1),
        ("cont_env_0.15", "cont_wt", "env_rel", 0.15, 0.1),
        ("cont_env_0.25", "cont_wt", "env_rel", 0.25, 0.1),
        ("cont_med5_0.15", "cont_wt", "med5_rel", 0.15, 0.1),
    ]
    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "diagnostics": diag, "variants": {}}
    for name, mode, metric, tau, w_bad in variants:
        res = eval_m3(rows, planes, mode, metric, tau, w_bad)
        out["variants"][name] = res
        p = res["paired"]
        print(f"{name:18s} chg={res['n_clips_changed']:2d} ok={res['ok']}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']} le6={res['le_6']} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} d={d_str(p)} p_lt0={p['p_lt0']:.3f} tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def d_str(p: dict) -> str:
    return f"{p['delta']:+.4f}" if p["delta"] is not None else "None"


if __name__ == "__main__":
    main()
