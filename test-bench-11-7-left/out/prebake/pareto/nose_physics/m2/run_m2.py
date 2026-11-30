"""M2 — Angular-momentum pitch continuity & reversed-heading gate."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m2"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from test_bench.scoring import registry  # noqa: E402
from test_bench.scoring.arc_2d import _select as select_points  # noqa: E402


def wrap_deg(rad: float) -> float:
    return math.degrees((rad + math.pi) % (2.0 * math.pi) - math.pi)


def annotate_frames(pts: list[dict], by_f: dict[int, dict], u_pool: np.ndarray, v_up: np.ndarray) -> list[dict]:
    out = []
    prev_th, prev_f = None, None
    for p in pts:
        f = int(p["frame"])
        rec = by_f.get(f)
        rev, th, dth = False, None, 0.0
        if rec and rec.get("nose") and rec.get("tailset"):
            b = np.array([float(rec["nose"][0]) - float(rec["tailset"][0]),
                          float(rec["nose"][1]) - float(rec["tailset"][1])], dtype=float)
            bu, bv = float(np.dot(b, u_pool)), float(np.dot(b, v_up))
            rev = bu < 0.0
            th = math.atan2(bv, bu)
            if prev_th is not None and f > prev_f:
                dth = abs(wrap_deg(th - prev_th)) / float(f - prev_f)
            prev_th, prev_f = th, f
        out.append({**p, "rev": rev, "theta": th, "dth": dth})
    # Local 3-point median angular residual
    ths = [q["theta"] for q in out]
    for i, q in enumerate(out):
        if q["theta"] is None:
            q["med3"] = 0.0
            continue
        nbrs = [ths[j] for j in (i - 1, i, i + 1) if 0 <= j < len(ths) and ths[j] is not None]
        if len(nbrs) >= 2:
            s = sum(math.sin(t) for t in nbrs)
            c = sum(math.cos(t) for t in nbrs)
            q["med3"] = abs(wrap_deg(q["theta"] - math.atan2(s, c)))
        else:
            q["med3"] = 0.0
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


def eval_m2(rows: list[dict], planes: dict, mode: str, tau: float = 35.0, w_bad: float = 0.1) -> dict:
    preds: dict[str, dict] = {}
    for r in rows:
        pts_a, sel_a = r["pts_a"], r["sel_a"]
        if mode == "rev_pre_drop":
            filt = [p for p in pts_a if not p["rev"]]
            use_pts = filt if len(filt) >= 6 else pts_a
            preds[r["clip"]] = registry.run("traj_1_2", use_pts, planes[r["cam"]],
                                            {"selection": "flight_run_drop", "n_points": 20, "frame_size": r["fsize"]})
            continue
        if mode == "comb_pre_drop":
            filt = [p for p in pts_a if (not p["rev"]) and p["dth"] <= tau]
            use_pts = filt if len(filt) >= 6 else pts_a
            preds[r["clip"]] = registry.run("traj_1_2", use_pts, planes[r["cam"]],
                                            {"selection": "flight_run_drop", "n_points": 20, "frame_size": r["fsize"]})
            continue
        if mode.endswith("_drop"):
            if mode == "rev_sel_drop":
                keep = [p for p in sel_a if not p["rev"]]
            elif mode == "dth_sel_drop":
                keep = [p for p in sel_a if p["dth"] <= tau]
            elif mode == "med3_sel_drop":
                keep = [p for p in sel_a if p["med3"] <= tau]
            elif mode == "comb_sel_drop":
                keep = [p for p in sel_a if (not p["rev"]) and p["dth"] <= tau]
            else:
                keep = [p for p in sel_a if (not p["rev"]) and p["med3"] <= tau]
            use_sel = keep if len(keep) >= 6 else sel_a
            if len(use_sel) == len(sel_a):
                preds[r["clip"]] = r["base"]
            else:
                abc = fit_weighted_parabola(use_sel, [1.0] * len(use_sel))
                preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(use_sel, *abc, planes[r["cam"]], r["fsize"])
        else:
            if mode == "rev_wt":
                ws = [w_bad if p["rev"] else 1.0 for p in sel_a]
            elif mode == "dth_wt":
                ws = [w_bad if p["dth"] > tau else 1.0 for p in sel_a]
            elif mode == "med3_wt":
                ws = [w_bad if p["med3"] > tau else 1.0 for p in sel_a]
            else:
                ws = [w_bad if (p["rev"] or p["dth"] > tau) else 1.0 for p in sel_a]
            if all(w == 1.0 for w in ws):
                preds[r["clip"]] = r["base"]
            else:
                abc = fit_weighted_parabola(sel_a, ws)
                preds[r["clip"]] = r["base"] if abc is None else m1.score_with_coeffs(sel_a, *abc, planes[r["cam"]], r["fsize"])
    return m1.summarize_preds(rows, preds)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    for r in rows:
        dets = json.loads((m1.REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        r["pts_a"] = annotate_frames(r["pts"], by_f, u_pool, v_up)
        r["sel_a"] = annotate_frames(r["sel"], by_f, u_pool, v_up)

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    variants = [
        ("rev_pre_drop", "rev_pre_drop", 35.0, 0.1),
        ("rev_sel_drop", "rev_sel_drop", 35.0, 0.1),
        ("rev_wt_0.1", "rev_wt", 35.0, 0.1),
        ("rev_wt_0.25", "rev_wt", 35.0, 0.25),
        ("dth_sel_drop_20", "dth_sel_drop", 20.0, 0.1),
        ("dth_sel_drop_35", "dth_sel_drop", 35.0, 0.1),
        ("dth_sel_drop_50", "dth_sel_drop", 50.0, 0.1),
        ("med3_sel_drop_20", "med3_sel_drop", 20.0, 0.1),
        ("med3_sel_drop_35", "med3_sel_drop", 35.0, 0.1),
        ("med3_sel_drop_50", "med3_sel_drop", 50.0, 0.1),
        ("dth_wt_35_0.1", "dth_wt", 35.0, 0.1),
        ("med3_wt_35_0.1", "med3_wt", 35.0, 0.1),
        ("comb_pre_drop_35", "comb_pre_drop", 35.0, 0.1),
        ("comb_sel_drop_35", "comb_sel_drop", 35.0, 0.1),
        ("comb_med3_drop_35", "comb_med3_drop", 35.0, 0.1),
        ("comb_wt_35_0.1", "comb_wt", 35.0, 0.1),
    ]
    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for name, mode, tau, w_bad in variants:
        res = eval_m2(rows, planes, mode, tau, w_bad)
        out["variants"][name] = res
        p = res["paired"]
        print(f"{name:20s} ok={res['ok']}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']} le6={res['le_6']} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} d={p['delta']:+.4f} p_lt0={p['p_lt0']:.3f} tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
