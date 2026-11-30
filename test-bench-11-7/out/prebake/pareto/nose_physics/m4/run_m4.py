"""M4 — Center-of-Mass parabolic fit + entry-pose unprojection."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m4"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from test_bench.scoring import registry  # noqa: E402


def build_com_points(pts: list[dict], by_f: dict[int, dict], alpha: float, fallback_tail: bool = True) -> list[dict]:
    out = []
    for p in pts:
        f = int(p["frame"])
        rec = by_f.get(f)
        if rec and rec.get("nose") and rec.get("tailset"):
            tx, ty = float(p["x"]), float(p["y"])
            nx, ny = float(rec["nose"][0]), float(rec["nose"][1])
            cx = (1.0 - alpha) * tx + alpha * nx
            cy = (1.0 - alpha) * ty + alpha * ny
            out.append({**p, "x": cx, "y": cy, "tail_x": tx, "tail_y": ty, "nose_x": nx, "nose_y": ny, "has_nose": True})
        elif fallback_tail:
            out.append({**p, "has_nose": False})
    return out


def entry_body_vector(sel: list[dict], by_f: dict[int, dict], mode: str = "last3_med") -> tuple[float, float] | None:
    vecs = []
    for p in sel:
        rec = by_f.get(int(p["frame"]))
        if rec and rec.get("nose") and rec.get("tailset"):
            vecs.append((
                int(p["frame"]),
                float(rec["nose"][0]) - float(rec["tailset"][0]),
                float(rec["nose"][1]) - float(rec["tailset"][1]),
            ))
    if not vecs:
        return None
    if mode == "last1":
        return vecs[-1][1], vecs[-1][2]
    if mode == "last3_med":
        tail = vecs[-3:]
        return float(np.median([v[1] for v in tail])), float(np.median([v[2] for v in tail]))
    if mode == "all_med":
        return float(np.median([v[1] for v in vecs])), float(np.median([v[2] for v in vecs]))
    return vecs[-1][1], vecs[-1][2]


def shift_parabola(a: float, b: float, c: float, dx: float, dy: float) -> tuple[float, float, float]:
    """Shift y_com(x) to y_tail(x) = y_com(x + dx) - dy."""
    a_t = a
    b_t = 2.0 * a * dx + b
    c_t = a * dx * dx + b * dx + c - dy
    return float(a_t), float(b_t), float(c_t)


def fit_parabola(pts: list[dict]) -> tuple[float, float, float, float] | None:
    if len(pts) < 3:
        return None
    x = np.asarray([float(p["x"]) for p in pts], dtype=float)
    y = np.asarray([float(p["y"]) for p in pts], dtype=float)
    if float(np.max(x) - np.min(x)) < 40.0:
        return None
    x0 = float(x[0])
    dx = x - x0
    A = np.column_stack([dx * dx, dx, np.ones_like(dx)])
    try:
        ap, bp, cp = np.linalg.lstsq(A, y, rcond=None)[0]
    except Exception:
        return None
    rmse = float(np.sqrt(np.mean((y - (ap * dx * dx + bp * dx + cp)) ** 2)))
    a = float(ap)
    b = float(bp - 2.0 * ap * x0)
    c = float(ap * x0 * x0 - bp * x0 + cp)
    return a, b, c, rmse


def eval_m4(rows: list[dict], planes: dict, mode: str, alpha: float, vec_mode: str = "last3_med") -> dict:
    preds: dict[str, dict] = {}
    n_changed = 0
    rmses = []
    for r in rows:
        by_f = r["by_f"]
        sel = r["sel"]
        bvec = entry_body_vector(sel, by_f, mode=vec_mode)
        if bvec is None:
            preds[r["clip"]] = r["base"]
            continue

        if mode in ("sel_shift", "sel_nose_only", "sel_noshift"):
            com_all = build_com_points(sel, by_f, alpha, fallback_tail=(mode != "sel_nose_only"))
            if mode == "sel_nose_only" and len(com_all) < 4:
                preds[r["clip"]] = r["base"]
                continue
            fit = fit_parabola(com_all)
            if fit is None:
                preds[r["clip"]] = r["base"]
                continue
            a, b, c, rmse = fit
            rmses.append(rmse)
            if mode != "sel_noshift":
                a, b, c = shift_parabola(a, b, c, alpha * bvec[0], alpha * bvec[1])
            n_changed += 1
            preds[r["clip"]] = m1.score_with_coeffs(sel, a, b, c, planes[r["cam"]], r["fsize"])

        elif mode == "pre_shift":
            com_pts = build_com_points(r["pts"], by_f, alpha, fallback_tail=True)
            com_res = registry.run(
                "traj_1_2", com_pts, planes[r["cam"]],
                {"selection": "flight_run_drop", "n_points": 20, "frame_size": r["fsize"]},
            )
            c = com_res.get("fit", {}).get("coeffs")
            if c is None:
                preds[r["clip"]] = r["base"]
                continue
            # Recompute entry body vector on selected frames if available
            sel_frames = set(com_res.get("fit", {}).get("selected_frames", []))
            sel_com = [p for p in com_pts if int(p["frame"]) in sel_frames]
            bvec2 = entry_body_vector(sel_com, by_f, mode=vec_mode) or bvec
            a_t, b_t, c_t = shift_parabola(float(c["a"]), float(c["b"]), float(c["c"]), alpha * bvec2[0], alpha * bvec2[1])
            n_changed += 1
            preds[r["clip"]] = m1.score_with_coeffs(sel_com or sel, a_t, b_t, c_t, planes[r["cam"]], r["fsize"])

    res = m1.summarize_preds(rows, preds)
    res["n_clips_changed"] = n_changed
    res["mean_com_rmse_px"] = round(float(np.mean(rmses)), 4) if rmses else None
    return res


def d_str(p: dict) -> str:
    return f"{p['delta']:+.4f}" if p["delta"] is not None else "None"


def eval_cv_unsup_alpha(rows: list[dict], planes: dict, fold_of: dict[str, int], alphas: list[float]) -> dict:
    """5-fold CV where each fold picks alpha minimizing mean CoM parabola RMSE on training fold."""
    preds: dict[str, dict] = {}
    chosen: list[float] = []
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        best_a, best_rmse = 0.0, float("inf")
        for a in alphas:
            rmses = []
            for r in tr:
                fit = fit_parabola(build_com_points(r["sel"], r["by_f"], a, fallback_tail=True))
                if fit is not None:
                    rmses.append(fit[3])
            if rmses and float(np.mean(rmses)) < best_rmse:
                best_rmse = float(np.mean(rmses))
                best_a = a
        chosen.append(best_a)
        for r in te:
            bvec = entry_body_vector(r["sel"], r["by_f"], mode="last3_med")
            fit = fit_parabola(build_com_points(r["sel"], r["by_f"], best_a, fallback_tail=True))
            if bvec is None or fit is None:
                preds[r["clip"]] = r["base"]
            else:
                at, bt, ct = shift_parabola(fit[0], fit[1], fit[2], best_a * bvec[0], best_a * bvec[1])
                preds[r["clip"]] = m1.score_with_coeffs(r["sel"], at, bt, ct, planes[r["cam"]], r["fsize"])
    res = m1.summarize_preds(rows, preds)
    res["fold_alphas"] = chosen
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, _ = m1.load_dataset()
    for r in rows:
        dets = json.loads((m1.REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        r["by_f"] = {int(rec["frame"]): rec for rec in recs}

    n_sel_tot = sum(len(r["sel"]) for r in rows)
    n_sel_nose = sum(1 for r in rows for p in r["sel"] if (r["by_f"].get(int(p["frame"])) or {}).get("nose"))
    diag = {"sel_total_pts": n_sel_tot, "sel_with_nose": n_sel_nose, "nose_frac": round(n_sel_nose / max(1, n_sel_tot), 4)}
    print("Diagnostics:", json.dumps(diag))

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}

    variants = []
    for alpha in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        variants.append((f"sel_shift_a{alpha:.1f}", "sel_shift", alpha, "last3_med"))
    for alpha in (0.2, 0.3, 0.4):
        variants.append((f"sel_last1_a{alpha:.1f}", "sel_shift", alpha, "last1"))
        variants.append((f"sel_allmed_a{alpha:.1f}", "sel_shift", alpha, "all_med"))
        variants.append((f"sel_noseonly_a{alpha:.1f}", "sel_nose_only", alpha, "last3_med"))
        variants.append((f"pre_shift_a{alpha:.1f}", "pre_shift", alpha, "last3_med"))
    variants.append(("sel_noshift_a0.3", "sel_noshift", 0.3, "last3_med"))

    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "diagnostics": diag, "variants": {}}
    for name, mode, alpha, vmode in variants:
        res = eval_m4(rows, planes, mode, alpha, vmode)
        out["variants"][name] = res
        p = res["paired"]
        print(f"{name:20s} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']:2d} le6={res['le_6']:2d} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} d={d_str(p)} p={p['p_lt0']:.3f} rmse={res['mean_com_rmse_px']} tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")

    cv_res = eval_cv_unsup_alpha(rows, planes, fold_of, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    out["variants"]["cv_unsup_rmse"] = cv_res
    p = cv_res["paired"]
    print(f"{'cv_unsup_rmse':20s} ok={cv_res['ok']:2d}/83 mean={cv_res['mean_abs_gt']:.4f} med={cv_res['median_abs_gt']:.4f} le5={cv_res['le_5']:2d} le6={cv_res['le_6']:2d} lost5={len(cv_res['lost_le5'])} dead={len(cv_res['new_dead'])} d={d_str(p)} p={p['p_lt0']:.3f} alphas={cv_res['fold_alphas']}")

    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
