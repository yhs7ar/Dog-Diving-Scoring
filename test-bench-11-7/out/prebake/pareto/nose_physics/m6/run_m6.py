"""M6 — Dual-regime (tailset-first vs nose-first) deceleration + pitch-kink splash cutoff."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m6"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from test_bench.scoring import registry  # noqa: E402


def compute_kinematics(sel: list[dict], by_f: dict[int, dict], u_pool: np.ndarray, v_up: np.ndarray) -> dict:
    """Compute pool-parallel velocities, pitch angles, and entry regime (no gt_in)."""
    n = len(sel)
    v_u = [None] * n
    thetas = [None] * n
    nf_flags = []
    for i, p in enumerate(sel):
        f = int(p["frame"])
        rec = by_f.get(f)
        if rec and rec.get("nose") and rec.get("tailset"):
            nx, ny = float(rec["nose"][0]), float(rec["nose"][1])
            tx, ty = float(rec["tailset"][0]), float(rec["tailset"][1])
            b = np.array([nx - tx, ny - ty])
            thetas[i] = math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool))))
            nf_flags.append(ny >= ty)
        if i > 0:
            dt = max(1, f - int(sel[i - 1]["frame"]))
            dp = np.array([float(p["x"]) - float(sel[i - 1]["x"]), float(p["y"]) - float(sel[i - 1]["y"])])
            v_u[i] = float(np.dot(dp, u_pool)) / dt
    # Entry regime from last 2 valid posture frames
    is_nose_first = bool(nf_flags and sum(nf_flags[-2:]) > len(nf_flags[-2:]) / 2.0)
    valid_vu = [v for v in v_u[1:-2] if v is not None] or [v for v in v_u[1:] if v is not None]
    med_vu = float(np.median(valid_vu)) if valid_vu else 0.0
    return {"v_u": v_u, "thetas": thetas, "is_nose_first": is_nose_first, "med_vu": med_vu}


def find_cutoff(
    sel: list[dict],
    kin: dict,
    alpha_tail: float,
    alpha_nose: float,
    kink_deg: float | None,
    dual_regime: bool = True,
    min_keep: int = 5,
) -> int:
    """Return cutoff index (exclusive) in sel."""
    n = len(sel)
    if n <= min_keep:
        return n
    v_u, thetas = kin["v_u"], kin["thetas"]
    med_vu = kin["med_vu"]
    if med_vu <= 1.0:
        return n
    is_nf = kin["is_nose_first"] and dual_regime
    alpha = alpha_nose if is_nf else alpha_tail

    for i in range(min_keep, n):
        vu = v_u[i]
        # 1. Pool-parallel deceleration / stall / reversal
        if vu is not None and vu < alpha * med_vu:
            return i
        # 2. Pitch-kink + mild deceleration (tailset-first only when dual_regime=True)
        if kink_deg is not None and not is_nf:
            th_cur, th_prev = thetas[i], thetas[i - 1]
            if th_cur is not None and th_prev is not None:
                dth = th_cur - th_prev
                if dth < -kink_deg and (vu is None or vu < 0.75 * med_vu):
                    return i
    return n


def apply_variant(
    rows: list[dict],
    planes: dict,
    alpha_tail: float,
    alpha_nose: float,
    kink_deg: float | None,
    dual_regime: bool,
    mode: str = "sel_cut",
    min_keep: int = 5,
) -> tuple[dict[str, dict], int, float | None]:
    preds: dict[str, dict] = {}
    n_changed = 0
    rmses = []
    for r in rows:
        sel = r["sel"]
        cut = find_cutoff(sel, r["kin"], alpha_tail, alpha_nose, kink_deg, dual_regime, min_keep)
        if cut >= len(sel):
            preds[r["clip"]] = r["base"]
            continue
        n_changed += 1
        if mode == "sel_cut":
            use_sel = sel[:cut]
            res = registry.run(
                "traj_1_2", use_sel, planes[r["cam"]],
                {"selection": "all", "n_points": 20, "frame_size": r["fsize"]},
            )
        else:
            cut_frame = int(sel[cut]["frame"])
            use_pts = [p for p in r["pts"] if int(p["frame"]) < cut_frame]
            res = registry.run(
                "traj_1_2", use_pts, planes[r["cam"]],
                {"selection": "flight_run_drop", "n_points": 20, "frame_size": r["fsize"]},
            )
        preds[r["clip"]] = res
        rms = (res.get("fit") or {}).get("rms_px")
        if res.get("status") == "ok" and rms is not None:
            rmses.append(float(rms))
    return preds, n_changed, (round(float(np.mean(rmses)), 4) if rmses else None)


def eval_cv_unsup(rows: list[dict], planes: dict, fold_of: dict[str, int], grid: list[tuple]) -> dict:
    preds: dict[str, dict] = {}
    chosen = []
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        best_cfg, best_key = grid[0], (-1, -float("inf"))
        for cfg in grid:
            tr_preds, _, tr_rmse = apply_variant(tr, planes, *cfg)
            n_ok = sum(1 for r in tr if tr_preds[r["clip"]]["status"] == "ok")
            key = (n_ok, -(tr_rmse if tr_rmse is not None else 1e9))
            if key > best_key:
                best_key = key
                best_cfg = cfg
        chosen.append({
            "alpha_tail": best_cfg[0], "alpha_nose": best_cfg[1],
            "kink_deg": best_cfg[2], "dual_regime": best_cfg[3], "mode": best_cfg[4],
        })
        te_preds, _, _ = apply_variant(te, planes, *best_cfg)
        preds.update(te_preds)
    res = m1.summarize_preds(rows, preds)
    res["fold_choices"] = chosen
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    for r in rows:
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        r["kin"] = compute_kinematics(r["sel"], by_f, u_pool, v_up)

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)
    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}

    variants = [
        ("sel_rev_only", 0.0, 0.0, None, False, "sel_cut"),
        ("sel_a0.20_nodual", 0.20, 0.20, None, False, "sel_cut"),
        ("sel_a0.35_nodual", 0.35, 0.35, None, False, "sel_cut"),
        ("sel_a0.50_nodual", 0.50, 0.50, None, False, "sel_cut"),
        ("sel_dual_a0.20_n0.0", 0.20, 0.0, None, True, "sel_cut"),
        ("sel_dual_a0.35_n0.0", 0.35, 0.0, None, True, "sel_cut"),
        ("sel_dual_a0.50_n0.0", 0.50, 0.0, None, True, "sel_cut"),
        ("sel_dual_a0.35_k15", 0.35, 0.0, 15.0, True, "sel_cut"),
        ("sel_dual_a0.35_k20", 0.35, 0.0, 20.0, True, "sel_cut"),
        ("sel_dual_a0.50_k15", 0.50, 0.0, 15.0, True, "sel_cut"),
        ("sel_dual_a0.50_k20", 0.50, 0.0, 20.0, True, "sel_cut"),
        ("pre_dual_a0.35_k20", 0.35, 0.0, 20.0, True, "pre_cut"),
        ("pre_dual_a0.50_k20", 0.50, 0.0, 20.0, True, "pre_cut"),
        ("pre_rev_only", 0.0, 0.0, None, False, "pre_cut"),
    ]

    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for name, at, an, kd, dr, md in variants:
        preds, n_chg, mean_rms = apply_variant(rows, planes, at, an, kd, dr, md)
        res = m1.summarize_preds(rows, preds)
        res["n_clips_changed"] = n_chg
        res["mean_rms_px"] = mean_rms
        out["variants"][name] = res
        p = res["paired"]
        d_s = f"{p['delta']:+.4f}" if p["delta"] is not None else "None"
        p_s = f"{p['p_lt0']:.3f}" if p["p_lt0"] is not None else "None"
        print(f"{name:22s} chg={n_chg:2d} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} le5={res['le_5']:2d} le6={res['le_6']:2d} lost5={len(res['lost_le5'])} dead={len(res['new_dead'])} rev={len(res['revived'])} d={d_s} p={p_s} tv={res['twoview_ok']}/45({res['twoview_mean_abs_gt0']:.4f})")

    cv_grid = [(at, an, kd, dr, md) for _, at, an, kd, dr, md in variants]
    cv_res = eval_cv_unsup(rows, planes, fold_of, cv_grid)
    out["variants"]["cv_unsup_ok_rms"] = cv_res
    p = cv_res["paired"]
    print(f"{'cv_unsup_ok_rms':22s} ok={cv_res['ok']:2d}/83 mean={cv_res['mean_abs_gt']:.4f} med={cv_res['median_abs_gt']:.4f} le5={cv_res['le_5']:2d} le6={cv_res['le_6']:2d} lost5={len(cv_res['lost_le5'])} dead={len(cv_res['new_dead'])} d={p['delta']:+.4f} p={p['p_lt0']:.3f} tv={cv_res['twoview_ok']}/45({cv_res['twoview_mean_abs_gt0']:.4f})")

    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
