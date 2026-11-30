"""M9 — Pitch-stratified entry-parallax calibration under jump-grouped 5-fold CV."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m9"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402

MIN_JUMPS = 15


def body_theta(by_f: dict[int, dict], frames: list[int], u_pool: np.ndarray, v_up: np.ndarray) -> float | None:
    vals = []
    for f in frames:
        rec = by_f.get(f)
        if rec and rec.get("nose") and rec.get("tailset"):
            b = np.array([
                float(rec["nose"][0]) - float(rec["tailset"][0]),
                float(rec["nose"][1]) - float(rec["tailset"][1]),
            ])
            vals.append(math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool)))))
    return float(np.median(vals)) if vals else None


def huber_mean(vals: np.ndarray, delta: float = 10.0) -> float:
    if len(vals) == 0:
        return 0.0
    m = float(np.median(vals))
    for _ in range(15):
        r = vals - m
        w = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-9))
        m_new = float(np.sum(w * vals) / np.sum(w))
        if abs(m_new - m) < 1e-6:
            break
        m = m_new
    return m


def fit_1d_robust(x: np.ndarray, y: np.ndarray, loss: str) -> tuple[float, float]:
    """Fit y = b0 + b1 * x with OLS, Huber IRLS, or L1 (approximated via IRLS)."""
    if len(x) < 2 or float(np.std(x)) < 1e-6:
        return (float(np.median(y)) if loss == "l1" else float(np.mean(y))), 0.0
    A = np.column_stack([np.ones_like(x), x])
    b0, b1 = np.linalg.lstsq(A, y, rcond=None)[0]
    if loss == "ols":
        return float(b0), float(b1)
    delta = 10.0 if loss == "huber" else 1.0
    n_iter = 25 if loss == "l1" else 15
    for _ in range(n_iter):
        res = y - (b0 + b1 * x)
        if loss == "huber":
            w = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-6))
        else:
            w = 1.0 / np.maximum(np.abs(res), 0.25)
        sw = np.sqrt(w)
        b0_n, b1_n = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        if abs(b0_n - b0) < 1e-5 and abs(b1_n - b1) < 1e-5:
            b0, b1 = b0_n, b1_n
            break
        b0, b1 = b0_n, b1_n
    return float(b0), float(b1)


def fit_shared_slope(tr_ok: list[dict], key: str, loss: str) -> tuple[dict[str, float], float]:
    """Fit y = b0_cam + b1 * x with shared slope b1 across cameras."""
    if len({r["jump"] for r in tr_ok}) < MIN_JUMPS:
        return {"camera0": 0.0, "camera1": 0.0}, 0.0
    sub = [r for r in tr_ok if r[key] is not None]
    if len({r["jump"] for r in sub}) < MIN_JUMPS:
        return {"camera0": 0.0, "camera1": 0.0}, 0.0
    c0 = np.array([1.0 if r["cam"] == "camera0" else 0.0 for r in sub])
    c1 = 1.0 - c0
    x = np.array([float(r[key]) for r in sub])
    y = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in sub])
    A = np.column_stack([c0, c1, x])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    if loss != "ols":
        delta = 10.0 if loss == "huber" else 1.0
        for _ in range(25):
            res = y - A @ beta
            if loss == "huber":
                w = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-6))
            else:
                w = 1.0 / np.maximum(np.abs(res), 0.25)
            sw = np.sqrt(w)
            beta = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
    return {"camera0": float(beta[0]), "camera1": float(beta[1])}, float(beta[2])


def apply_trim(base_res: dict, trim_in: float) -> dict:
    if base_res["status"] != "ok":
        return base_res
    out = copy.deepcopy(base_res)
    new_d = float(out["distance_in"]) - float(trim_in)
    out["distance_in"] = new_d
    out["distance_ft"] = new_d / 12.0
    return out


def eval_method(rows: list[dict], fold_of: dict[str, int], method: str) -> tuple[dict[str, dict], list[dict]]:
    preds: dict[str, dict] = {}
    fold_params: list[dict] = []
    for f in range(5):
        tr_ok = [r for r in rows if fold_of[r["jump"]] != f and r["base"]["status"] == "ok"]
        te = [r for r in rows if fold_of[r["jump"]] == f]
        errs_all = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in tr_ok])
        n_jumps_all = len({r["jump"] for r in tr_ok})

        params: dict = {"fold": f, "n_jumps_all": n_jumps_all}
        # Fit on training fold only
        if method.startswith("const_global_"):
            stat = method.split("_")[-1]
            t = 0.0
            if n_jumps_all >= MIN_JUMPS:
                if stat == "med":
                    t = float(np.median(errs_all))
                elif stat == "mean":
                    t = float(np.mean(errs_all))
                else:
                    t = huber_mean(errs_all)
            params["trim"] = t
            for r in te:
                preds[r["clip"]] = apply_trim(r["base"], t)

        elif method.startswith("const_cam_"):
            stat = method.split("_")[-1]
            trims = {}
            for cam in ("camera0", "camera1"):
                sub = [r for r in tr_ok if r["cam"] == cam]
                if len({r["jump"] for r in sub}) >= MIN_JUMPS:
                    es = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in sub])
                    if stat == "med":
                        trims[cam] = float(np.median(es))
                    elif stat == "mean":
                        trims[cam] = float(np.mean(es))
                    else:
                        trims[cam] = huber_mean(es)
                else:
                    trims[cam] = float(np.median(errs_all)) if n_jumps_all >= MIN_JUMPS else 0.0
            params["trims"] = trims
            for r in te:
                preds[r["clip"]] = apply_trim(r["base"], trims[r["cam"]])

        elif method.startswith("strat2_pool_"):
            _, _, key_tag, stat = method.split("_")
            key = "th_ent" if key_tag == "ent" else "th_take"
            sub = [r for r in tr_ok if r[key] is not None]
            med_th = float(np.median([r[key] for r in sub])) if sub else 0.0
            lo = [r for r in sub if r[key] < med_th]
            hi = [r for r in sub if r[key] >= med_th]
            fallback = float(np.median(errs_all)) if n_jumps_all >= MIN_JUMPS else 0.0
            def _agg(grp: list[dict]) -> float:
                if len({r["jump"] for r in grp}) < MIN_JUMPS:
                    return fallback
                es = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in grp])
                return float(np.median(es)) if stat == "med" else huber_mean(es)
            t_lo, t_hi = _agg(lo), _agg(hi)
            params.update({"med_th": med_th, "t_lo": t_lo, "t_hi": t_hi,
                           "n_j_lo": len({r["jump"] for r in lo}), "n_j_hi": len({r["jump"] for r in hi})})
            for r in te:
                th = r[key]
                t = fallback if th is None else (t_lo if th < med_th else t_hi)
                preds[r["clip"]] = apply_trim(r["base"], t)

        elif method.startswith("strat2_cam_"):
            _, _, key_tag, stat = method.split("_")
            key = "th_ent" if key_tag == "ent" else "th_take"
            cam_models = {}
            for cam in ("camera0", "camera1"):
                sub = [r for r in tr_ok if r["cam"] == cam and r[key] is not None]
                cam_es = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in sub])
                cam_fb = (float(np.median(cam_es)) if stat == "med" else huber_mean(cam_es)) if len({r["jump"] for r in sub}) >= MIN_JUMPS else 0.0
                med_th = float(np.median([r[key] for r in sub])) if sub else 0.0
                lo = [r for r in sub if r[key] < med_th]
                hi = [r for r in sub if r[key] >= med_th]
                t_lo = (float(np.median([float(r["base"]["distance_in"]) - r["gt_in"] for r in lo])) if stat == "med" else huber_mean(np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in lo]))) if len({r["jump"] for r in lo}) >= MIN_JUMPS else cam_fb
                t_hi = (float(np.median([float(r["base"]["distance_in"]) - r["gt_in"] for r in hi])) if stat == "med" else huber_mean(np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in hi]))) if len({r["jump"] for r in hi}) >= MIN_JUMPS else cam_fb
                cam_models[cam] = {"med_th": med_th, "t_lo": t_lo, "t_hi": t_hi, "fb": cam_fb,
                                   "n_j_lo": len({r["jump"] for r in lo}), "n_j_hi": len({r["jump"] for r in hi})}
            params["cam_models"] = cam_models
            for r in te:
                cm = cam_models[r["cam"]]
                th = r[key]
                t = cm["fb"] if th is None else (cm["t_lo"] if th < cm["med_th"] else cm["t_hi"])
                preds[r["clip"]] = apply_trim(r["base"], t)

        elif method.startswith("lin_pool_"):
            _, _, key_tag, loss = method.split("_")
            key = "th_ent" if key_tag == "ent" else "th_take"
            sub = [r for r in tr_ok if r[key] is not None]
            if len({r["jump"] for r in sub}) >= MIN_JUMPS:
                x = np.array([float(r[key]) for r in sub])
                y = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in sub])
                b0, b1 = fit_1d_robust(x, y, loss)
                fb = float(np.median(y)) if loss == "l1" else float(np.mean(y))
            else:
                b0, b1, fb = 0.0, 0.0, 0.0
            params.update({"b0": b0, "b1": b1})
            for r in te:
                t = fb if r[key] is None else (b0 + b1 * float(r[key]))
                preds[r["clip"]] = apply_trim(r["base"], t)

        elif method.startswith("lin_cam_"):
            _, _, key_tag, loss = method.split("_")
            key = "th_ent" if key_tag == "ent" else "th_take"
            cam_models = {}
            for cam in ("camera0", "camera1"):
                sub = [r for r in tr_ok if r["cam"] == cam and r[key] is not None]
                if len({r["jump"] for r in sub}) >= MIN_JUMPS:
                    x = np.array([float(r[key]) for r in sub])
                    y = np.array([float(r["base"]["distance_in"]) - r["gt_in"] for r in sub])
                    b0, b1 = fit_1d_robust(x, y, loss)
                    fb = float(np.median(y)) if loss == "l1" else float(np.mean(y))
                else:
                    b0, b1, fb = 0.0, 0.0, 0.0
                cam_models[cam] = {"b0": b0, "b1": b1, "fb": fb, "n_j": len({r["jump"] for r in sub})}
            params["cam_models"] = cam_models
            for r in te:
                cm = cam_models[r["cam"]]
                t = cm["fb"] if r[key] is None else (cm["b0"] + cm["b1"] * float(r[key]))
                preds[r["clip"]] = apply_trim(r["base"], t)

        elif method.startswith("lin_shared_"):
            _, _, key_tag, loss = method.split("_")
            key = "th_ent" if key_tag == "ent" else "th_take"
            ints, b1 = fit_shared_slope(tr_ok, key, loss)
            params.update({"ints": ints, "b1": b1})
            for r in te:
                t = ints[r["cam"]] + (b1 * float(r[key]) if r[key] is not None else 0.0)
                preds[r["clip"]] = apply_trim(r["base"], t)
        else:
            raise ValueError(method)
        fold_params.append(params)
    return preds, fold_params


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    for r in rows:
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        by_f = {int(rec["frame"]): rec for rec in recs}
        u_pool, v_up = bases[r["cam"]]
        sel = r["sel"]
        r["th_take"] = body_theta(by_f, [int(p["frame"]) for p in sel[:3]], u_pool, v_up) if sel else None
        r["th_ent"] = body_theta(by_f, [int(p["frame"]) for p in sel[-3:]], u_pool, v_up) if sel else None

    jids = sorted({r["jump"] for r in rows})
    fold_of = {j: i % 5 for i, j in enumerate(jids)}

    base_sum = m1.summarize_preds(rows, {r["clip"]: r["base"] for r in rows})
    legacy_diff = m1.check_legacy_last_n(rows, planes)

    methods = [
        # No-pitch ablations
        "const_global_med", "const_global_huber", "const_global_mean",
        "const_cam_med", "const_cam_huber", "const_cam_mean",
        # Pitch-stratified 2-bin
        "strat2_pool_ent_med", "strat2_pool_ent_huber",
        "strat2_pool_take_med", "strat2_pool_take_huber",
        "strat2_cam_ent_med", "strat2_cam_take_med",
        # Low-DOF continuous pitch-parallax
        "lin_pool_ent_ols", "lin_pool_ent_huber", "lin_pool_ent_l1",
        "lin_pool_take_ols", "lin_pool_take_huber", "lin_pool_take_l1",
        "lin_cam_ent_ols", "lin_cam_ent_huber", "lin_cam_ent_l1",
        "lin_cam_take_ols", "lin_cam_take_huber", "lin_cam_take_l1",
        "lin_shared_ent_ols", "lin_shared_ent_huber", "lin_shared_ent_l1",
        "lin_shared_take_ols", "lin_shared_take_huber", "lin_shared_take_l1",
    ]

    out = {"baseline": base_sum, "legacy_last_n_max_diff": legacy_diff, "variants": {}}
    for m in methods:
        preds, fparams = eval_method(rows, fold_of, m)
        res = m1.summarize_preds(rows, preds)
        res["fold_params"] = fparams
        # Per-camera mean |d-gt| on ok clips
        for cam in ("camera0", "camera1"):
            ces = [abs(preds[r["clip"]]["distance_in"] - r["gt_in"]) for r in rows if r["cam"] == cam and preds[r["clip"]]["status"] == "ok"]
            res[f"{cam}_mean_abs_gt"] = round(float(np.mean(ces)), 4)
            res[f"{cam}_le5"] = int(sum(1 for e in ces if e <= 5.0))
        out["variants"][m] = res
        p = res["paired"]
        print(
            f"{m:24s} ok={res['ok']:2d}/83 mean={res['mean_abs_gt']:.4f} med={res['median_abs_gt']:.4f} "
            f"le5={res['le_5']:2d} le6={res['le_6']:2d} lost5={len(res['lost_le5']):2d} dead={len(res['new_dead'])} "
            f"d={p['delta']:+.4f} ci=[{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] p={p['p_lt0']:.3f} "
            f"tv={res['twoview_mean_abs_gt0']:.4f} c0={res['camera0_mean_abs_gt']:.4f}(le5={res['camera0_le5']}) "
            f"c1={res['camera1_mean_abs_gt']:.4f}(le5={res['camera1_le5']})"
        )

    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
