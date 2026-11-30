"""X3 / I6 — Fit RMS residual vs |d - gt| correlation falsification probe.

Recomputes each cell's parabolic fit RMS from stored coeffs + selected points
(and verifies a full bake-level rerun of traj_1_2 over all 83 clips x 6 windows),
then correlates fit RMS (and dof-adjusted RMS, Jacobian cone width sigma_d_in)
against |d - gt_in|, |d - judge_in|, pixel_error_px, and Y_gt-corrected error.
Gate: r >= 0.5 keeps I6; r < 0.4 kills it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving.pool import homography as Hmod  # noqa: E402
from test_bench import manifest as Mmod         # noqa: E402
from test_bench.scoring import registry         # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "x3"


def pearson_r(x: list[float], y: list[float]) -> float:
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(xa) < 2:
        return float("nan")
    xm, ym = xa - xa.mean(), ya - ya.mean()
    denom = math.sqrt(float((xm * xm).sum() * (ym * ym).sum()))
    return float((xm * ym).sum() / denom) if denom > 0.0 else float("nan")


def spearman_rho(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")

    def _rank(vals: np.ndarray) -> np.ndarray:
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(len(vals), dtype=float)
        i = 0
        while i < len(vals):
            j = i + 1
            while j < len(vals) and vals[order[j]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j - 1) + 1.0
            for k in range(i, j):
                ranks[order[k]] = avg_r
            i = j
        return ranks

    return pearson_r(_rank(np.asarray(x, dtype=float)), _rank(np.asarray(y, dtype=float)))


def fisher_ci95(r: float, n: int) -> list[float] | None:
    if n <= 3 or math.isnan(r) or abs(r) >= 1.0:
        return None
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return [float(math.tanh(z - 1.96 * se)), float(math.tanh(z + 1.96 * se))]


def ols_summary(x: list[float], y: list[float]) -> dict:
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    r = pearson_r(x, y)
    rho = spearman_rho(x, y)
    slope, intercept = np.polyfit(xa, ya, 1) if len(xa) >= 2 and np.std(xa) > 0 else (0.0, float(np.mean(ya)))
    return {
        "n": int(len(xa)),
        "pearson_r": float(r),
        "r_ci95": fisher_ci95(r, len(xa)),
        "r2": float(r * r) if not math.isnan(r) else None,
        "spearman_rho": float(rho),
        "slope": float(slope),
        "intercept": float(intercept),
    }


def cross_at_y(H: np.ndarray, coeffs: dict, yc: float) -> float | None:
    p = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]], dtype=float))
    line = np.cross([p[0, 0], p[0, 1], 1.0], [p[1, 0], p[1, 1], 1.0])
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    A, B, C = a * line[1], b * line[1] + line[0], c * line[1] + line[2]
    disc = B * B - 4.0 * A * C
    if abs(A) < 1e-12 or disc < 0.0:
        return None
    sq = math.sqrt(disc)
    best = None
    for xr in [(-B + sq) / (2.0 * A), (-B - sq) / (2.0 * A)]:
        yr = a * xr * xr + b * xr + c
        Xw = float(Hmod.apply_homography_inv(H, [[xr, yr]])[0, 0])
        if -5.0 <= Xw <= 40.0 and (best is None or Xw > best):
            best = Xw
    return None if best is None else best * 12.0


def cone_sigma_in(H: np.ndarray, pts: list[list[float]], coeffs: dict,
                  yc: float, d0: float) -> float | None:
    """Delta-method std dev (in) of centerline crossing distance from fit residual."""
    n = len(pts)
    if n <= 3:
        return None
    arr = np.asarray(pts, dtype=float)
    xs, ys = arr[:, 0], arr[:, 1]
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    resid = a * xs * xs + b * xs + c - ys
    s2 = float(np.sum(resid * resid)) / float(n - 3)
    m = float(xs.mean())
    s = float(xs.std())
    if s < 1e-6:
        return None
    u = (xs - m) / s
    U_mat = np.column_stack([u * u, u, np.ones(n, dtype=float)])
    utu = U_mat.T @ U_mat
    if np.linalg.cond(utu) > 1e10:
        return None
    cov_u = s2 * np.linalg.inv(utu)
    # Express y = p2*u^2 + p1*u + p0 in centered/scaled coordinates
    p2 = a * s * s
    p1 = (2.0 * a * m + b) * s
    p0 = a * m * m + b * m + c
    p_vec = [p2, p1, p0]

    def _to_abc(pv: list[float]) -> dict:
        q2, q1, q0 = pv
        return {
            "a": q2 / (s * s),
            "b": q1 / s - 2.0 * q2 * m / (s * s),
            "c": q0 - q1 * m / s + q2 * m * m / (s * s),
        }

    grad = np.zeros(3, dtype=float)
    for j in range(3):
        eps = max(1e-4, abs(p_vec[j]) * 1e-4)
        pv_p, pv_m = list(p_vec), list(p_vec)
        pv_p[j] += eps
        pv_m[j] -= eps
        dp = cross_at_y(H, _to_abc(pv_p), yc)
        dm = cross_at_y(H, _to_abc(pv_m), yc)
        if dp is None or dm is None:
            return None
        grad[j] = (dp - dm) / (2.0 * eps)
    var_d = float(grad @ cov_u @ grad)
    return math.sqrt(max(0.0, var_d))


def summarize_group(items: list[dict]) -> dict:
    if not items:
        return {"n": 0}
    rms = [x["rms_px"] for x in items]
    dof = [x["dof_rms_px"] for x in items if x["dof_rms_px"] is not None]
    agt = [x["abs_gt"] for x in items]
    aj = [x["abs_judge"] for x in items]
    px = [x["px_err"] for x in items]
    out = {
        "n": len(items),
        "rms_px_mean": float(np.mean(rms)),
        "rms_px_median": float(np.median(rms)),
        "abs_gt_mean_in": float(np.mean(agt)),
        "abs_gt_median_in": float(np.median(agt)),
        "rms_vs_abs_gt": ols_summary(rms, agt),
        "rms_vs_abs_judge": ols_summary(rms, aj),
        "rms_vs_pixel_error_px": ols_summary(rms, px),
        "pixel_error_px_vs_abs_gt": ols_summary(px, agt),
    }
    if len(dof) == len(items):
        out["dof_rms_vs_abs_gt"] = ols_summary(dof, agt)
    ycorr = [x for x in items if x["abs_y_corr_gt"] is not None]
    if len(ycorr) >= 3:
        out["rms_vs_abs_y_corr_gt"] = ols_summary(
            [x["rms_px"] for x in ycorr], [x["abs_y_corr_gt"] for x in ycorr]
        )
    cone = [x for x in items if x["cone_sigma_in"] is not None]
    if len(cone) >= 3:
        out["cone_sigma_vs_abs_gt"] = ols_summary(
            [x["cone_sigma_in"] for x in cone], [x["abs_gt"] for x in cone]
        )
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    H_mats = {cam: np.array(doc["homography"], dtype=float) for cam, doc in planes.items()}

    max_rms_diff_coeffs = 0.0
    max_rms_diff_bake = 0.0
    max_dist_diff_bake = 0.0
    status_mismatches = 0
    cells: list[dict] = []
    frd_cells: list[dict] = []

    for row in res_doc["rows"]:
        cid = row["clip_id"]
        cam = "camera0" if cid.endswith("_camera0") else "camera1"
        H = H_mats[cam]
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        pts_acc = [
            {"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
             "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
            for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None
        ]
        w_h = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        gt = row["gt"]
        gt_in, judge_in = float(gt["gt_in"]), float(gt["judge_in"])
        y_gt = float(Hmod.apply_homography_inv(H, [[float(gt["x_px"]), float(gt["y_px"])]])[0, 1])

        for run in row["runs"]:
            np_val = run["n_points"]
            sc = run["score"]
            bake_res = registry.run(
                "traj_1_2", pts_acc, planes[cam],
                {"selection": "last_n", "n_points": np_val, "frame_size": w_h},
            )
            if bake_res["status"] != sc["status"]:
                status_mismatches += 1
            if sc["status"] == "ok":
                fit = sc["fit"]
                coeffs = fit["coeffs"]
                sel_px = fit["selected_px"]
                arr = np.asarray(sel_px, dtype=float)
                resid = float(coeffs["a"]) * arr[:, 0] ** 2 + float(coeffs["b"]) * arr[:, 0] + float(coeffs["c"]) - arr[:, 1]
                rms_coeffs = float(np.sqrt(np.mean(resid * resid)))
                dof_rms = float(np.sqrt(np.sum(resid * resid) / (len(arr) - 3))) if len(arr) > 3 else None
                max_rms_diff_coeffs = max(max_rms_diff_coeffs, abs(rms_coeffs - float(fit["rms_px"])))
                max_rms_diff_bake = max(max_rms_diff_bake, abs(float(bake_res["fit"]["rms_px"]) - float(fit["rms_px"])))
                max_dist_diff_bake = max(max_dist_diff_bake, abs(float(bake_res["distance_in"]) - float(sc["distance_in"])))

                d0 = float(sc["distance_in"])
                d_ygt = cross_at_y(H, coeffs, y_gt)
                sigma_d = cone_sigma_in(H, sel_px, coeffs, float(fit["centerline_yc_ft"]), d0)
                cells.append({
                    "clip_id": cid, "cam": cam, "n_points": str(np_val),
                    "n_used": int(fit["n_points_used"]),
                    "x_span_px": float(arr[:, 0].max() - arr[:, 0].min()),
                    "rms_px": rms_coeffs,
                    "dof_rms_px": dof_rms,
                    "cone_sigma_in": sigma_d,
                    "d_in": d0,
                    "abs_gt": abs(d0 - gt_in),
                    "abs_judge": abs(d0 - judge_in),
                    "abs_y_corr_gt": abs(d_ygt - gt_in) if d_ygt is not None else None,
                    "px_err": float(run["pixel_error_px"]),
                })

            frd_res = registry.run(
                "traj_1_2", pts_acc, planes[cam],
                {"selection": "flight_run_drop", "n_points": np_val, "frame_size": w_h},
            )
            if frd_res["status"] == "ok":
                frd_cells.append({
                    "clip_id": cid, "cam": cam, "n_points": str(np_val),
                    "rms_px": float(frd_res["fit"]["rms_px"]),
                    "abs_gt": abs(float(frd_res["distance_in"]) - gt_in),
                    "abs_judge": abs(float(frd_res["distance_in"]) - judge_in),
                })

    rms_all = np.asarray([c["rms_px"] for c in cells], dtype=float)
    agt_all = np.asarray([c["abs_gt"] for c in cells], dtype=float)
    pct_keys = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    rms_pcts = {str(p): float(v) for p, v in zip(pct_keys, np.percentile(rms_all, pct_keys))}

    cuts = []
    for thr in [1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 1e9]:
        m = rms_all <= thr
        sub = agt_all[m]
        cuts.append({
            "threshold_px": None if thr > 1e8 else float(thr),
            "kept": int(m.sum()),
            "kept_frac": float(m.mean()),
            "mean_abs_gt_in": float(sub.mean()) if len(sub) else None,
            "median_abs_gt_in": float(np.median(sub)) if len(sub) else None,
            "le_6_in_frac": float((sub <= 6.0).mean()) if len(sub) else None,
            "le_3_in_frac": float((sub <= 3.0).mean()) if len(sub) else None,
        })

    by_clip: dict[str, list[dict]] = {}
    for c in cells:
        by_clip.setdefault(c["clip_id"], []).append(c)
    m2_best = [min(v, key=lambda x: x["abs_gt"]) for v in by_clip.values()]
    m2_mean_rms = [float(np.mean([x["rms_px"] for x in v])) for v in by_clip.values()]
    m2_mean_agt = [float(np.mean([x["abs_gt"] for x in v])) for v in by_clip.values()]

    win_all = [c for c in cells if c["n_points"] == "all"]
    top_rms_all = sorted(win_all, key=lambda x: -x["rms_px"])[:6]
    low_rms_bad = sorted([c for c in win_all if c["rms_px"] < 3.0 and c["abs_gt"] > 20.0], key=lambda x: -x["abs_gt"])[:6]

    overall = summarize_group(cells)
    r_main = overall["rms_vs_abs_gt"]["pearson_r"]
    gate_pass = bool(r_main >= 0.5)
    gate_kill = bool(r_main < 0.4)

    metrics = {
        "item": "X3 / I6",
        "gate_rule": "r >= 0.5 keeps I6; r < 0.4 kills it",
        "verdict": "FAIL — I6 killed" if gate_kill else ("PASS" if gate_pass else "INCONCLUSIVE"),
        "verification": {
            "cells_total": 498,
            "ok_cells": len(cells),
            "status_mismatches_vs_results": status_mismatches,
            "max_rms_diff_coeffs_px": max_rms_diff_coeffs,
            "max_rms_diff_bake_px": max_rms_diff_bake,
            "max_dist_diff_bake_in": max_dist_diff_bake,
        },
        "overall_ok": overall,
        "by_window": {w: summarize_group([c for c in cells if c["n_points"] == w]) for w in ["4", "6", "8", "12", "20", "all"]},
        "by_camera": {cam: summarize_group([c for c in cells if c["cam"] == cam]) for cam in ["camera0", "camera1"]},
        "by_camera_win_all": {cam: summarize_group([c for c in win_all if c["cam"] == cam]) for cam in ["camera0", "camera1"]},
        "clip_level_n79": {
            "best_of_6_rms_vs_abs_gt": ols_summary([x["rms_px"] for x in m2_best], [x["abs_gt"] for x in m2_best]),
            "clip_mean_rms_vs_mean_abs_gt": ols_summary(m2_mean_rms, m2_mean_agt),
        },
        "flight_run_drop": {
            "n_ok": len(frd_cells),
            "rms_vs_abs_gt": ols_summary([x["rms_px"] for x in frd_cells], [x["abs_gt"] for x in frd_cells]),
            "rms_vs_abs_judge": ols_summary([x["rms_px"] for x in frd_cells], [x["abs_judge"] for x in frd_cells]),
        },
        "rms_percentiles_px": rms_pcts,
        "threshold_sweep": cuts,
        "diagnostics": {
            "top_rms_win_all": [{k: c[k] for k in ("clip_id", "n_used", "rms_px", "abs_gt", "px_err")} for c in top_rms_all],
            "low_rms_high_err_win_all": [{k: c[k] for k in ("clip_id", "n_used", "rms_px", "abs_gt", "px_err")} for c in low_rms_bad],
        },
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"overall r(rms_px, |d-gt|) = {r_main:+.4f}, rho = {overall['rms_vs_abs_gt']['spearman_rho']:+.4f}, verdict = {metrics['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
