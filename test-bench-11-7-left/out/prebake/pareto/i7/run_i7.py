"""I7 — two-view selection (choose, don't average) across 45 jumps / 83 clips.

Evaluates non-averaging two-view selection rules vs single-camera baselines,
naive averaging, and oracle upper bounds under both `flight_run_drop` (I4
default) and `last_n` across `n_points in {8, 20, "all"}`. Separates coverage
gain from paired view selection on double-camera jumps, and reports error vs
both jump-level `judge_in` and clip-level `gt_in` (`gt_chosen` and
`gt_cam0_else_cam1`) with jump-clustered bootstrap CIs and jump-grouped CV.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving.pool import homography as Hmod  # noqa: E402
from test_bench import manifest as Mmod         # noqa: E402
from test_bench.scoring import registry         # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "i7"
WINDOWS = [8, 20, "all"]
# Implied-focal camera X centers (ft) from X1 (f_opt: cam0=362.22 px, cam1=446.14 px)
CAM_CX_FT = {"camera0": 10.483, "camera1": 26.090}


def jump_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def cam_of(clip_id: str) -> str:
    return "camera0" if clip_id.endswith("_camera0") else "camera1"


def summarize_vals(vals: list[float], total_n: int) -> dict:
    if not vals:
        return {"n_ok": 0, "n_total": int(total_n), "mean": None, "median": None,
                "le_3": 0, "le_6": 0, "le_12": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "n_ok": int(len(arr)),
        "n_total": int(total_n),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "le_3": int((arr <= 3.0).sum()),
        "le_6": int((arr <= 6.0).sum()),
        "le_12": int((arr <= 12.0).sum()),
    }


def _cross_at_y(H: np.ndarray, coeffs: dict, yc: float) -> float | None:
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


def cone_sigma_in(H: np.ndarray, pts: list[list[float]], coeffs: dict, yc: float) -> float | None:
    n = len(pts)
    if n <= 3:
        return None
    arr = np.asarray(pts, dtype=float)
    xs, ys = arr[:, 0], arr[:, 1]
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    resid = a * xs * xs + b * xs + c - ys
    s2 = float(np.sum(resid * resid)) / float(n - 3)
    m, s = float(xs.mean()), float(xs.std())
    if s < 1e-6:
        return None
    u = (xs - m) / s
    U = np.column_stack([u * u, u, np.ones(n, dtype=float)])
    utu = U.T @ U
    if np.linalg.cond(utu) > 1e10:
        return None
    cov_u = s2 * np.linalg.inv(utu)
    p_vec = [a * s * s, (2.0 * a * m + b) * s, a * m * m + b * m + c]

    def _to_abc(pv: list[float]) -> dict:
        q2, q1, q0 = pv
        return {"a": q2 / (s * s), "b": q1 / s - 2.0 * q2 * m / (s * s),
                "c": q0 - q1 * m / s + q2 * m * m / (s * s)}

    grad = np.zeros(3, dtype=float)
    for j in range(3):
        eps = max(1e-4, abs(p_vec[j]) * 1e-4)
        pv_p, pv_m = list(p_vec), list(p_vec)
        pv_p[j] += eps
        pv_m[j] -= eps
        dp, dm = _cross_at_y(H, _to_abc(pv_p), yc), _cross_at_y(H, _to_abc(pv_m), yc)
        if dp is None or dm is None:
            return None
        grad[j] = (dp - dm) / (2.0 * eps)
    return math.sqrt(max(0.0, float(grad @ cov_u @ grad)))


def build_data():
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    ctl_csv = {(r["clip"], r["n_points"]): r
               for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))}
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    H_mats = {cam: np.array(doc["homography"], dtype=float) for cam, doc in planes.items()}
    jumps: dict[str, dict[str, dict[str, dict[str, dict]]]] = {}
    for sel in ("flight_run_drop", "last_n"):
        jumps[sel] = {str(w): {} for w in WINDOWS}

    max_diff_res = max_diff_csv = 0.0
    status_mismatch = 0
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        jid, cam = jump_of(cid), cam_of(cid)
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        pts_acc = [{"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
                    "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
                   for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None]
        w_h = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        gt_in, judge_in = float(row["gt"]["gt_in"]), float(row["gt"]["judge_in"])
        stored_by_w = {str(r["n_points"]): r["score"] for r in row["runs"]}
        for sel in ("flight_run_drop", "last_n"):
            for w in WINDOWS:
                wk = str(w)
                out = registry.run("traj_1_2", pts_acc, planes[cam],
                                   {"selection": sel, "n_points": w, "frame_size": w_h})
                if sel == "last_n":
                    st = stored_by_w[wk]
                    if out["status"] != st["status"] or out["status"] != ctl_csv[(cid, wk)]["status"]:
                        status_mismatch += 1
                    if out["status"] == "ok":
                        max_diff_res = max(max_diff_res, abs(float(out["distance_in"]) - float(st["distance_in"])))
                        max_diff_csv = max(max_diff_csv, abs(abs(float(out["distance_in"]) - gt_in) - float(ctl_csv[(cid, wk)]["base_in"])))
                fit = out.get("fit") or {}
                ok = out["status"] == "ok"
                spx = fit.get("selected_px") or []
                xs = [float(p[0]) for p in spx]
                n_used = int(fit["n_points_used"]) if fit.get("n_points_used") is not None else 0
                rms = float(fit["rms_px"]) if ok else None
                dof_rms = rms * math.sqrt(n_used / (n_used - 3)) if (rms is not None and n_used > 3) else rms
                cone = cone_sigma_in(H_mats[cam], spx, fit["coeffs"], float(fit["centerline_yc_ft"])) if ok else None
                jumps[sel][wk].setdefault(jid, {})[cam] = {
                    "clip_id": cid, "cam": cam, "jump_id": jid, "status": out["status"], "ok": ok,
                    "distance_in": float(out["distance_in"]) if ok else None,
                    "gt_in": gt_in, "judge_in": judge_in,
                    "rms_px": rms, "dof_rms_px": dof_rms, "cone_sigma_in": cone,
                    "n_used": n_used, "x_span_px": (max(xs) - min(xs)) if len(xs) >= 2 else 0.0,
                }
    return jumps, {
        "max_diff_results_in": max_diff_res, "max_diff_e5_ctl_in": max_diff_csv,
        "status_mismatches": status_mismatch}


RULES = [
    "camera0_only", "camera1_only", "prefer_cam0", "prefer_cam1", "naive_avg",
    "min_rms", "min_dof_rms", "min_cone_sigma", "max_n_used", "max_x_span",
    "closest_cx", "handoff_16ft", "handoff_18ft", "handoff_20ft", "handoff_22ft",
    "oracle_best_judge", "oracle_best_gt_own",
]


def _pick_view(jdict: dict[str, dict], rule: str) -> dict | None:
    c0 = jdict.get("camera0")
    c1 = jdict.get("camera1")
    ok0 = bool(c0 and c0["ok"])
    ok1 = bool(c1 and c1["ok"])
    gt_cam0_ref = c0["gt_in"] if c0 else c1["gt_in"]
    judge_ref = (c0 or c1)["judge_in"]

    if rule == "camera0_only":
        if not ok0:
            return None
        return {"d": c0["distance_in"], "gt_own": c0["gt_in"], "gt_cam0_ref": gt_cam0_ref,
                "judge": judge_ref, "picked": "camera0"}
    if rule == "camera1_only":
        if not ok1:
            return None
        return {"d": c1["distance_in"], "gt_own": c1["gt_in"], "gt_cam0_ref": gt_cam0_ref,
                "judge": judge_ref, "picked": "camera1"}
    if not ok0 and not ok1:
        return None
    if ok0 and not ok1:
        return {"d": c0["distance_in"], "gt_own": c0["gt_in"], "gt_cam0_ref": gt_cam0_ref,
                "judge": judge_ref, "picked": "camera0"}
    if ok1 and not ok0:
        return {"d": c1["distance_in"], "gt_own": c1["gt_in"], "gt_cam0_ref": gt_cam0_ref,
                "judge": judge_ref, "picked": "camera1"}

    # Both ok
    if rule == "prefer_cam0":
        w = c0
    elif rule == "prefer_cam1":
        w = c1
    elif rule == "naive_avg":
        return {"d": 0.5 * (c0["distance_in"] + c1["distance_in"]), "gt_own": c0["gt_in"],
                "gt_cam0_ref": gt_cam0_ref, "judge": judge_ref, "picked": "avg"}
    elif rule == "min_rms":
        w = c0 if c0["rms_px"] <= c1["rms_px"] else c1
    elif rule == "min_dof_rms":
        w = c0 if c0["dof_rms_px"] <= c1["dof_rms_px"] else c1
    elif rule == "min_cone_sigma":
        s0 = c0["cone_sigma_in"] if c0["cone_sigma_in"] is not None else 1e9
        s1 = c1["cone_sigma_in"] if c1["cone_sigma_in"] is not None else 1e9
        w = c0 if s0 <= s1 else c1
    elif rule == "max_n_used":
        w = c0 if (c0["n_used"], -c0["rms_px"]) >= (c1["n_used"], -c1["rms_px"]) else c1
    elif rule == "max_x_span":
        w = c0 if c0["x_span_px"] >= c1["x_span_px"] else c1
    elif rule == "closest_cx":
        d0_err = abs(c0["distance_in"] / 12.0 - CAM_CX_FT["camera0"])
        d1_err = abs(c1["distance_in"] / 12.0 - CAM_CX_FT["camera1"])
        w = c0 if d0_err <= d1_err else c1
    elif rule.startswith("handoff_"):
        thr_in = float(rule.split("_")[1].replace("ft", "")) * 12.0
        w = c1 if c0["distance_in"] >= thr_in else c0
    elif rule == "oracle_best_judge":
        w = c0 if abs(c0["distance_in"] - judge_ref) <= abs(c1["distance_in"] - judge_ref) else c1
    elif rule == "oracle_best_gt_own":
        w = c0 if abs(c0["distance_in"] - c0["gt_in"]) <= abs(c1["distance_in"] - c1["gt_in"]) else c1
    else:
        raise ValueError(rule)
    return {"d": w["distance_in"], "gt_own": w["gt_in"], "gt_cam0_ref": gt_cam0_ref,
            "judge": judge_ref, "picked": w["cam"]}


def paired_gate(arm_picks: dict[str, dict | None], ref_picks: dict[str, dict | None],
                err_key: str, best_le5_jumps: set[str]) -> dict:
    stable, died, new = [], [], []
    for jid in sorted(arm_picks):
        a, r = arm_picks[jid], ref_picks[jid]
        if a is not None and r is not None:
            ea = abs(a["d"] - a[err_key])
            er = abs(r["d"] - r[err_key])
            stable.append((jid, er, ea))
        elif r is not None and a is None:
            died.append({"jump_id": jid, "ref_err": abs(r["d"] - r[err_key])})
        elif r is None and a is not None:
            new.append({"jump_id": jid, "arm_err": abs(a["d"] - a[err_key]), "picked": a["picked"]})
    diffs = [b - a for _, a, b in stable]
    n = len(diffs)
    mean_d = sum(diffs) / n if n else None
    rng = random.Random(20261126)
    ci_b, p_lt0 = None, None
    if n:
        draws = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(4000))
        ci_b = [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]]
        p_lt0 = sum(1 for x in draws if x < 0.0) / len(draws)
    lost_le5 = [jid for jid in sorted(best_le5_jumps) if arm_picks[jid] is None]
    return {
        "n_stable": n, "delta": mean_d, "ci95_jump_boot": ci_b, "p_jump_lt0": p_lt0,
        "n_changed": sum(1 for _, a, b in stable if abs(b - a) > 1e-12),
        "died": died, "new": new, "lost_best_le5": lost_le5,
    }


def cross_view_stats(jmap: dict[str, dict[str, dict]]) -> dict:
    both_ok = [j for j, d in sorted(jmap.items()) if d.get("camera0", {}).get("ok") and d.get("camera1", {}).get("ok")]
    only0_ok = [j for j, d in sorted(jmap.items()) if d.get("camera0", {}).get("ok") and not d.get("camera1", {}).get("ok")]
    only1_ok = [j for j, d in sorted(jmap.items()) if d.get("camera1", {}).get("ok") and not d.get("camera0", {}).get("ok")]
    none_ok = [j for j, d in sorted(jmap.items()) if not d.get("camera0", {}).get("ok") and not d.get("camera1", {}).get("ok")]
    d0 = np.array([jmap[j]["camera0"]["distance_in"] for j in both_ok], dtype=float)
    d1 = np.array([jmap[j]["camera1"]["distance_in"] for j in both_ok], dtype=float)
    g0 = np.array([jmap[j]["camera0"]["gt_in"] for j in both_ok], dtype=float)
    g1 = np.array([jmap[j]["camera1"]["gt_in"] for j in both_ok], dtype=float)
    jg = np.array([jmap[j]["camera0"]["judge_in"] for j in both_ok], dtype=float)
    dis = np.abs(d1 - d0)
    signed = d1 - d0
    avg = 0.5 * (d0 + d1)
    return {
        "n_jumps": len(jmap), "n_both_ok": len(both_ok), "n_only0_ok": len(only0_ok),
        "n_only1_ok": len(only1_ok), "n_none_ok": len(none_ok),
        "only1_ok_jumps": only1_ok, "none_ok_jumps": none_ok,
        "disagreement_abs_in": {
            "median": float(np.median(dis)), "mean": float(dis.mean()),
            "p90": float(np.percentile(dis, 90)), "max": float(dis.max()),
            "le_6": int((dis <= 6.0).sum()), "le_12": int((dis <= 12.0).sum()),
        },
        "signed_d1_minus_d0_mean": float(signed.mean()),
        "signed_biases_both_ok": {
            "cam0_minus_gt0": float((d0 - g0).mean()), "cam0_minus_judge": float((d0 - jg).mean()),
            "cam1_minus_gt1": float((d1 - g1).mean()), "cam1_minus_judge": float((d1 - jg).mean()),
            "avg_minus_gt0": float((avg - g0).mean()), "avg_minus_judge": float((avg - jg).mean()),
            "gt0_minus_judge": float((g0 - jg).mean()), "gt1_minus_judge": float((g1 - jg).mean()),
        },
        "corr_disagreement": {
            "vs_abs_cam0_gt0": float(np.corrcoef(dis, np.abs(d0 - g0))[0, 1]),
            "vs_abs_cam0_judge": float(np.corrcoef(dis, np.abs(d0 - jg))[0, 1]),
            "vs_abs_avg_judge": float(np.corrcoef(dis, np.abs(avg - jg))[0, 1]),
        },
    }


def eval_rule(jmap: dict[str, dict[str, dict]], rule: str, both_jumps: list[str]) -> tuple[dict, dict]:
    picks = {jid: _pick_view(jmap[jid], rule) for jid in sorted(jmap)}
    ok_picks = [p for p in picks.values() if p is not None]
    both_picks = [picks[j] for j in both_jumps if picks[j] is not None]
    n_tot = len(jmap)
    return picks, {
        "n_ok": len(ok_picks), "n_total": n_tot,
        "picked_counts": {k: sum(1 for p in ok_picks if p["picked"] == k) for k in ("camera0", "camera1", "avg")},
        "all_vs_judge": summarize_vals([abs(p["d"] - p["judge"]) for p in ok_picks], n_tot),
        "all_vs_gt_own": summarize_vals([abs(p["d"] - p["gt_own"]) for p in ok_picks], n_tot),
        "all_vs_gt_cam0_ref": summarize_vals([abs(p["d"] - p["gt_cam0_ref"]) for p in ok_picks], n_tot),
        "both_vs_judge": summarize_vals([abs(p["d"] - p["judge"]) for p in both_picks], len(both_jumps)),
        "both_vs_gt_own": summarize_vals([abs(p["d"] - p["gt_own"]) for p in both_picks], len(both_jumps)),
        "both_vs_gt_cam0_ref": summarize_vals([abs(p["d"] - p["gt_cam0_ref"]) for p in both_picks], len(both_jumps)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jumps, verify = build_data()
    out_doc = {
        "item": "I7",
        "verification": verify,
        "note_on_I2": "X1 killed I2 (camera1 f=446.3 px re-solve moved distance by -0.013 in mean, max 0.231 in), so post-I2 cross-view disagreement remains >19 in.",
        "configs": {},
    }
    for sel in ("flight_run_drop", "last_n"):
        out_doc["configs"][sel] = {}
        for w in WINDOWS:
            wk = str(w)
            jmap = jumps[sel][wk]
            cv_stats = cross_view_stats(jmap)
            both_jumps = [j for j, d in sorted(jmap.items()) if d.get("camera0", {}).get("ok") and d.get("camera1", {}).get("ok")]
            best_le5_gt0 = {j for j, d in jmap.items() if d.get("camera0", {}).get("ok") and abs(d["camera0"]["distance_in"] - d["camera0"]["gt_in"]) <= 5.0}
            best_le5_jg = {j for j, d in jmap.items() if d.get("camera0", {}).get("ok") and abs(d["camera0"]["distance_in"] - d["camera0"]["judge_in"]) <= 5.0}
            rule_picks = {}
            rule_res = {}
            for r in RULES:
                picks, summ = eval_rule(jmap, r, both_jumps)
                rule_picks[r] = picks
                rule_res[r] = summ
            for r in RULES:
                rule_res[r]["gate_vs_cam0_only_gt_own"] = paired_gate(rule_picks[r], rule_picks["camera0_only"], "gt_own", best_le5_gt0)
                rule_res[r]["gate_vs_cam0_only_judge"] = paired_gate(rule_picks[r], rule_picks["camera0_only"], "judge", best_le5_jg)
                rule_res[r]["gate_vs_prefer_cam0_gt_own"] = paired_gate(rule_picks[r], rule_picks["prefer_cam0"], "gt_own", best_le5_gt0)
                rule_res[r]["gate_vs_prefer_cam0_gt_cam0_ref"] = paired_gate(rule_picks[r], rule_picks["prefer_cam0"], "gt_cam0_ref", best_le5_gt0)
                rule_res[r]["gate_vs_prefer_cam0_judge"] = paired_gate(rule_picks[r], rule_picks["prefer_cam0"], "judge", best_le5_jg)
            out_doc["configs"][sel][wk] = {"cross_view": cv_stats, "rules": rule_res}
    (OUT_DIR / "metrics.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print("verify:", verify)
    for sel in ("flight_run_drop", "last_n"):
        for wk in ("20", "all", "8"):
            cfg = out_doc["configs"][sel][wk]
            cv = cfg["cross_view"]
            print(f"\n=== {sel} n={wk} | both={cv['n_both_ok']} only0={cv['n_only0_ok']} only1={cv['n_only1_ok']} none={cv['n_none_ok']} | dis med={cv['disagreement_abs_in']['median']:.2f} ===")
            for r in ("camera0_only", "camera1_only", "prefer_cam0", "naive_avg", "min_rms", "min_cone_sigma", "max_n_used", "closest_cx", "handoff_18ft", "handoff_20ft", "oracle_best_judge"):
                rr = cfg["rules"][r]
                g_p0 = rr["gate_vs_prefer_cam0_gt_cam0_ref"]
                g_jg = rr["gate_vs_prefer_cam0_judge"]
                print(f"  {r:17s} ok={rr['n_ok']:2d} | all: jg={rr['all_vs_judge']['mean']:5.2f}(<=6:{rr['all_vs_judge']['le_6']:2d}) gt_own={rr['all_vs_gt_own']['mean']:5.2f}(<=6:{rr['all_vs_gt_own']['le_6']:2d}) gt0ref={rr['all_vs_gt_cam0_ref']['mean']:5.2f} | vs_p0 d_gt0={g_p0['delta'] or 0:+5.2f} d_jg={g_jg['delta'] or 0:+5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
