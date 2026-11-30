"""I4 — deterministic window policy vs answer-key best-of-6.

Evaluates fixed and adaptive deterministic window policies over the 83-clip /
45-jump suite under both `last_n` and `flight_run_drop`, verifies `_cap`
saturation and baseline reproduction, reports M1/M2/M3 (vs gt_in and judge_in),
computes §4.2/§4.3/§4.4 gates with jump-clustered bootstrap CIs, and runs a
jump-grouped 2-fold and 5-fold cross-validation split.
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

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "i4"
WINDOWS = [4, 6, 8, 12, 20, "all"]


def jump_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def cam_of(clip_id: str) -> str:
    return "camera0" if clip_id.endswith("_camera0") else "camera1"


def summarize_vals(vals: list[float], total_n: int) -> dict:
    if not vals:
        return {"n_ok": 0, "n_total": total_n, "mean": None, "median": None,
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


def paired_gate(arm_cells: dict[str, dict], ref_cells: dict[str, dict],
                clips: list[str], best_le5_clips: set[str],
                err_key: str = "abs_gt") -> dict:
    stable, died, new = [], [], []
    for cid in clips:
        a, r = arm_cells[cid], ref_cells[cid]
        a_ok = a["status"] == "ok" and a[err_key] is not None
        r_ok = r["status"] == "ok" and r[err_key] is not None
        if a_ok and r_ok:
            stable.append((cid, float(r[err_key]), float(a[err_key])))
        elif r_ok and not a_ok:
            died.append({"clip_id": cid, "ref_err": float(r[err_key]), "status": a["status"]})
        elif not r_ok and a_ok:
            new.append({"clip_id": cid, "arm_err": float(a[err_key])})

    diffs = [b - a for _, a, b in stable]
    n = len(diffs)
    mean_d = sum(diffs) / n if n else None
    sd = math.sqrt(sum((x - mean_d) ** 2 for x in diffs) / (n - 1)) if n > 1 else None
    sem = sd / math.sqrt(n) if (sd is not None and n) else None
    ci_a = [mean_d - 1.96 * sem, mean_d + 1.96 * sem] if sem is not None else None

    by_clip = {cid: [b - a] for cid, a, b in stable}
    by_jump: dict[str, list[float]] = {}
    for cid, a, b in stable:
        by_jump.setdefault(jump_of(cid), []).append(b - a)
    rng = random.Random(20261126)
    def _boot(groups: dict[str, list[float]]) -> tuple[list[float] | None, float | None]:
        keys = sorted(groups)
        if not keys:
            return None, None
        draws = []
        for _ in range(4000):
            pick = [rng.choice(keys) for _ in keys]
            vals = [v for k in pick for v in groups[k]]
            draws.append(sum(vals) / len(vals))
        draws.sort()
        return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]], sum(1 for x in draws if x < 0) / len(draws)
    ci_c, p_c = _boot(by_clip)
    ci_j, p_j = _boot(by_jump)
    lost_le5 = [cid for cid in sorted(best_le5_clips) if arm_cells[cid]["status"] != "ok"]
    return {
        "n_stable": n,
        "ref_mean": sum(a for _, a, _ in stable) / n if n else None,
        "arm_mean": sum(b for _, _, b in stable) / n if n else None,
        "delta": mean_d, "sd": sd, "sem": sem,
        "ci95_analytic": ci_a,
        "ci95_clip_boot": ci_c, "p_clip_lt0": p_c,
        "ci95_jump_boot": ci_j, "p_jump_lt0": p_j, "n_jumps_boot": len(by_jump),
        "died": died, "new": new, "lost_best_le5": lost_le5,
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
    table: dict[str, dict[str, dict[str, dict]]] = {"last_n": {}, "flight_run_drop": {}}
    n_accepted: dict[str, int] = {}
    max_diff_res = max_diff_csv = 0.0
    status_mismatch = 0
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        cam = cam_of(cid)
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        pts_acc = [{"frame": int(rc["frame"]), "x": float(rc["tailset"][0]),
                    "y": float(rc["tailset"][1]), "kp_conf": float(rc["tailset"][2])}
                   for rc in recs if rc.get("accepted", True) and rc.get("tailset") is not None]
        n_accepted[cid] = len(pts_acc)
        w_h = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        gt_in, judge_in = float(row["gt"]["gt_in"]), float(row["gt"]["judge_in"])
        stored_by_w = {str(r["n_points"]): r["score"] for r in row["runs"]}
        for sel in ("last_n", "flight_run_drop"):
            table[sel][cid] = {}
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
                d_in = float(out["distance_in"]) if out["status"] == "ok" else None
                rms = float(fit["rms_px"]) if out["status"] == "ok" else None
                n_used = int(fit["n_points_used"]) if fit.get("n_points_used") is not None else 0
                dof_rms = rms * math.sqrt(n_used / (n_used - 3)) if (rms is not None and n_used > 3) else None
                cone = cone_sigma_in(H_mats[cam], fit["selected_px"], fit["coeffs"], float(fit["centerline_yc_ft"])) if out["status"] == "ok" else None
                table[sel][cid][wk] = {
                    "clip_id": cid, "cam": cam, "jump_id": jump_of(cid), "window": wk,
                    "status": out["status"], "distance_in": d_in,
                    "gt_in": gt_in, "judge_in": judge_in,
                    "abs_gt": abs(d_in - gt_in) if d_in is not None else None,
                    "abs_judge": abs(d_in - judge_in) if d_in is not None else None,
                    "rms_px": rms, "dof_rms_px": dof_rms, "cone_sigma_in": cone,
                    "n_used": n_used, "selected_frames": fit.get("selected_frames") or [],
                }
    return res_doc["rows"], table, n_accepted, {
        "max_diff_results_in": max_diff_res, "max_diff_e5_ctl_in": max_diff_csv,
        "status_mismatches": status_mismatch}


POLICIES = [
    "fixed_4", "fixed_6", "fixed_8", "fixed_12", "fixed_20", "fixed_all",
    "fallback_all_20", "fallback_20_all", "fallback_12_20", "fallback_8_12",
    "min_rms", "min_rms_ge8", "min_dof_rms", "min_cone_sigma",
    "consensus_median", "stable_pair_hi",
]


def _fail_cell(by_w: dict[str, dict], pref: str = "all") -> dict:
    return dict(by_w[pref])


def pick_cell(by_w: dict[str, dict], policy: str) -> dict:
    order_pref = ["all", "20", "12", "8", "6", "4"]
    if policy.startswith("fixed_"):
        w = policy.split("_", 1)[1]
        return dict(by_w[w])

    orders = {
        "fallback_all_20": ["all", "20", "12", "8", "6", "4"],
        "fallback_20_all": ["20", "all", "12", "8", "6", "4"],
        "fallback_12_20": ["12", "20", "all", "8", "6", "4"],
        "fallback_8_12": ["8", "12", "20", "all", "6", "4"],
    }
    if policy in orders:
        for w in orders[policy]:
            if by_w[w]["status"] == "ok":
                return dict(by_w[w])
        return _fail_cell(by_w, orders[policy][0])

    ok_cells = [by_w[w] for w in order_pref if by_w[w]["status"] == "ok"]
    if not ok_cells:
        return _fail_cell(by_w, "all")

    if policy == "min_rms":
        return dict(min(ok_cells, key=lambda c: (c["rms_px"], -order_pref.index(c["window"]) * -1)))
    if policy == "min_rms_ge8":
        pool = [c for c in ok_cells if c["n_used"] >= 8] or ok_cells
        return dict(min(pool, key=lambda c: c["rms_px"]))
    if policy == "min_dof_rms":
        pool = [c for c in ok_cells if c["dof_rms_px"] is not None]
        return dict(min(pool, key=lambda c: c["dof_rms_px"])) if pool else dict(ok_cells[0])
    if policy == "min_cone_sigma":
        pool = [c for c in ok_cells if c["cone_sigma_in"] is not None]
        if pool:
            return dict(min(pool, key=lambda c: c["cone_sigma_in"]))
        for w in ["20", "all", "12", "8", "6", "4"]:
            if by_w[w]["status"] == "ok":
                return dict(by_w[w])
    if policy == "consensus_median":
        med_d = float(np.median([c["distance_in"] for c in ok_cells]))
        return dict(min(ok_cells, key=lambda c: abs(c["distance_in"] - med_d)))
    if policy == "stable_pair_hi":
        # Deduplicate identical windows (due to _cap), pick closest pair, take larger n
        uniq = []
        seen = set()
        for w in ["4", "6", "8", "12", "20", "all"]:
            c = by_w[w]
            if c["status"] == "ok":
                key = tuple(c["selected_frames"])
                if key not in seen:
                    seen.add(key)
                    uniq.append(c)
        if len(uniq) <= 1:
            return dict(ok_cells[0])
        best_pair = None
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                diff = abs(uniq[j]["distance_in"] - uniq[i]["distance_in"])
                cand = (diff, -j, uniq[j])
                if best_pair is None or cand < best_pair:
                    best_pair = cand
        return dict(best_pair[2])
    raise ValueError(policy)


def eval_policy(sel_table: dict[str, dict[str, dict]], clips: list[str], policy: str) -> dict:
    chosen = {cid: pick_cell(sel_table[cid], policy) for cid in clips}
    gt_errs = [c["abs_gt"] for c in chosen.values() if c["status"] == "ok"]
    jg_errs = [c["abs_judge"] for c in chosen.values() if c["status"] == "ok"]
    by_jump: dict[str, list[dict]] = {}
    for c in chosen.values():
        by_jump.setdefault(c["jump_id"], []).append(c)
    cam0_pref_gt, cam0_pref_jg, jmean_gt, joracle_gt = [], [], [], []
    for jid, cs in sorted(by_jump.items()):
        oks = [c for c in cs if c["status"] == "ok"]
        if not oks:
            continue
        c0 = [c for c in oks if c["cam"] == "camera0"]
        pick = c0[0] if c0 else oks[0]
        cam0_pref_gt.append(pick["abs_gt"])
        cam0_pref_jg.append(pick["abs_judge"])
        mean_d = sum(c["distance_in"] for c in oks) / len(oks)
        jmean_gt.append(abs(mean_d - oks[0]["gt_in"]))
        joracle_gt.append(min(c["abs_gt"] for c in oks))
    return {
        "chosen": chosen,
        "clip_vs_gt": summarize_vals(gt_errs, len(clips)),
        "clip_vs_judge": summarize_vals(jg_errs, len(clips)),
        "jump_cam0_pref_gt": summarize_vals(cam0_pref_gt, len(by_jump)),
        "jump_cam0_pref_judge": summarize_vals(cam0_pref_jg, len(by_jump)),
        "jump_mean_gt": summarize_vals(jmean_gt, len(by_jump)),
        "jump_oracle_cam_gt": summarize_vals(joracle_gt, len(by_jump)),
        "window_counts": {w: sum(1 for c in chosen.values() if c["status"] == "ok" and c["window"] == w)
                          for w in ["4", "6", "8", "12", "20", "all"]},
    }


def compute_m1_m2_m3(sel_table: dict[str, dict[str, dict]], clips: list[str]) -> dict:
    all_cells = [sel_table[cid][str(w)] for cid in clips for w in WINDOWS]
    ok_cells = [c for c in all_cells if c["status"] == "ok"]
    m1_gt = summarize_vals([c["abs_gt"] for c in ok_cells], len(all_cells))
    m1_jg = summarize_vals([c["abs_judge"] for c in ok_cells], len(all_cells))
    m2_gt_vals, m2_jg_vals, m2_oracle_jg_from_gt = [], [], []
    by_jump: dict[str, list[dict]] = {}
    for cid in clips:
        oks = [sel_table[cid][str(w)] for w in WINDOWS if sel_table[cid][str(w)]["status"] == "ok"]
        for c in oks:
            by_jump.setdefault(c["jump_id"], []).append(c)
        if oks:
            best_gt = min(oks, key=lambda c: c["abs_gt"])
            best_jg = min(oks, key=lambda c: c["abs_judge"])
            m2_gt_vals.append(best_gt["abs_gt"])
            m2_jg_vals.append(best_jg["abs_judge"])
            m2_oracle_jg_from_gt.append(best_gt["abs_judge"])
    m3_gt_vals, m3_jg_vals = [], []
    jumps = sorted({jump_of(cid) for cid in clips})
    for jid in jumps:
        oks = by_jump.get(jid, [])
        if oks:
            m3_gt_vals.append(min(c["abs_gt"] for c in oks))
            m3_jg_vals.append(min(c["abs_judge"] for c in oks))
    return {
        "M1_cell_gt": m1_gt, "M1_cell_judge": m1_jg,
        "M2_clip_best_of_6_gt": summarize_vals(m2_gt_vals, len(clips)),
        "M2_clip_best_of_6_judge": summarize_vals(m2_jg_vals, len(clips)),
        "M2_gt_selected_scored_on_judge": summarize_vals(m2_oracle_jg_from_gt, len(clips)),
        "M3_jump_best_of_12_gt": summarize_vals(m3_gt_vals, len(jumps)),
        "M3_jump_best_of_12_judge": summarize_vals(m3_jg_vals, len(jumps)),
    }


def make_jump_folds(clips: list[str], n_folds: int) -> list[list[str]]:
    by_jump: dict[str, list[str]] = {}
    for cid in clips:
        by_jump.setdefault(jump_of(cid), []).append(cid)
    two_cam = sorted([j for j, cs in by_jump.items() if len(cs) == 2])
    one_cam = sorted([j for j, cs in by_jump.items() if len(cs) == 1])
    ordered_jumps = two_cam + one_cam
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for idx, jid in enumerate(ordered_jumps):
        folds[idx % n_folds].extend(sorted(by_jump[jid]))
    return folds


def run_jump_cv(sel_table: dict[str, dict[str, dict]], clips: list[str], n_folds: int) -> dict:
    folds = make_jump_folds(clips, n_folds)
    fold_reports = []
    oos_selected = {}
    candidate_policies = [p for p in POLICIES if p not in ("fixed_4", "fixed_6")]
    for fi, test_clips in enumerate(folds):
        train_clips = [c for c in clips if c not in set(test_clips)]
        # Select policy on train jumps minimizing mean |d-gt| among policies with n_ok >= fixed_all n_ok
        all_ok_train = eval_policy(sel_table, train_clips, "fixed_all")["clip_vs_gt"]["n_ok"]
        best_pol = None
        for pol in candidate_policies:
            ev = eval_policy(sel_table, train_clips, pol)["clip_vs_gt"]
            if ev["n_ok"] >= all_ok_train:
                cand = (ev["mean"], -ev["n_ok"], pol)
                if best_pol is None or cand < best_pol:
                    best_pol = cand
        picked = best_pol[2]
        ev_train = eval_policy(sel_table, train_clips, picked)
        ev_test = eval_policy(sel_table, test_clips, picked)
        for cid, cell in ev_test["chosen"].items():
            oos_selected[cid] = cell
        fold_reports.append({
            "fold": fi,
            "n_train_clips": len(train_clips),
            "n_test_clips": len(test_clips),
            "n_train_jumps": len({jump_of(c) for c in train_clips}),
            "n_test_jumps": len({jump_of(c) for c in test_clips}),
            "selected_policy_on_train": picked,
            "train_clip_gt": ev_train["clip_vs_gt"],
            "test_clip_gt": ev_test["clip_vs_gt"],
            "test_fixed_all_gt": eval_policy(sel_table, test_clips, "fixed_all")["clip_vs_gt"],
            "test_fixed_20_gt": eval_policy(sel_table, test_clips, "fixed_20")["clip_vs_gt"],
        })
    oos_errs = [c["abs_gt"] for c in oos_selected.values() if c["status"] == "ok"]
    oos_jg = [c["abs_judge"] for c in oos_selected.values() if c["status"] == "ok"]
    return {
        "n_folds": n_folds,
        "folds": fold_reports,
        "oos_chosen": oos_selected,
        "oos_clip_vs_gt": summarize_vals(oos_errs, len(clips)),
        "oos_clip_vs_judge": summarize_vals(oos_jg, len(clips)),
    }


def saturation_stats(table_ln: dict[str, dict[str, dict]], n_accepted: dict[str, int], clips: list[str]) -> dict:
    def _eq(c1: dict, c2: dict) -> bool:
        if c1["status"] != c2["status"]:
            return False
        if c1["status"] == "ok":
            return abs(c1["distance_in"] - c2["distance_in"]) < 1e-12
        return True
    return {
        "n_clips": len(clips),
        "accepted_lt_4": sum(1 for c in clips if n_accepted[c] < 4),
        "accepted_lt_8": sum(1 for c in clips if n_accepted[c] < 8),
        "accepted_lt_12": sum(1 for c in clips if n_accepted[c] < 12),
        "accepted_lt_20": sum(1 for c in clips if n_accepted[c] < 20),
        "accepted_ge_20": sum(1 for c in clips if n_accepted[c] >= 20),
        "accepted_median": float(np.median([n_accepted[c] for c in clips])),
        "accepted_min": int(min(n_accepted[c] for c in clips)),
        "accepted_max": int(max(n_accepted[c] for c in clips)),
        "identical_12_20_all": sum(1 for c in clips if _eq(table_ln[c]["12"], table_ln[c]["20"]) and _eq(table_ln[c]["20"], table_ln[c]["all"])),
        "identical_20_all": sum(1 for c in clips if _eq(table_ln[c]["20"], table_ln[c]["all"])),
        "identical_8_12_20_all": sum(1 for c in clips if _eq(table_ln[c]["8"], table_ln[c]["12"]) and _eq(table_ln[c]["12"], table_ln[c]["20"]) and _eq(table_ln[c]["20"], table_ln[c]["all"])),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, table, n_accepted, verify = build_data()
    clips = sorted({r["clip_id"] for r in rows})
    sat = saturation_stats(table["last_n"], n_accepted, clips)
    folds2 = make_jump_folds(clips, 2)

    out_doc = {
        "item": "I4",
        "verification": verify,
        "saturation": sat,
        "jump_split_2fold": {
            "fold_0_clips": len(folds2[0]), "fold_0_jumps": len({jump_of(c) for c in folds2[0]}),
            "fold_1_clips": len(folds2[1]), "fold_1_jumps": len({jump_of(c) for c in folds2[1]}),
        },
        "selectors": {},
    }
    for sel in ("last_n", "flight_run_drop"):
        sel_t = table[sel]
        m_summary = compute_m1_m2_m3(sel_t, clips)
        best_le5 = {cid for cid in clips
                    if any(sel_t[cid][str(w)]["status"] == "ok" and sel_t[cid][str(w)]["abs_gt"] <= 5.0 for w in WINDOWS)}
        pol_res = {}
        evals = {p: eval_policy(sel_t, clips, p) for p in POLICIES}
        for p in POLICIES:
            ev = evals[p]
            pol_res[p] = {
                "clip_vs_gt": ev["clip_vs_gt"],
                "clip_vs_judge": ev["clip_vs_judge"],
                "jump_cam0_pref_gt": ev["jump_cam0_pref_gt"],
                "jump_cam0_pref_judge": ev["jump_cam0_pref_judge"],
                "jump_mean_gt": ev["jump_mean_gt"],
                "jump_oracle_cam_gt": ev["jump_oracle_cam_gt"],
                "window_counts": ev["window_counts"],
                "fold0_clip_gt": eval_policy(sel_t, folds2[0], p)["clip_vs_gt"],
                "fold1_clip_gt": eval_policy(sel_t, folds2[1], p)["clip_vs_gt"],
                "gate_vs_fixed_all": paired_gate(ev["chosen"], evals["fixed_all"]["chosen"], clips, best_le5),
                "gate_vs_fixed_20": paired_gate(ev["chosen"], evals["fixed_20"]["chosen"], clips, best_le5),
                "gate_vs_fixed_8": paired_gate(ev["chosen"], evals["fixed_8"]["chosen"], clips, best_le5),
            }
        cv2 = run_jump_cv(sel_t, clips, 2)
        cv5 = run_jump_cv(sel_t, clips, 5)
        oos2_gate_all = paired_gate(cv2["oos_chosen"], evals["fixed_all"]["chosen"], clips, best_le5)
        oos5_gate_all = paired_gate(cv5["oos_chosen"], evals["fixed_all"]["chosen"], clips, best_le5)
        cv2.pop("oos_chosen")
        cv5.pop("oos_chosen")
        cv2["oos_gate_vs_fixed_all"] = oos2_gate_all
        cv5["oos_gate_vs_fixed_all"] = oos5_gate_all
        out_doc["selectors"][sel] = {
            "metrics_M1_M2_M3": m_summary,
            "n_best_le5_clips": len(best_le5),
            "policies": pol_res,
            "cv_2fold_jump": cv2,
            "cv_5fold_jump": cv5,
        }
    (OUT_DIR / "metrics.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print("verify:", verify)
    print("sat:", sat)
    for sel in ("last_n", "flight_run_drop"):
        print(f"\n=== {sel} ===")
        ms = out_doc["selectors"][sel]["metrics_M1_M2_M3"]
        print("M1:", ms["M1_cell_gt"]["mean"], "M2:", ms["M2_clip_best_of_6_gt"]["mean"], "M3:", ms["M3_jump_best_of_12_gt"]["mean"])
        for p in POLICIES:
            pr = out_doc["selectors"][sel]["policies"][p]
            cg = pr["clip_vs_gt"]
            g = pr["gate_vs_fixed_all"]
            print(f"  {p:16s} ok={cg['n_ok']:2d}/83 mean={cg['mean']:6.3f} <=6={cg['le_6']:2d} | vs_all d={g['delta'] if g['delta'] is not None else 0:+6.3f} boot_j={g['ci95_jump_boot']} died={len(g['died'])} new={len(g['new'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
