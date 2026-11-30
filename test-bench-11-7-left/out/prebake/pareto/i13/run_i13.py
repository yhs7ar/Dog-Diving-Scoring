"""I13 / I11 / I3-reporting — Node error budget, M1/M2/M3 + gt/judge, model_sha audit.

Recomputes all metrics directly from on-disk artifacts (read-only on analyzed-clips/,
planes/, out/prebake/copies/, models/, out/live_jump_*/):
  1. Control verification & read-only tree SHA checks.
  2. Unified M1 / M2 / M3 (+ E5 n=375) summary with both gt_in and judge_in.
  3. Node-level error budget (calibration, Y-crossing parallax, reference gt vs judge,
     localization/resolution/cone, window/selector/deselection, two-view/I9/I10,
     contact-frame offset proxy & unmeasured depth/timing bounds).
  4. Full model_sha and manifest/tracks.json provenance audit across 83/116 clips.
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving import trajectory as T                 # noqa: E402
from dog_diving.pool import homography as Hmod         # noqa: E402
from test_bench import accuracy as Acc, manifest as Mmod, suite as Smod  # noqa: E402
from test_bench.scoring import registry                # noqa: E402

arc_2d_mod = importlib.import_module("test_bench.scoring.arc_2d")
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "i13"
WINDOWS = [4, 6, 8, 12, 20, "all"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha(base: Path) -> tuple[int, str]:
    files = sorted(p for p in base.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(base)).encode())
        h.update(sha256_file(p).encode())
    return len(files), h.hexdigest()[:16]


def jump_of(cid: str) -> str:
    return cid.rsplit("_", 1)[0]


def cam_of(cid: str) -> str:
    return "camera0" if cid.endswith("_camera0") else "camera1"


def pearson_r(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    xm, ym = xa - xa.mean(), ya - ya.mean()
    den = math.sqrt(float((xm * xm).sum() * (ym * ym).sum()))
    return float((xm * ym).sum() / den) if den > 0.0 else None


def err_stats(vals_d: list[float], vals_ref: list[float], n_total: int) -> dict:
    n_ok = len(vals_d)
    if n_ok == 0:
        return {"n_ok": 0, "n_total": n_total}
    d, r = np.asarray(vals_d, float), np.asarray(vals_ref, float)
    diff = d - r
    adiff = np.abs(diff)
    pct = [100.0 * float(a) / float(rv) for a, rv in zip(adiff, r) if rv > 0]
    return {
        "n_ok": int(n_ok),
        "n_total": int(n_total),
        "ok_pct": float(100.0 * n_ok / n_total) if n_total else None,
        "mean_abs_in": float(np.mean(adiff)),
        "median_abs_in": float(np.median(adiff)),
        "rmse_in": float(np.sqrt(np.mean(diff * diff))),
        "signed_mean_in": float(np.mean(diff)),
        "p90_abs_in": float(np.percentile(adiff, 90)),
        "le_2": int(np.sum(adiff <= 2.0)),
        "le_3": int(np.sum(adiff <= 3.0)),
        "le_4": int(np.sum(adiff <= 4.0)),
        "le_6": int(np.sum(adiff <= 6.0)),
        "le_12": int(np.sum(adiff <= 12.0)),
        "le_3_pct_of_ok": float(100.0 * np.sum(adiff <= 3.0) / n_ok),
        "le_6_pct_of_ok": float(100.0 * np.sum(adiff <= 6.0) / n_ok),
        "le_3_pct_of_total": float(100.0 * np.sum(adiff <= 3.0) / n_total) if n_total else None,
        "le_6_pct_of_total": float(100.0 * np.sum(adiff <= 6.0) / n_total) if n_total else None,
        "mean_pct_of_ref": float(np.mean(pct)) if pct else None,
    }


def cross_at_y(H: np.ndarray, coeffs: dict, yc: float) -> float | None:
    p = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]], float))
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


def dd_dy_at_yc(H: np.ndarray, coeffs: dict, yc: float = 10.5, eps: float = 0.05) -> float | None:
    dp = cross_at_y(H, coeffs, yc + eps)
    dm = cross_at_y(H, coeffs, yc - eps)
    if dp is None or dm is None:
        return None
    return abs(dp - dm) / (2.0 * eps)


def solve_y_for_target(H: np.ndarray, coeffs: dict, target_in: float) -> float | None:
    """Closed-form Y_ft where the parabola crosses world X = target_in / 12."""
    Xw = float(target_in) / 12.0
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    # H @ [Xw, Y, 1]^T = (u0 + u1*Y, v0 + v1*Y, w0 + w1*Y)
    u0 = float(H[0, 0] * Xw + H[0, 2]); u1 = float(H[0, 1])
    v0 = float(H[1, 0] * Xw + H[1, 2]); v1 = float(H[1, 1])
    w0 = float(H[2, 0] * Xw + H[2, 2]); w1 = float(H[2, 1])
    # (v0 + v1 Y)(w0 + w1 Y) = a(u0 + u1 Y)^2 + b(u0 + u1 Y)(w0 + w1 Y) + c(w0 + w1 Y)^2
    q2 = v1 * w1 - (a * u1 * u1 + b * u1 * w1 + c * w1 * w1)
    q1 = (v0 * w1 + v1 * w0) - (2 * a * u0 * u1 + b * (u0 * w1 + u1 * w0) + 2 * c * w0 * w1)
    q0 = v0 * w0 - (a * u0 * u0 + b * u0 * w0 + c * w0 * w0)
    roots: list[float] = []
    if abs(q2) < 1e-12:
        if abs(q1) > 1e-12:
            roots.append(-q0 / q1)
    else:
        disc = q1 * q1 - 4.0 * q2 * q0
        if disc >= 0.0:
            sq = math.sqrt(disc)
            roots.extend([(-q1 + sq) / (2.0 * q2), (-q1 - sq) / (2.0 * q2)])
    best_y, best_err = None, float("inf")
    for y in roots:
        if not (-20.0 <= y <= 45.0):
            continue
        d = cross_at_y(H, coeffs, y)
        if d is not None and abs(d - target_in) < best_err:
            best_err, best_y = abs(d - target_in), y
    return best_y if (best_y is not None and best_err <= 0.25) else None


def cone_sigma_in(H: np.ndarray, pts: list[list[float]], coeffs: dict, yc: float) -> float | None:
    n = len(pts)
    if n <= 3:
        return None
    arr = np.asarray(pts, float)
    xs, ys = arr[:, 0], arr[:, 1]
    a, b, c = float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])
    resid = a * xs * xs + b * xs + c - ys
    s2 = float(np.sum(resid * resid)) / float(n - 3)
    m, s = float(xs.mean()), float(xs.std())
    if s < 1e-6:
        return None
    u = (xs - m) / s
    U = np.column_stack([u * u, u, np.ones(n, float)])
    utu = U.T @ U
    if np.linalg.cond(utu) > 1e10:
        return None
    cov = s2 * np.linalg.inv(utu)
    pv = [a * s * s, (2.0 * a * m + b) * s, a * m * m + b * m + c]

    def _abc(q: list[float]) -> dict:
        return {"a": q[0] / (s * s), "b": q[1] / s - 2.0 * q[0] * m / (s * s),
                "c": q[2] - q[1] * m / s + q[0] * m * m / (s * s)}

    grad = np.zeros(3, float)
    for j in range(3):
        eps = max(1e-4, abs(pv[j]) * 1e-4)
        qp, qm = list(pv), list(pv)
        qp[j] += eps
        qm[j] -= eps
        dp, dm = cross_at_y(H, _abc(qp), yc), cross_at_y(H, _abc(qm), yc)
        if dp is None or dm is None:
            return None
        grad[j] = (dp - dm) / (2.0 * eps)
    return math.sqrt(max(0.0, float(grad @ cov @ grad)))


def audit_provenance(res_doc: dict, planes: dict) -> dict:
    track_files = sorted(REPO.glob("out/live_jump_*/tracks.json"))
    by_clip_sha, by_stem = {}, {}
    for tf in track_files:
        doc = json.loads(tf.read_text(encoding="utf-8"))
        by_stem[tf.parent.name] = doc
        for k, e in (doc.get("entries") or {}).items():
            cs = (e.get("key") or {}).get("clip_sha")
            if cs:
                by_clip_sha[cs] = (tf.parent.name, doc, k, e)

    model_shas = {pt.name: sha256_file(pt) for pt in sorted((REPO / "models").glob("*.pt"))}
    ac_dirs = sorted(
        d for d in (REPO / "analyzed-clips").iterdir()
        if d.is_dir() and (d / "manifest.json").is_file()
    )
    ac_det_nonempty = 0
    ac_matched_sha = 0
    ac_setup_mismatch = 0
    ac_tracks_shas = set()
    for d in ac_dirs:
        man = Mmod.read_manifest(d)
        if man.get("detections"):
            ac_det_nonempty += 1
        csha = (man.get("source") or {}).get("sha256")
        if csha in by_clip_sha:
            ac_matched_sha += 1
            _, doc, _, e = by_clip_sha[csha]
            ac_tracks_shas.add(doc.get("model_sha"))
            ac_tracks_shas.add(e.get("model_sha"))
        cam = cam_of(d.name)
        if (man.get("plane") or {}).get("setup_id") != planes[cam]["setup_id"]:
            ac_setup_mismatch += 1

    prov = res_doc.get("provenance") or {}
    suite_null = sum(1 for v in prov.values() if v.get("model_sha") is None)
    suite_matched_sha, suite_matched_stem, dryrun_nonnull, dryrun_stale = 0, 0, 0, 0
    suite_shas = set()
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        cam = cam_of(cid)
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        gt = json.loads((cd / "ground_truth.json").read_text(encoding="utf-8"))
        csha = (man.get("source") or {}).get("sha256")
        stem = Path((man.get("source") or {}).get("filename") or "").stem
        if stem in by_stem:
            suite_matched_stem += 1
        if csha in by_clip_sha:
            suite_matched_sha += 1
            _, doc, _, e = by_clip_sha[csha]
            msha = e.get("model_sha") or doc.get("model_sha")
            suite_shas.add(msha)
            man_patched = json.loads(json.dumps(man))
            man_patched["detections"] = {"model_sha": msha}
            cp = Smod.clip_provenance(man_patched, planes[cam], gt)
            if cp.get("model_sha") is not None:
                dryrun_nonnull += 1
            if Smod.is_stale(cp, man_patched, planes[cam], gt):
                dryrun_stale += 1

    matching_pts = [name for name, h in model_shas.items() if h in suite_shas]
    return {
        "results_provenance_count": len(prov),
        "results_model_sha_null": f"{suite_null}/{len(prov)}",
        "results_plane_setup_ids": sorted({v.get("plane_setup_id") for v in prov.values()}),
        "analyzed_clips_dirs": len(ac_dirs),
        "analyzed_clips_manifest_detections_nonempty": f"{ac_det_nonempty}/{len(ac_dirs)}",
        "analyzed_clips_plane_setup_id_mismatch_vs_resolved": f"{ac_setup_mismatch}/{len(ac_dirs)}",
        "tracks_json_files": len(track_files),
        "analyzed_clips_matched_by_clip_sha": f"{ac_matched_sha}/{len(ac_dirs)}",
        "suite_matched_by_clip_sha": f"{suite_matched_sha}/{len(res_doc['rows'])}",
        "suite_matched_by_filename_stem": f"{suite_matched_stem}/{len(res_doc['rows'])}",
        "recovered_model_shas": sorted(suite_shas),
        "matching_model_files": matching_pts,
        "all_models_sha256": model_shas,
        "dryrun_patched_clip_provenance_nonnull": f"{dryrun_nonnull}/{len(res_doc['rows'])}",
        "dryrun_is_stale_count": dryrun_stale,
    }


def build_suite_cells(res_doc: dict, planes: dict) -> tuple[list[dict], dict]:
    ctl_csv = {
        (r["clip"], r["n_points"]): r
        for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))
    }
    max_diff_res, max_diff_csv, status_mismatches = 0.0, 0.0, 0
    clips = []
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        cam = cam_of(cid)
        H = np.asarray(planes[cam]["homography"], float)
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        pts = T.assemble(recs)
        fsize = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        gt = row["gt"]
        gt_in, judge_in = float(gt["gt_in"]), float(gt["judge_in"])
        y_gt = float(Hmod.apply_homography_inv(H, [[float(gt["x_px"]), float(gt["y_px"])]])[0, 1])
        stored_by_w = {str(r["n_points"]): r["score"] for r in row["runs"]}
        runs = {}
        for sel in ("last_n", "flight_run_drop"):
            runs[sel] = {}
            for w in WINDOWS:
                wk = str(w)
                sc = registry.run("traj_1_2", pts, planes[cam], {"selection": sel, "n_points": w, "frame_size": fsize})
                if sel == "last_n":
                    st = stored_by_w[wk]
                    if sc["status"] != st["status"] or sc["status"] != ctl_csv[(cid, wk)]["status"]:
                        status_mismatches += 1
                    if sc["status"] == "ok":
                        max_diff_res = max(max_diff_res, abs(float(sc["distance_in"]) - float(st["distance_in"])))
                        max_diff_csv = max(
                            max_diff_csv,
                            abs(abs(float(sc["distance_in"]) - gt_in) - float(ctl_csv[(cid, wk)]["base_in"])),
                        )
                rec = {"status": sc["status"], "score": sc}
                if sc["status"] == "ok":
                    d0 = float(sc["distance_in"])
                    fit = sc["fit"]
                    ep = sc["entry_px"]
                    sel_pts = arc_2d_mod._select(pts, sel, w)
                    last_f = int(sel_pts[-1]["frame"]) if sel_pts else None
                    d_ygt = cross_at_y(H, fit["coeffs"], y_gt)
                    sens = dd_dy_at_yc(H, fit["coeffs"], 10.5)
                    y_jg = solve_y_for_target(H, fit["coeffs"], judge_in)
                    cone = cone_sigma_in(H, fit["selected_px"], fit["coeffs"], float(fit["centerline_yc_ft"]))
                    loc_ipx = Acc.local_in_per_px_at_entry(planes[cam], ep)
                    px_err = math.hypot(float(ep[0]) - float(gt["x_px"]), float(ep[1]) - float(gt["y_px"]))
                    rec.update({
                        "d_in": d0, "gt_in": gt_in, "judge_in": judge_in,
                        "abs_gt": abs(d0 - gt_in), "signed_gt": d0 - gt_in,
                        "abs_judge": abs(d0 - judge_in), "signed_judge": d0 - judge_in,
                        "px_err": px_err, "rms_px": float(fit["rms_px"]),
                        "cone_sigma_in": cone, "local_in_per_px": loc_ipx,
                        "d_ygt_in": d_ygt,
                        "y_parallax_in": (d0 - d_ygt) if d_ygt is not None else None,
                        "parabola_resid_gt_in": (d_ygt - gt_in) if d_ygt is not None else None,
                        "dd_dy_in_per_ft": sens,
                        "y_match_judge_ft": y_jg,
                        "delta_y_judge_ft": abs(y_jg - 10.5) if y_jg is not None else None,
                        "last_sel_frame": last_f,
                        "frame_delta_vs_gt": (last_f - int(gt["frame"])) if last_f is not None else None,
                    })
                runs[sel][wk] = rec
        clips.append({
            "clip_id": cid, "jump_id": jump_of(cid), "cam": cam,
            "width": int(man["meta"]["width"]), "height": int(man["meta"]["height"]),
            "n_accepted": len(pts), "n_deselected": sum(1 for r in recs if r.get("deselected")),
            "gt_frame": int(gt["frame"]), "gt_in": gt_in, "judge_in": judge_in,
            "judge_present": bool(gt.get("judge_present")), "y_gt_ft": y_gt, "runs": runs,
        })
    return clips, {
        "max_diff_results_in": max_diff_res,
        "max_diff_e5_ctl_in": max_diff_csv,
        "status_mismatches": status_mismatches,
    }


def eval_m1_m2_m3(clips: list[dict]) -> dict:
    jumps: dict[str, dict[str, dict]] = {}
    for c in clips:
        jumps.setdefault(c["jump_id"], {})[c["cam"]] = c
    jump_ids = sorted(jumps.keys())

    def _ref_for_jump(j: dict[str, dict]) -> tuple[float, float]:
        c0, c1 = j.get("camera0"), j.get("camera1")
        gt0 = c0["gt_in"] if c0 else c1["gt_in"]
        jg = (c0 or c1)["judge_in"]
        return float(gt0), float(jg)

    out = {"selectors": {}, "reference_validity": {}}
    for sel in ("last_n", "flight_run_drop"):
        # M1: cell-weighted across all 6 windows
        ok_cells = [c["runs"][sel][str(w)] for c in clips for w in WINDOWS if c["runs"][sel][str(w)]["status"] == "ok"]
        m1 = {
            "definition": "cell-weighted across 83 clips x 6 windows",
            "vs_gt_in": err_stats([r["d_in"] for r in ok_cells], [r["gt_in"] for r in ok_cells], len(clips) * len(WINDOWS)),
            "vs_judge_in": err_stats([r["d_in"] for r in ok_cells], [r["judge_in"] for r in ok_cells], len(clips) * len(WINDOWS)),
        }
        # M2: oracle best-of-6 per clip (selected on gt vs selected on judge) + deterministic fixed policies
        m2_oracle_gt_d, m2_oracle_gt_r, m2_oracle_gt_j = [], [], []
        m2_oracle_jg_d, m2_oracle_jg_r = [], []
        for c in clips:
            oks = [c["runs"][sel][str(w)] for w in WINDOWS if c["runs"][sel][str(w)]["status"] == "ok"]
            if not oks:
                continue
            bg = min(oks, key=lambda r: r["abs_gt"])
            bj = min(oks, key=lambda r: r["abs_judge"])
            m2_oracle_gt_d.append(bg["d_in"]); m2_oracle_gt_r.append(bg["gt_in"]); m2_oracle_gt_j.append(bg["judge_in"])
            m2_oracle_jg_d.append(bj["d_in"]); m2_oracle_jg_r.append(bj["judge_in"])
        m2_fixed = {}
        for wk in ("8", "12", "20", "all"):
            sub = [c["runs"][sel][wk] for c in clips if c["runs"][sel][wk]["status"] == "ok"]
            m2_fixed[f"fixed_{wk}"] = {
                "vs_gt_in": err_stats([r["d_in"] for r in sub], [r["gt_in"] for r in sub], len(clips)),
                "vs_judge_in": err_stats([r["d_in"] for r in sub], [r["judge_in"] for r in sub], len(clips)),
            }

        # M3: oracle best-of-12 per jump + deployable prefer_cam0 & camera0_only
        m3_gt_d, m3_gt_own, m3_gt_j, m3_jg_d, m3_jg_r = [], [], [], [], []
        for jid in jump_ids:
            j = jumps[jid]
            oks = [c["runs"][sel][str(w)] for c in j.values() for w in WINDOWS if c["runs"][sel][str(w)]["status"] == "ok"]
            if not oks:
                continue
            bg = min(oks, key=lambda r: r["abs_gt"])
            bj = min(oks, key=lambda r: r["abs_judge"])
            m3_gt_d.append(bg["d_in"]); m3_gt_own.append(bg["gt_in"]); m3_gt_j.append(bg["judge_in"])
            m3_jg_d.append(bj["d_in"]); m3_jg_r.append(bj["judge_in"])
        m3_deploy = {}
        for wk in ("8", "20", "all"):
            p_d, p_own, p_gt0, p_jg = [], [], [], []
            c0_d, c0_gt, c0_jg = [], [], []
            for jid in jump_ids:
                j = jumps[jid]
                gt0, jg = _ref_for_jump(j)
                r0 = j["camera0"]["runs"][sel][wk] if "camera0" in j else None
                r1 = j["camera1"]["runs"][sel][wk] if "camera1" in j else None
                if r0 and r0["status"] == "ok":
                    c0_d.append(r0["d_in"]); c0_gt.append(r0["gt_in"]); c0_jg.append(jg)
                    pick = r0
                elif r1 and r1["status"] == "ok":
                    pick = r1
                else:
                    pick = None
                if pick is not None:
                    p_d.append(pick["d_in"]); p_own.append(pick["gt_in"]); p_gt0.append(gt0); p_jg.append(jg)
            m3_deploy[f"prefer_cam0_{wk}"] = {
                "vs_gt_own": err_stats(p_d, p_own, len(jump_ids)),
                "vs_gt0_ref": err_stats(p_d, p_gt0, len(jump_ids)),
                "vs_judge_in": err_stats(p_d, p_jg, len(jump_ids)),
            }
            m3_deploy[f"camera0_only_{wk}"] = {
                "vs_gt_in": err_stats(c0_d, c0_gt, len(jump_ids)),
                "vs_judge_in": err_stats(c0_d, c0_jg, len(jump_ids)),
            }

        out["selectors"][sel] = {
            "M1_cell_weighted": m1,
            "M2_oracle_best_of_6": {
                "chosen_on_gt_vs_gt_in": err_stats(m2_oracle_gt_d, m2_oracle_gt_r, len(clips)),
                "chosen_on_gt_vs_judge_in": err_stats(m2_oracle_gt_d, m2_oracle_gt_j, len(clips)),
                "chosen_on_judge_vs_judge_in": err_stats(m2_oracle_jg_d, m2_oracle_jg_r, len(clips)),
            },
            "M2_policy_fixed": m2_fixed,
            "M3_oracle_best_of_12": {
                "chosen_on_gt_vs_gt_own": err_stats(m3_gt_d, m3_gt_own, len(jump_ids)),
                "chosen_on_gt_vs_judge_in": err_stats(m3_gt_d, m3_gt_j, len(jump_ids)),
                "chosen_on_judge_vs_judge_in": err_stats(m3_jg_d, m3_jg_r, len(jump_ids)),
            },
            "M3_deployable": m3_deploy,
        }
    return out


def eval_reference_and_nodes(clips: list[dict], planes: dict) -> dict:
    gt_vals = np.array([c["gt_in"] for c in clips], float)
    jg_vals = np.array([c["judge_in"] for c in clips], float)
    diff_gj = gt_vals - jg_vals
    adiff_gj = np.abs(diff_gj)

    jumps: dict[str, dict[str, dict]] = {}
    for c in clips:
        jumps.setdefault(c["jump_id"], {})[c["cam"]] = c
    paired_gt_diff = [
        abs(j["camera0"]["gt_in"] - j["camera1"]["gt_in"])
        for j in jumps.values() if "camera0" in j and "camera1" in j
    ]
    paired_gt_signed = [
        j["camera0"]["gt_in"] - j["camera1"]["gt_in"]
        for j in jumps.values() if "camera0" in j and "camera1" in j
    ]
    per_cam_gt_jg = {}
    for cam in ("camera0", "camera1"):
        sub = [c for c in clips if c["cam"] == cam]
        gx = np.array([c["gt_in"] for c in sub], float)
        jy = np.array([c["judge_in"] for c in sub], float)
        slope, intercept = np.polyfit(gx, jy, 1)
        resid = jy - (slope * gx + intercept)
        ss_tot = float(np.sum((jy - jy.mean()) ** 2))
        per_cam_gt_jg[cam] = {
            "n": len(sub),
            "signed_gt_minus_judge_mean_in": float(np.mean(gx - jy)),
            "abs_gt_minus_judge_mean_in": float(np.mean(np.abs(gx - jy))),
            "abs_gt_minus_judge_median_in": float(np.median(np.abs(gx - jy))),
            "affine_judge_vs_gt_slope": float(slope),
            "affine_judge_vs_gt_intercept": float(intercept),
            "affine_r2": float(1.0 - np.sum(resid ** 2) / ss_tot),
            "affine_mean_abs_resid_in": float(np.mean(np.abs(resid))),
        }

    reference = {
        "n_clips": len(clips),
        "n_judge_present": sum(1 for c in clips if c["judge_present"]),
        "n_jumps": len(jumps),
        "n_double_camera_jumps": len(paired_gt_diff),
        "gt_minus_judge_signed_mean_in": float(np.mean(diff_gj)),
        "abs_gt_minus_judge_mean_in": float(np.mean(adiff_gj)),
        "abs_gt_minus_judge_median_in": float(np.median(adiff_gj)),
        "n_gt_judge_disagree_gt_3in": int(np.sum(adiff_gj > 3.0)),
        "n_gt_judge_disagree_gt_6in": int(np.sum(adiff_gj > 6.0)),
        "double_cam_abs_gt0_minus_gt1_mean_in": float(np.mean(paired_gt_diff)),
        "double_cam_abs_gt0_minus_gt1_median_in": float(np.median(paired_gt_diff)),
        "double_cam_abs_gt0_minus_gt1_max_in": float(np.max(paired_gt_diff)),
        "double_cam_signed_gt0_minus_gt1_mean_in": float(np.mean(paired_gt_signed)),
        "double_cam_gt0_gt1_disagree_gt_3in": int(sum(1 for v in paired_gt_diff if v > 3.0)),
        "double_cam_gt0_gt1_disagree_gt_6in": int(sum(1 for v in paired_gt_diff if v > 6.0)),
        "per_camera_gt_vs_judge": per_cam_gt_jg,
    }

    def _slice_node_stats(sel: str, wk: str) -> dict:
        cells = [c["runs"][sel][wk] for c in clips if c["runs"][sel][wk]["status"] == "ok"]
        c_by_cam = {
            cam: [c["runs"][sel][wk] for c in clips if c["cam"] == cam and c["runs"][sel][wk]["status"] == "ok"]
            for cam in ("camera0", "camera1")
        }
        out_s = {"n_ok": len(cells)}
        for tag, sub in [("all", cells), ("camera0", c_by_cam["camera0"]), ("camera1", c_by_cam["camera1"])]:
            d = [r["d_in"] for r in sub]
            gt = [r["gt_in"] for r in sub]
            jg = [r["judge_in"] for r in sub]
            yp = [r["y_parallax_in"] for r in sub if r["y_parallax_in"] is not None]
            pr = [r["parabola_resid_gt_in"] for r in sub if r["parabola_resid_gt_in"] is not None]
            dygt = [r["d_ygt_in"] for r in sub if r["d_ygt_in"] is not None]
            gt_sub = [r["gt_in"] for r in sub if r["d_ygt_in"] is not None]
            sens = [r["dd_dy_in_per_ft"] for r in sub if r["dd_dy_in_per_ft"] is not None]
            dyj = [r["delta_y_judge_ft"] for r in sub if r["delta_y_judge_ft"] is not None]
            yjg = [r["y_match_judge_ft"] for r in sub if r["y_match_judge_ft"] is not None]
            ipx = [r["local_in_per_px"] for r in sub if r["local_in_per_px"] is not None]
            pxe = [r["px_err"] for r in sub]
            agt = [r["abs_gt"] for r in sub]
            cones = [r["cone_sigma_in"] for r in sub if r["cone_sigma_in"] is not None]
            fdel = [r["frame_delta_vs_gt"] for r in sub if r["frame_delta_vs_gt"] is not None]
            s_d_gt = [r["signed_gt"] for r in sub]
            slope_px, int_px = np.polyfit(pxe, agt, 1)
            out_s[tag] = {
                "vs_gt": err_stats(d, gt, len(sub)),
                "vs_judge": err_stats(d, jg, len(sub)),
                "y_parallax_signed_mean_in": float(np.mean(yp)),
                "y_parallax_abs_mean_in": float(np.mean(np.abs(yp))),
                "y_parallax_pct_of_signed_bias": float(100.0 * np.mean(yp) / np.mean(s_d_gt)) if abs(np.mean(s_d_gt)) > 1e-9 else None,
                "after_y_gt_vs_gt": err_stats(dygt, gt_sub, len(sub)),
                "dd_dy_median_in_per_ft": float(np.median(sens)),
                "dd_dy_mean_in_per_ft": float(np.mean(sens)),
                "dd_dy_gt_6in_per_ft_count": int(sum(1 for v in sens if v > 6.0)),
                "delta_y_to_match_judge_median_ft": float(np.median(dyj)) if dyj else None,
                "delta_y_to_match_judge_mean_ft": float(np.mean(dyj)) if dyj else None,
                "y_match_judge_inside_pool_0_21": f"{sum(1 for y in yjg if 0.0 <= y <= 21.0)}/{len(sub)}",
                "local_in_per_px_mean": float(np.mean(ipx)),
                "local_in_per_px_median": float(np.median(ipx)),
                "pixel_error_mean_px": float(np.mean(pxe)),
                "pixel_error_median_px": float(np.median(pxe)),
                "px_err_to_abs_gt_slope_in_per_px": float(slope_px),
                "px_err_to_abs_gt_intercept_in": float(int_px),
                "px_err_to_abs_gt_r": pearson_r(pxe, agt),
                "cone_sigma_mean_in": float(np.mean(cones)) if cones else None,
                "cone_sigma_median_in": float(np.median(cones)) if cones else None,
                "cone_sigma_vs_abs_gt_r": pearson_r([r["cone_sigma_in"] for r in sub if r["cone_sigma_in"] is not None],
                                                    [r["abs_gt"] for r in sub if r["cone_sigma_in"] is not None]),
                "frame_delta_last_sel_minus_gt_median": float(np.median(fdel)) if fdel else None,
                "frame_delta_last_sel_minus_gt_mean": float(np.mean(fdel)) if fdel else None,
            }
        return out_s

    return {
        "reference": reference,
        "node_slices": {
            "last_n__all": _slice_node_stats("last_n", "all"),
            "last_n__20": _slice_node_stats("last_n", "20"),
            "flight_run_drop__20": _slice_node_stats("flight_run_drop", "20"),
        },
        "nominal_in_per_px": {cam: Acc.nominal_in_per_px(planes[cam]) for cam in ("camera0", "camera1")},
    }


def eval_window_and_stack(clips: list[dict], planes: dict) -> dict:
    spreads = []
    identical_12_20_all, identical_20_all = 0, 0
    for c in clips:
        ds = [c["runs"]["last_n"][str(w)]["d_in"] for w in WINDOWS if c["runs"]["last_n"][str(w)]["status"] == "ok"]
        if len(ds) >= 2:
            spreads.append(max(ds) - min(ds))
        r12, r20, rall = c["runs"]["last_n"]["12"], c["runs"]["last_n"]["20"], c["runs"]["last_n"]["all"]
        if r12.get("d_in") == r20.get("d_in") == rall.get("d_in") and r12["status"] == r20["status"] == rall["status"]:
            identical_12_20_all += 1
        if r20.get("d_in") == rall.get("d_in") and r20["status"] == rall["status"]:
            identical_20_all += 1

    res_pairs = {(c["width"], c["height"]) for c in clips}
    plane_res = {cam: tuple(planes[cam]["image_size"]) for cam in ("camera0", "camera1")}
    ctl_rows = {
        (r["clip"], r["n_points"]): r
        for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))
    }
    r5_rows = {
        (r["clip"], r["n_points"]): r
        for r in csv.DictReader((REPO / "out/prebake/ab/e5_r5.csv").open(encoding="utf-8"))
    }
    stable_375 = [
        float(ctl_rows[k]["base_in"])
        for k in ctl_rows
        if ctl_rows[k]["status"] == "ok" and r5_rows[k]["status"] == "ok"
    ]
    i10_m = json.loads((REPO / "out/prebake/pareto/i10/metrics.json").read_text(encoding="utf-8"))
    i10_tv = i10_m["configs"]["flight_run_drop__20"]["targets"]["judge_in"]["twoview_loo"]
    i9_m = json.loads((REPO / "out/prebake/pareto/i9/metrics.json").read_text(encoding="utf-8"))

    return {
        "window_spread_ge2_ok_n": len(spreads),
        "window_spread_p50_in": float(np.median(spreads)),
        "window_spread_p90_in": float(np.percentile(spreads, 90)),
        "window_spread_max_in": float(np.max(spreads)),
        "identical_12_20_all": f"{identical_12_20_all}/{len(clips)}",
        "identical_20_all": f"{identical_20_all}/{len(clips)}",
        "clip_media_resolutions": [list(x) for x in sorted(res_pairs)],
        "plane_doc_image_sizes": {k: list(v) for k, v in plane_res.items()},
        "e5_gate_stable_n": len(stable_375),
        "e5_gate_control_mean_in": float(np.mean(stable_375)),
        "i10_frd20_prefer_cam0_raw_judge_in": i10_tv["raw"]["prefer_cam0_vs_judge"]["mean"],
        "i10_frd20_prefer_cam0_affine_judge_in": i10_tv["affine"]["prefer_cam0_vs_judge"]["mean"],
        "i10_frd20_prefer_cam0_scale_judge_in": i10_tv["scale"]["prefer_cam0_vs_judge"]["mean"],
        "i9_frd20_prefer_cam0_jumps_ok": i9_m["postfit_frd20"]["prefer_cam0_jumps_ok"],
        "i9_frd20_prefer_cam0_jumps_fail": i9_m["postfit_frd20"]["prefer_cam0_jumps_fail"],
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }

    clips, ctl_verify = build_suite_cells(res_doc, planes)
    m1_m2_m3 = eval_m1_m2_m3(clips)
    ref_and_nodes = eval_reference_and_nodes(clips, planes)
    prov = audit_provenance(res_doc, planes)
    win_stack = eval_window_and_stack(clips, planes)
    trees = {d: dict(zip(["files", "tree_sha16"], tree_sha(REPO / d))) for d in ("analyzed-clips", "planes", "out/prebake/copies")}

    payload = {
        "item": "I13",
        "control_verification": ctl_verify,
        "readonly_trees": trees,
        "m1_m2_m3": m1_m2_m3,
        "reference_and_nodes": ref_and_nodes,
        "window_and_stack": win_stack,
        "provenance_audit": prov,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ln = m1_m2_m3["selectors"]["last_n"]
    fr = m1_m2_m3["selectors"]["flight_run_drop"]
    print("ctl_verify:", ctl_verify)
    print("trees:", trees)
    print("M1 last_n gt/jg:", ln["M1_cell_weighted"]["vs_gt_in"]["mean_abs_in"], ln["M1_cell_weighted"]["vs_judge_in"]["mean_abs_in"])
    print("M2 oracle last_n gt/jg:", ln["M2_oracle_best_of_6"]["chosen_on_gt_vs_gt_in"]["mean_abs_in"],
          ln["M2_oracle_best_of_6"]["chosen_on_judge_vs_judge_in"]["mean_abs_in"])
    print("M3 oracle last_n gt/jg:", ln["M3_oracle_best_of_12"]["chosen_on_gt_vs_gt_own"]["mean_abs_in"],
          ln["M3_oracle_best_of_12"]["chosen_on_judge_vs_judge_in"]["mean_abs_in"])
    print("frd20 clip gt/jg:", fr["M2_policy_fixed"]["fixed_20"]["vs_gt_in"]["mean_abs_in"],
          fr["M2_policy_fixed"]["fixed_20"]["vs_judge_in"]["mean_abs_in"])
    print("frd20 prefer_cam0 gt0/jg:", fr["M3_deployable"]["prefer_cam0_20"]["vs_gt0_ref"]["mean_abs_in"],
          fr["M3_deployable"]["prefer_cam0_20"]["vs_judge_in"]["mean_abs_in"])
    print("prov:", prov["results_model_sha_null"], prov["dryrun_patched_clip_provenance_nonnull"], prov["matching_model_files"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
