"""Full 116-clip v5 audit & benchmark: Phase 1 (Det/Desel) + Phase 2 (Scoring)."""
from __future__ import annotations

import copy
import json
import math
import statistics
import sys
import time
import types as _types
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/home/dogdiving/Documents/Captstone-Repo/test-bench-11-7-right")
TB_SRC = ROOT / "src"
E2E_ROOT = Path("/home/dogdiving/Dog-Diving-Scoring/end-to-end-app")
E2E_SRC = E2E_ROOT / "src"

if str(TB_SRC) not in sys.path:
    sys.path.insert(0, str(TB_SRC))

from dog_diving import trajectory as traj_mod
from test_bench import manifest as man_mod
from test_bench import suite as suite_mod
from test_bench.deselection import features as _tb_feat
from test_bench import fallback_redetect as _tb_fb

_desel_pkg = _types.ModuleType("dog_diving.deselection")
_desel_pkg.__path__ = [str(E2E_SRC / "dog_diving" / "deselection")]
sys.modules["dog_diving.deselection"] = _desel_pkg
sys.modules["dog_diving.deselection.features"] = _tb_feat
sys.modules["dog_diving.fallback_redetect"] = _tb_fb

from dog_diving.deselection.features_v5 import extract_clip_features_v5
from dog_diving.deselection.ml_bigru import HAS_ZED_SDK, load_deselector

BIGRU_V5_PT = E2E_ROOT / "models" / "bigru_v5.pt"
CLIPS_DIR = ROOT / "analyzed-clips"
PT_DIR = ROOT / "data" / "clips_pytorch"
TRT_DIR = ROOT / "data" / "clips_tensorrt"
RESULTS_DIR = ROOT / "results"
PROGRESS_PATH = RESULTS_DIR / "v5_full_audit_progress.json"
REPORT_PATH = RESULTS_DIR / "v5_full_audit_report.json"


def write_progress(stage: str, done: int, total: int, detail: str = "") -> None:
    pct = round(100.0 * done / max(1, total), 1)
    doc = {
        "stage": stage,
        "done": done,
        "total": total,
        "pct": pct,
        "detail": detail,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    PROGRESS_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def dist_2d(p1: Any, p2: Any) -> float | None:
    if p1 is None or p2 is None or len(p1) < 2 or len(p2) < 2:
        return None
    return float(math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1])))


def load_plane(man: dict[str, Any], cid: str) -> Any:
    plane = man_mod.clip_plane(man)
    if plane is None:
        sid = (man.get("plane") or {}).get("setup_id")
        if sid:
            p_file = ROOT / "planes" / f"{sid}.pool.json"
            if p_file.is_file():
                plane = man_mod.read_json(p_file)
        if plane is None:
            cam = "camera0_" if "camera0" in cid else ("camera1_" if "camera1" in cid else None)
            if cam:
                matches = sorted((ROOT / "planes").glob(f"{cam}*.pool.json"))
                if matches:
                    plane = man_mod.read_json(matches[0])
    return plane


def phase1_detector_audit(clip_ids: list[str], manifests: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"by_source": {}, "pt_vs_trt_parity": {}}
    for src_name, det_root in [("PT", PT_DIR), ("TRT", TRT_DIR)]:
        stats: dict[str, Any] = {
            "total_clips": len(clip_ids),
            "gt_accepted_frames": 0,
            "top1_15px": 0, "top1_25px": 0,
            "cand_only_15px": 0, "cand_only_25px": 0,
            "any_15px": 0, "any_25px": 0,
            "no_det_on_gt_frame": 0,
            "fp_frames_total": 0,
            "fp_stationary_frames": 0,
            "by_classification": {},
            "by_camera": {
                "camera0": {"clips": 0, "gt": 0, "top1_15": 0, "top1_25": 0, "any_15": 0, "any_25": 0, "fp": 0, "fp_stat": 0},
                "camera1": {"clips": 0, "gt": 0, "top1_15": 0, "top1_25": 0, "any_15": 0, "any_25": 0, "fp": 0, "fp_stat": 0},
            },
        }
        per_clip_misses = []
        for idx, cid in enumerate(clip_ids):
            if idx % 25 == 0:
                write_progress(f"phase1_det_{src_name}", idx, len(clip_ids), cid)
            cls = manifests[cid].get("classification") or "normal"
            cam = "camera0" if "camera0" in cid else "camera1"
            stats["by_camera"][cam]["clips"] += 1
            cls_b = stats["by_classification"].setdefault(
                cls, {"clips": 0, "gt": 0, "top1_15": 0, "top1_25": 0, "any_15": 0, "any_25": 0, "fp": 0}
            )
            cls_b["clips"] += 1
            gt_recs = man_mod.read_json(CLIPS_DIR / cid / "detections.json")
            det_recs = man_mod.read_json(det_root / cid / "detections_v4.json")
            gt_by_f = {int(r.get("frame", i)): r for i, r in enumerate(gt_recs)}
            det_by_f = {int(r.get("frame", i)): r for i, r in enumerate(det_recs)}

            fp_pts, clip_miss_15, clip_cand_only_15, clip_gt_cnt = [], 0, 0, 0
            for f, gr in gt_by_f.items():
                dr = det_by_f.get(f)
                if gr.get("accepted") and gr.get("tailset") is not None:
                    clip_gt_cnt += 1
                    stats["gt_accepted_frames"] += 1
                    cls_b["gt"] += 1
                    stats["by_camera"][cam]["gt"] += 1
                    gt_ts = gr["tailset"]
                    if dr is None or dr.get("tailset") is None:
                        stats["no_det_on_gt_frame"] += 1
                        clip_miss_15 += 1
                        continue
                    d_top1 = dist_2d(dr["tailset"], gt_ts)
                    cands = dr.get("candidates") or []
                    d_cands = [dist_2d(c.get("tailset"), gt_ts) for c in cands[1:] if c.get("tailset") is not None]
                    d_best_cand = min(d_cands) if d_cands else None
                    in_t1_15 = d_top1 is not None and d_top1 <= 15.0
                    in_t1_25 = d_top1 is not None and d_top1 <= 25.0
                    in_c_15 = d_best_cand is not None and d_best_cand <= 15.0
                    in_c_25 = d_best_cand is not None and d_best_cand <= 25.0
                    if in_t1_15: stats["top1_15px"] += 1; cls_b["top1_15"] += 1; stats["by_camera"][cam]["top1_15"] += 1
                    if in_t1_25: stats["top1_25px"] += 1; cls_b["top1_25"] += 1; stats["by_camera"][cam]["top1_25"] += 1
                    if (not in_t1_15) and in_c_15: stats["cand_only_15px"] += 1; clip_cand_only_15 += 1
                    if (not in_t1_25) and in_c_25: stats["cand_only_25px"] += 1
                    if in_t1_15 or in_c_15: stats["any_15px"] += 1; cls_b["any_15"] += 1; stats["by_camera"][cam]["any_15"] += 1
                    else: clip_miss_15 += 1
                    if in_t1_25 or in_c_25: stats["any_25px"] += 1; cls_b["any_25"] += 1; stats["by_camera"][cam]["any_25"] += 1
                else:
                    if dr is not None and dr.get("tailset") is not None:
                        stats["fp_frames_total"] += 1
                        cls_b["fp"] += 1
                        stats["by_camera"][cam]["fp"] += 1
                        fp_pts.append((f, float(dr["tailset"][0]), float(dr["tailset"][1])))

            for i in range(1, len(fp_pts)):
                if fp_pts[i][0] - fp_pts[i - 1][0] <= 2:
                    if math.hypot(fp_pts[i][1] - fp_pts[i - 1][1], fp_pts[i][2] - fp_pts[i - 1][2]) <= 5.0:
                        stats["fp_stationary_frames"] += 1
                        stats["by_camera"][cam]["fp_stat"] += 1
            if clip_miss_15 > 0 or clip_cand_only_15 > 0:
                per_clip_misses.append({
                    "clip_id": cid, "cls": cls, "gt": clip_gt_cnt,
                    "miss_15px": clip_miss_15, "cand_only_15px": clip_cand_only_15,
                })
        per_clip_misses.sort(key=lambda x: -(x["miss_15px"] + x["cand_only_15px"]))
        stats["fp_frames_per_clip"] = round(stats["fp_frames_total"] / max(1, len(clip_ids)), 2)
        stats["fp_stationary_per_clip"] = round(stats["fp_stationary_frames"] / max(1, len(clip_ids)), 2)
        stats["top_missed_clips_15px"] = per_clip_misses[:20]
        out["by_source"][src_name] = stats
    return out


def pt_vs_trt_parity(clip_ids: list[str]) -> dict[str, Any]:
    both_det, only_pt, only_trt, within_2px, within_5px, gt_diffs = 0, 0, 0, 0, 0, []
    for cid in clip_ids:
        pt_recs = man_mod.read_json(PT_DIR / cid / "detections_v4.json")
        trt_recs = man_mod.read_json(TRT_DIR / cid / "detections_v4.json")
        pt_f = {int(r.get("frame", i)): r for i, r in enumerate(pt_recs)}
        trt_f = {int(r.get("frame", i)): r for i, r in enumerate(trt_recs)}
        for f in set(pt_f) | set(trt_f):
            p_ts = (pt_f.get(f) or {}).get("tailset")
            t_ts = (trt_f.get(f) or {}).get("tailset")
            if p_ts is not None and t_ts is not None:
                both_det += 1
                d = dist_2d(p_ts, t_ts)
                if d is not None:
                    gt_diffs.append(d)
                    if d <= 2.0: within_2px += 1
                    if d <= 5.0: within_5px += 1
            elif p_ts is not None:
                only_pt += 1
            elif t_ts is not None:
                only_trt += 1
    return {
        "both_det": both_det, "only_pt": only_pt, "only_trt": only_trt,
        "within_2px": within_2px, "within_5px": within_5px,
        "mean_diff_px": round(sum(gt_diffs) / len(gt_diffs), 3) if gt_diffs else None,
        "median_diff_px": round(statistics.median(gt_diffs), 3) if gt_diffs else None,
    }


def run_deselect_v5(
    recs: list[dict[str, Any]],
    frame_size: tuple[int, int],
    clf: Any,
    thresh: float = 0.90,
    few_points_fallback: bool = True,
) -> np.ndarray:
    if not recs:
        return np.zeros((0,), dtype=np.float32)
    v_idx, X = extract_clip_features_v5(recs, frame_size=frame_size)
    if len(v_idx) == 0:
        return np.zeros((0,), dtype=np.float32)
    probs = clf.predict_proba(X)
    for idx_i, p_i in zip(v_idx, probs):
        recs[idx_i]["accepted"] = bool(p_i >= thresh)
        recs[idx_i]["reject_reason"] = None if recs[idx_i]["accepted"] else "v5_deselect"
    if few_points_fallback:
        n_acc = sum(1 for idx_i in v_idx if recs[idx_i].get("accepted"))
        if 4 <= n_acc < 8:
            for idx_i, p_i in zip(v_idx, probs):
                if p_i >= 0.30:
                    recs[idx_i]["accepted"] = True
                    recs[idx_i]["reject_reason"] = None
    return probs


def eval_deselection_metrics(
    clip_ids: list[str], manifests: dict[str, Any], det_root: Path, clf: Any,
    thresh: float = 0.90, few_points_fallback: bool = True,
) -> dict[str, Any]:
    tp = fp = fn = tp_loc25 = fp_loc25 = fn_loc25 = 0
    zero_acc, lt8_acc, low_f1_clips = [], [], []
    by_cls: dict[str, dict[str, int]] = {}
    by_cam: dict[str, dict[str, int]] = {"camera0": {"tp": 0, "fp": 0, "fn": 0}, "camera1": {"tp": 0, "fp": 0, "fn": 0}}
    for cid in clip_ids:
        man = manifests[cid]
        cls = man.get("classification") or "normal"
        if cls == "recording_error":
            continue
        cam = "camera0" if "camera0" in cid else "camera1"
        w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
        gt_recs = man_mod.read_json(CLIPS_DIR / cid / "detections.json")
        recs = copy.deepcopy(man_mod.read_json(det_root / cid / "detections_v4.json"))
        run_deselect_v5(recs, (w, h), clf, thresh=thresh, few_points_fallback=few_points_fallback)
        gt_acc = {int(r.get("frame", i)): r.get("tailset") for i, r in enumerate(gt_recs) if r.get("accepted")}
        pr_acc = {int(r.get("frame", i)): r.get("tailset") for i, r in enumerate(recs) if r.get("accepted")}
        c_tp = len(set(gt_acc) & set(pr_acc))
        c_fp = len(set(pr_acc) - set(gt_acc))
        c_fn = len(set(gt_acc) - set(pr_acc))
        tp += c_tp; fp += c_fp; fn += c_fn
        cb = by_cls.setdefault(cls, {"tp": 0, "fp": 0, "fn": 0})
        cb["tp"] += c_tp; cb["fp"] += c_fp; cb["fn"] += c_fn
        by_cam[cam]["tp"] += c_tp; by_cam[cam]["fp"] += c_fp; by_cam[cam]["fn"] += c_fn
        for f, p_ts in pr_acc.items():
            if f in gt_acc and (dist_2d(p_ts, gt_acc[f]) or 999.0) <= 25.0: tp_loc25 += 1
            else: fp_loc25 += 1
        for f, g_ts in gt_acc.items():
            if not (f in pr_acc and (dist_2d(pr_acc[f], g_ts) or 999.0) <= 25.0): fn_loc25 += 1
        c_f1 = (2 * c_tp / (2 * c_tp + c_fp + c_fn)) if (2 * c_tp + c_fp + c_fn) > 0 else 0.0
        if len(pr_acc) == 0: zero_acc.append(cid)
        if len(pr_acc) < 8: lt8_acc.append(cid)
        if c_f1 < 0.5: low_f1_clips.append({"clip_id": cid, "cls": cls, "f1": round(c_f1, 3), "tp": c_tp, "fp": c_fp, "fn": c_fn})
    def _m(d: dict[str, int]) -> dict[str, Any]:
        p = d["tp"] / max(1, d["tp"] + d["fp"])
        r = d["tp"] / max(1, d["tp"] + d["fn"])
        f = 2 * d["tp"] / max(1, 2 * d["tp"] + d["fp"] + d["fn"])
        return {**d, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    iou = tp / max(1, tp + fp + fn)
    f1_loc25 = 2 * tp_loc25 / max(1, 2 * tp_loc25 + fp_loc25 + fn_loc25)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "iou": round(iou, 4),
        "f1_loc25": round(f1_loc25, 4),
        "by_classification": {k: _m(v) for k, v in by_cls.items()},
        "by_camera": {k: _m(v) for k, v in by_cam.items()},
        "n_zero_acc": len(zero_acc), "n_lt8_acc": len(lt8_acc),
        "n_low_f1_lt05": len(low_f1_clips), "worst_f1_clips": sorted(low_f1_clips, key=lambda x: x["f1"])[:15],
    }


def eval_bigru_pt_vs_trt_parity(
    clip_ids: list[str], manifests: dict[str, Any], det_root: Path, clf_pt: Any, clf_trt: Any,
    thresh: float = 0.75, few_points_fallback: bool = True,
) -> dict[str, Any]:
    prob_diffs, exact_clips, total_clips, agreed_frames, total_frames = [], 0, 0, 0, 0
    pt_times_ms, trt_times_ms = [], []
    for cid in clip_ids:
        man = manifests[cid]
        if man.get("classification") == "recording_error":
            continue
        w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
        r_pt = copy.deepcopy(man_mod.read_json(det_root / cid / "detections_v4.json"))
        r_trt = copy.deepcopy(r_pt)
        t0 = time.perf_counter()
        p_pt = run_deselect_v5(r_pt, (w, h), clf_pt, thresh=thresh, few_points_fallback=few_points_fallback)
        pt_times_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        p_trt = run_deselect_v5(r_trt, (w, h), clf_trt, thresh=thresh, few_points_fallback=few_points_fallback)
        trt_times_ms.append((time.perf_counter() - t1) * 1000.0)
        if len(p_pt) > 0:
            prob_diffs.extend(np.abs(p_pt - p_trt).tolist())
        m_pt = [bool(r.get("accepted")) for r in r_pt]
        m_trt = [bool(r.get("accepted")) for r in r_trt]
        total_clips += 1
        if m_pt == m_trt:
            exact_clips += 1
        total_frames += len(m_pt)
        agreed_frames += sum(a == b for a, b in zip(m_pt, m_trt))
    pt_tot = sum(pt_times_ms)
    trt_tot = sum(trt_times_ms)
    pt_mean = pt_tot / max(1, total_clips)
    trt_mean = trt_tot / max(1, total_clips)
    return {
        "n_clips": total_clips,
        "exact_mask_match_clips": exact_clips,
        "agreed_frames": agreed_frames,
        "total_frames": total_frames,
        "frame_agreement_rate": round(agreed_frames / max(1, total_frames), 6),
        "max_abs_prob_diff": round(float(max(prob_diffs)), 6) if prob_diffs else 0.0,
        "mean_abs_prob_diff": round(float(sum(prob_diffs) / len(prob_diffs)), 6) if prob_diffs else 0.0,
        "pt_total_ms": round(pt_tot, 2),
        "trt_total_ms": round(trt_tot, 2),
        "pt_mean_ms_per_clip": round(pt_mean, 3),
        "trt_mean_ms_per_clip": round(trt_mean, 3),
        "latency_diff_ms_per_clip": round(pt_mean - trt_mean, 3),
        "trt_speedup": round(pt_tot / max(1e-6, trt_tot), 3),
    }


def summarize_subset(rows: list[dict[str, Any]], pred_fn, gt_fn, status_fn) -> dict[str, Any]:
    errs, signed, w6, w12, n_ok, n_fail = [], [], 0, 0, 0, 0
    fails = {"no_fit": 0, "few_points": 0, "no_crossing": 0, "other": 0}
    for r in rows:
        gt_in = gt_fn(r)
        if gt_in is None:
            continue
        pred_in = pred_fn(r)
        st = status_fn(r)
        if st == "ok" and pred_in is not None and not math.isnan(float(pred_in)):
            ae = abs(float(pred_in) - float(gt_in))
            errs.append(ae)
            signed.append(float(pred_in) - float(gt_in))
            n_ok += 1
            if ae <= 6.0: w6 += 1
            if ae <= 12.0: w12 += 1
        else:
            n_fail += 1
            fails[st if st in fails else "other"] += 1
    return {
        "n_gt": n_ok + n_fail, "n_ok": n_ok, "n_failed": n_fail, "fail_reasons": fails,
        "mae": round(sum(errs) / len(errs), 3) if errs else None,
        "rmse": round(math.sqrt(sum(e * e for e in errs) / len(errs)), 3) if errs else None,
        "bias": round(sum(signed) / len(signed), 3) if signed else None,
        "median_err": round(statistics.median(errs), 3) if errs else None,
        "within_6in": w6, "within_12in": w12,
    }


def score_regime(
    name: str,
    clip_ids: list[str],
    manifests: dict[str, Any],
    records_fn,
    method_cfgs: list[dict[str, Any]],
) -> dict[str, Any]:
    prepared, recs_map = [], {}
    for cid in clip_ids:
        man = manifests[cid]
        if man.get("classification") == "recording_error":
            continue
        recs = records_fn(cid, man)
        recs_map[cid] = recs
        w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
        gt_p = CLIPS_DIR / cid / "ground_truth.json"
        gt = man_mod.read_json(gt_p) if gt_p.is_file() else {"gt_in": None}
        prepared.append({
            "clip_id": cid, "points": traj_mod.assemble(recs),
            "plane_doc": load_plane(man, cid), "gt": gt, "frame_size": [w, h],
        })

    res = suite_mod.run_suite(
        prepared, method_cfgs, triangulate_y=False, output_calibration="scale",
        single_view_flags=False, records_by_clip=recs_map,
    )
    planes_map = {c["clip_id"]: c["plane_doc"] for c in prepared if c.get("plane_doc") is not None}
    out_by_method = {}
    for m_idx, m_cfg in enumerate(method_cfgs):
        m_key = f"{m_cfg['method']}_{m_cfg['selection']}_n{m_cfg['n_points']}"
        rows = res["rows"]
        p_fn = lambda r, i=m_idx: r["runs"][i].get("score", {}).get("distance_in")
        g_fn = lambda r: r["gt"].get("gt_in")
        s_fn = lambda r, i=m_idx: r["runs"][i].get("score", {}).get("status")
        cam0_rows = [r for r in rows if "camera0" in r["clip_id"]]
        cam1_rows = [r for r in rows if "camera1" in r["clip_id"]]
        norm_rows = [r for r in rows if (manifests[r["clip_id"]].get("classification") or "normal") == "normal"]
        miss_rows = [r for r in rows if manifests[r["clip_id"]].get("classification") == "missing_frames"]

        jmp_p0 = suite_mod.summarize_jumps(rows, policy="prefer_cam0", planes=planes_map, triangulate_y=False, run_index=m_idx)
        jmp_tri = suite_mod.summarize_jumps(rows, policy="prefer_cam0", planes=planes_map, triangulate_y=True, run_index=m_idx)
        worst = []
        for r in rows:
            gt_in = g_fn(r)
            if gt_in is None: continue
            pr, st = p_fn(r), s_fn(r)
            err = abs(float(pr) - float(gt_in)) if (st == "ok" and pr is not None) else 9999.0
            worst.append({
                "clip_id": r["clip_id"], "cls": manifests[r["clip_id"]].get("classification") or "normal",
                "gt_in": gt_in, "pred_in": round(pr, 2) if pr is not None else None,
                "err_in": round(err, 2) if err < 9999 else None, "status": st,
            })
        worst.sort(key=lambda x: -(x["err_in"] if x["err_in"] is not None else 9999.0))
        out_by_method[m_key] = {
            "overall": summarize_subset(rows, p_fn, g_fn, s_fn),
            "normal_only": summarize_subset(norm_rows, p_fn, g_fn, s_fn),
            "missing_frames": summarize_subset(miss_rows, p_fn, g_fn, s_fn),
            "camera0": summarize_subset(cam0_rows, p_fn, g_fn, s_fn),
            "camera1": summarize_subset(cam1_rows, p_fn, g_fn, s_fn),
            "two_view_prefer_cam0": summarize_subset(
                jmp_p0["jumps"], lambda j: j.get("distance_in"), lambda j: j.get("gt_own_in"), lambda j: j.get("status")
            ),
            "two_view_triangulate_y": summarize_subset(
                jmp_tri["jumps"], lambda j: j.get("distance_in"), lambda j: j.get("gt_own_in"), lambda j: j.get("status")
            ),
            "top10_worst": worst[:10],
        }
    return out_by_method


def semi_oracle_records(cid: str, det_root: Path) -> list[dict[str, Any]]:
    gt_recs = man_mod.read_json(CLIPS_DIR / cid / "detections.json")
    gt_frames = {int(r.get("frame", i)) for i, r in enumerate(gt_recs) if r.get("accepted")}
    recs = copy.deepcopy(man_mod.read_json(det_root / cid / "detections_v4.json"))
    for i, r in enumerate(recs):
        f = int(r.get("frame", i))
        r["accepted"] = (f in gt_frames) and (r.get("tailset") is not None)
    return recs


def auto_records(
    cid: str, man: dict[str, Any], det_root: Path, clf: Any, thresh: float, few_points_fallback: bool
) -> list[dict[str, Any]]:
    w, h = int(man["meta"]["width"]), int(man["meta"]["height"])
    recs = copy.deepcopy(man_mod.read_json(det_root / cid / "detections_v4.json"))
    run_deselect_v5(recs, (w, h), clf, thresh=thresh, few_points_fallback=few_points_fallback)
    return recs


def main() -> int:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clip_ids = sorted(p.name for p in CLIPS_DIR.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    manifests = {cid: man_mod.read_json(CLIPS_DIR / cid / "manifest.json") for cid in clip_ids}

    clf_trt, trt_thresh = load_deselector(BIGRU_V5_PT, has_zed_sdk=HAS_ZED_SDK)
    clf_pt, pt_thresh = load_deselector(BIGRU_V5_PT, has_zed_sdk=False)
    print(f"Loaded {len(clip_ids)} clips. TRT={type(clf_trt).__name__}({trt_thresh}), PT={type(clf_pt).__name__}({pt_thresh})", flush=True)

    write_progress("phase1_detector", 0, 100, "Starting")
    p1_det = phase1_detector_audit(clip_ids, manifests)
    p1_det["pt_vs_trt_parity"] = pt_vs_trt_parity(clip_ids)

    thresholds = [0.50, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95]
    p1_desel: dict[str, Any] = {"bigru_pt_vs_trt_parity": {}, "by_model_and_source": {}}
    for src, det_root in [("PT", PT_DIR), ("TRT", TRT_DIR)]:
        p1_desel["bigru_pt_vs_trt_parity"][src] = eval_bigru_pt_vs_trt_parity(clip_ids, manifests, det_root, clf_pt, clf_trt)

    desel_grid = [(m_name, clf, src, dr, th, fb)
                  for m_name, clf in [("bigru_v5_trt", clf_trt), ("bigru_v5_pt", clf_pt)]
                  for src, dr in [("PT", PT_DIR), ("TRT", TRT_DIR)]
                  for fb in [True, False]
                  for th in (thresholds if (m_name == "bigru_v5_trt" and fb) else ([0.90] if not fb else [0.90]))]
    for step, (m_name, clf, src, dr, th, fb) in enumerate(desel_grid, 1):
        key = f"{m_name}__{src}__th{th:.2f}__fb{int(fb)}"
        write_progress("phase1_deselection", step, len(desel_grid), key)
        print(f"Phase 1 Deselection [{step}/{len(desel_grid)}]: {key}", flush=True)
        p1_desel["by_model_and_source"][key] = eval_deselection_metrics(clip_ids, manifests, dr, clf, thresh=th, few_points_fallback=fb)

    method_cfgs = [
        {"method": "traj_1_2", "selection": "all", "n_points": 20, "takeoff_prior": True, "fail_closed_routing": True},
        {"method": "traj_1_2", "selection": "flight_run_drop", "n_points": 20, "takeoff_prior": True, "fail_closed_routing": True},
        {"method": "traj_1_2", "selection": "linear_flight_inliers", "n_points": 20, "takeoff_prior": True, "fail_closed_routing": True},
        {"method": "traj_1_2", "selection": "poly_t_inliers", "n_points": 20, "takeoff_prior": True, "fail_closed_routing": True},
        {"method": "arc_2d", "selection": "flight_run_drop", "n_points": 20, "takeoff_prior": True, "fail_closed_routing": True},
        {"method": "traj_time_2d", "selection": "flight_run_drop", "n_points": 20, "takeoff_prior": True, "fail_closed_routing": True},
    ]

    regimes: list[tuple[str, Any]] = [
        ("Oracle", lambda cid, m: man_mod.read_json(CLIPS_DIR / cid / "detections.json")),
        ("SemiOracle_PT", lambda cid, m: semi_oracle_records(cid, PT_DIR)),
        ("SemiOracle_TRT", lambda cid, m: semi_oracle_records(cid, TRT_DIR)),
        ("Auto_v5_TRT_det_TRT_bigru_fb1", lambda cid, m: auto_records(cid, m, TRT_DIR, clf_trt, 0.75, True)),
        ("Auto_v5_TRT_det_PT_bigru_fb1", lambda cid, m: auto_records(cid, m, TRT_DIR, clf_pt, 0.75, True)),
        ("Auto_v5_PT_det_TRT_bigru_fb1", lambda cid, m: auto_records(cid, m, PT_DIR, clf_trt, 0.75, True)),
        ("Auto_v5_PT_det_PT_bigru_fb1", lambda cid, m: auto_records(cid, m, PT_DIR, clf_pt, 0.75, True)),
        ("Auto_v5_TRT_det_TRT_bigru_fb0", lambda cid, m: auto_records(cid, m, TRT_DIR, clf_trt, 0.75, False)),
        ("Auto_v5_PT_det_PT_bigru_fb0", lambda cid, m: auto_records(cid, m, PT_DIR, clf_pt, 0.75, False)),
    ]

    p2_scoring: dict[str, Any] = {}
    for r_idx, (r_name, rec_fn) in enumerate(regimes, 1):
        write_progress("phase2_scoring", r_idx, len(regimes), r_name)
        print(f"Phase 2 Scoring [{r_idx}/{len(regimes)}]: {r_name}", flush=True)
        p2_scoring[r_name] = score_regime(r_name, clip_ids, manifests, rec_fn, method_cfgs)

    report = {
        "n_clips_total": len(clip_ids),
        "elapsed_sec": round(time.time() - t0, 2),
        "phase1_detector": p1_det,
        "phase1_deselection": p1_desel,
        "phase2_scoring": p2_scoring,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_progress("done", 1, 1, f"Completed in {report['elapsed_sec']}s")
    print(f"DONE in {report['elapsed_sec']}s -> {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
