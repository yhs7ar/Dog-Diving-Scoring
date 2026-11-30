"""Tune and evaluate 4 new deselection methods (v3) on Dog-Diving-Scoring."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Callable

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_fscore_support

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v2"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v3"))

from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from methods_dp_irls import irls_parabolic_deselect, viterbi_dp_deselect
from tcn_model import TCNDeselector, train_tcn
from two_view_consistency import two_view_consistency_deselect
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.scoring import two_view

CLIPS_DIR = ROOT / "analyzed-clips"
PLANES_DIR = ROOT / "planes"
SPLITS_PATH = ROOT / "out" / "ml_deselection" / "splits.json"
RF_REPORT_PATH = ROOT / "out" / "ml_deselection" / "report.json"
V2_REPORT_PATH = ROOT / "out" / "ml_deselection_v2" / "report_v2.json"
BASELINE_PATH = CLIPS_DIR / "results" / "2026-11-27T20-00-32.json"
OUT_DIR = ROOT / "out" / "ml_deselection_v3"

PIPELINE_V2_CFG = {
    "method": "traj_1_2",
    "selection": "flight_run_drop",
    "n_points": 20,
    "takeoff_prior": True,
}


def load_frame_size(clip_dir: pathlib.Path) -> tuple[int, int]:
    m_path = clip_dir / "manifest.json"
    if m_path.exists():
        m = json.loads(m_path.read_text(encoding="utf-8"))
        meta = m.get("meta", {})
        w = meta.get("width") or meta.get("frame_width")
        h = meta.get("height") or meta.get("frame_height")
        if w and h:
            return int(w), int(h)
    return (960, 600)


def load_plane_doc(clip_dir: pathlib.Path, cid: str) -> dict[str, Any] | None:
    m_path = clip_dir / "manifest.json"
    setup_id = None
    if m_path.exists():
        setup_id = json.loads(m_path.read_text(encoding="utf-8")).get("plane", {}).get("setup_id")
    p_path = (PLANES_DIR / f"{setup_id}.pool.json") if setup_id else (clip_dir / "plane.json")
    if not p_path.exists():
        cam = two_view.camera_of(cid)
        matches = sorted(PLANES_DIR.glob(f"{cam}_*.pool.json"))
        p_path = matches[0] if matches else (clip_dir / "plane.json")
    return json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None


def eval_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {"precision": float(p), "recall": float(r), "f1": float(f1), "f2": float(f2), "cm": cm}


def collect_clips_v3(clip_ids: list[str]) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, dict[str, Any]]]:
    seqs = []
    raw_data: dict[str, dict[str, Any]] = {}
    for cid in clip_ids:
        cdir = CLIPS_DIR / cid
        dets = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        fsize = load_frame_size(cdir)
        plane_doc = load_plane_doc(cdir, cid)
        orig_idx, X = extract_clip_features_v2(dets, fsize)
        if len(orig_idx) > 0:
            y = np.array([1 if dets[i].get("accepted") is True else 0 for i in orig_idx], dtype=np.int32)
            seqs.append((X, y))
        raw_data[cid] = {"dets": dets, "gt": gt, "fsize": fsize, "plane_doc": plane_doc}
    return seqs, raw_data


def eval_mask_fn(
    clip_ids: list[str],
    raw_data: dict[str, dict[str, Any]],
    mask_fn: Callable[[str, list[dict[str, Any]], tuple[int, int], dict[str, Any] | None], tuple[list[int], np.ndarray]],
) -> dict[str, Any]:
    y_true_all, y_pred_all = [], []
    for cid in clip_ids:
        d = raw_data[cid]
        orig_idx, keep = mask_fn(cid, d["dets"], d["fsize"], d["plane_doc"])
        if len(orig_idx) == 0:
            continue
        y_t = np.array([1 if d["dets"][i].get("accepted") is True else 0 for i in orig_idx], dtype=np.int32)
        y_true_all.append(y_t)
        y_pred_all.append(keep.astype(np.int32))
    return eval_binary_metrics(np.concatenate(y_true_all), np.concatenate(y_pred_all))


def run_suite_with_fn(
    clip_ids: list[str],
    raw_data: dict[str, dict[str, Any]],
    mask_fn: Callable[[str, list[dict[str, Any]], tuple[int, int], dict[str, Any] | None], tuple[list[int], np.ndarray]] | None,
) -> dict[str, Any]:
    clips = []
    recs_by_clip: dict[str, list[dict[str, Any]]] = {}
    for cid in clip_ids:
        d = raw_data[cid]
        dets = [dict(r) for r in d["dets"]]
        if mask_fn is not None:
            orig_idx, keep = mask_fn(cid, dets, d["fsize"], d["plane_doc"])
            for idx, k in zip(orig_idx, keep):
                dets[idx]["accepted"] = bool(k)
        pts = []
        for r in dets:
            if r.get("accepted") is not True:
                continue
            kp = _F.keypoint(r)
            if kp is None:
                continue
            pts.append({
                "frame": int(r["frame"]),
                "x": float(kp[0]),
                "y": float(kp[1]),
                "kp_conf": float(kp[2]) if len(kp) > 2 else 0.0,
            })
        clips.append({
            "clip_id": cid,
            "points": pts,
            "plane_doc": d["plane_doc"],
            "gt": d["gt"],
            "frame_size": list(d["fsize"]),
        })
        recs_by_clip[cid] = dets
    return suite.run_suite(
        clips,
        [PIPELINE_V2_CFG],
        output_calibration="scale",
        single_view_flags=True,
        records_by_clip=recs_by_clip,
    )


def summarize_baseline_on_test(test_ids: list[str]) -> dict[str, Any]:
    b_doc = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    b_rows = {r["clip_id"]: r["runs"][0] for r in b_doc["rows"]}
    errs = [b_rows[c]["score_error_in"] for c in test_ids if c in b_rows and b_rows[c].get("score_error_in") is not None]
    arr = np.array(errs, dtype=np.float64)
    return {
        "n_ok": len(errs),
        "n_total": len(test_ids),
        "mean_in": float(arr.mean()) if len(arr) else None,
        "median_in": float(np.median(arr)) if len(arr) else None,
        "le_6_in": int((arr <= 6.0).sum()) if len(arr) else 0,
        "per_clip": {c: b_rows[c].get("score_error_in") for c in test_ids if c in b_rows},
    }


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    b_ok = splits["b_ok"]
    train_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["train_jumps"])]
    val_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["val_jumps"])]
    test_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["test_jumps"])]
    extra_train = splits["extra_train_clips"]

    seq_tr, _ = collect_clips_v3(train_ok)
    seq_tr_ext, _ = collect_clips_v3(train_ok + extra_train)
    seq_va, val_raw = collect_clips_v3(val_ok)
    seq_te, test_raw = collect_clips_v3(test_ok)

    # 1. Tune Viterbi DP on val
    best_dp = None
    for gp in (0.04, 0.08, 0.15):
        for rp in (1.5, 2.5, 4.0):
            for ap in (6.0, 12.0, 20.0):
                fn = lambda cid, dets, fs, p, gp=gp, rp=rp, ap=ap: viterbi_dp_deselect(
                    dets, fs, gap_penalty=gp, rev_penalty=rp, accel_penalty=ap
                )
                m = eval_mask_fn(val_ok, val_raw, fn)
                if best_dp is None or (m["f2"], m["f1"]) > (best_dp["metrics"]["f2"], best_dp["metrics"]["f1"]):
                    best_dp = {"params": {"gap_penalty": gp, "rev_penalty": rp, "accel_penalty": ap}, "metrics": m, "fn": fn}

    # 2. Tune IRLS on val
    best_irls = None
    for loss, cs in [("tukey", 3.5), ("tukey", 4.685), ("tukey", 6.0), ("huber", 1.345), ("huber", 2.0)]:
        for wt in (0.1, 0.25, 0.4, 0.5):
            fn = lambda cid, dets, fs, p, loss=loss, cs=cs, wt=wt: irls_parabolic_deselect(
                dets, fs, loss=loss, c_scale=cs, weight_thresh=wt
            )
            m = eval_mask_fn(val_ok, val_raw, fn)
            if best_irls is None or (m["f2"], m["f1"]) > (best_irls["metrics"]["f2"], best_irls["metrics"]["f1"]):
                best_irls = {"params": {"loss": loss, "c_scale": cs, "weight_thresh": wt}, "metrics": m, "fn": fn}

    # 3. Train & tune 1D-CNN / TCN on train / train+extra -> val
    best_tcn = None
    for use_ext, s_tr in [(False, seq_tr), (True, seq_tr_ext)]:
        tcn_model, _ = train_tcn(s_tr, seq_va, in_dim=len(FEATURE_NAMES_V2), seed=42)
        va_probs_list = [tcn_model.predict_clip_probs(x) for x, _ in seq_va]
        y_va_all = np.concatenate([y for _, y in seq_va])
        probs_va_all = np.concatenate(va_probs_list)
        for th in np.linspace(0.15, 0.85, 29):
            m = eval_binary_metrics(y_va_all, (probs_va_all >= th).astype(np.int32))
            if best_tcn is None or (m["f2"], m["f1"]) > (best_tcn["metrics"]["f2"], best_tcn["metrics"]["f1"]):
                best_tcn = {"use_extra": use_ext, "thresh": float(th), "metrics": m, "model": tcn_model}

    torch.save({
        "state_dict": best_tcn["model"].model.state_dict(),
        "mean": best_tcn["model"].mean,
        "std": best_tcn["model"].std,
        "thresh": best_tcn["thresh"],
        "use_extra": best_tcn["use_extra"],
    }, OUT_DIR / "tcn.pt")

    tcn_fn = lambda cid, dets, fs, p: (
        lambda orig_idx, X: (orig_idx, best_tcn["model"].predict_clip_probs(X) >= best_tcn["thresh"]) if len(orig_idx) else ([], np.zeros(0, dtype=bool))
    )(*extract_clip_features_v2(dets, fs))

    # 4. Tune Cross-Camera Two-View Consistency on val
    def _partner(cid: str, raw: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
        jid = two_view.jump_id_of(cid)
        cam = two_view.camera_of(cid)
        other_cam = "camera1" if cam == "camera0" else "camera0"
        other_cid = f"{jid}_{other_cam}"
        if other_cid in raw:
            return raw[other_cid]["dets"], raw[other_cid]["plane_doc"]
        return None, None

    best_tv = None
    for md in (1.5, 2.5, 3.5, 4.5, 6.0, 8.0):
        fn = lambda cid, dets, fs, p, md=md, raw=val_raw: two_view_consistency_deselect(
            dets, p, *_partner(cid, raw), max_dist_ft=md
        )
        m = eval_mask_fn(val_ok, val_raw, fn)
        if best_tv is None or (m["f2"], m["f1"]) > (best_tv["metrics"]["f2"], best_tv["metrics"]["f1"]):
            best_tv = {"params": {"max_dist_ft": md}, "metrics": m, "fn": fn}

    tv_test_fn = lambda cid, dets, fs, p: two_view_consistency_deselect(
        dets, p, *_partner(cid, test_raw), max_dist_ft=best_tv["params"]["max_dist_ft"]
    )

    # Evaluate on test
    methods = {
        "viterbi_dp": best_dp["fn"],
        "irls_parabolic": best_irls["fn"],
        "tcn_1d": tcn_fn,
        "two_view_epipolar": tv_test_fn,
    }
    test_point_metrics = {name: eval_mask_fn(test_ok, test_raw, fn) for name, fn in methods.items()}
    gt_suite = run_suite_with_fn(test_ok, test_raw, None)
    suites = {name: run_suite_with_fn(test_ok, test_raw, fn) for name, fn in methods.items()}

    def _m1_summary(s: dict[str, Any]) -> dict[str, Any]:
        return s["M1"]["vs_gt"]

    def _jump_summary(s: dict[str, Any]) -> dict[str, Any]:
        return s["jump"]["vs_gt0"]

    def _per_clip_err(s: dict[str, Any]) -> dict[str, Any]:
        return {r["clip_id"]: r["runs"][0].get("score_error_in") for r in s["rows"]}

    report = {
        "val_best": {
            "viterbi_dp": {"params": best_dp["params"], "metrics": best_dp["metrics"]},
            "irls_parabolic": {"params": best_irls["params"], "metrics": best_irls["metrics"]},
            "tcn_1d": {"use_extra": best_tcn["use_extra"], "thresh": best_tcn["thresh"], "metrics": best_tcn["metrics"]},
            "two_view_epipolar": {"params": best_tv["params"], "metrics": best_tv["metrics"]},
        },
        "test_point_metrics": test_point_metrics,
        "test_gt_M1": _m1_summary(gt_suite),
        "test_gt_jump": _jump_summary(gt_suite),
        "test_baseline": summarize_baseline_on_test(test_ok),
        "test_M1": {k: _m1_summary(v) for k, v in suites.items()},
        "test_jump": {k: _jump_summary(v) for k, v in suites.items()},
        "per_clip_errors": {
            "gt": _per_clip_err(gt_suite),
            **{k: _per_clip_err(v) for k, v in suites.items()},
        },
    }
    (OUT_DIR / "report_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TEST POINT METRICS ===")
    for name, m in test_point_metrics.items():
        print(f"{name:20s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} F2={m['f2']:.3f} CM={m['cm']}")

    print("\n=== TEST DOWNSTREAM M1 & JUMP ===")
    print(f"{'gt':20s} n_ok={report['test_gt_M1']['n_ok']}/{report['test_gt_M1']['n_total']} mean={report['test_gt_M1']['mean']:.2f} med={report['test_gt_M1']['median']:.2f} <=6={report['test_gt_M1']['le_6']}")
    b = report["test_baseline"]
    print(f"{'baseline_20-00-32':20s} n_ok={b['n_ok']}/{b['n_total']} mean={b['mean_in']:.2f} med={b['median_in']:.2f} <=6={b['le_6_in']}")
    for name in methods:
        m1 = report["test_M1"][name]
        jmp = report["test_jump"][name]
        print(f"{name:20s} n_ok={m1['n_ok']}/{m1['n_total']} mean={m1['mean']:.2f} med={m1['median']:.2f} <=6={m1['le_6']} | jump n_ok={jmp['n_ok']}/{jmp['n_total']} mean={jmp['mean']:.2f}")


if __name__ == "__main__":
    main()
