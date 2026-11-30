"""Train, ablate, tune, and evaluate 3 deselection models (v2) on Dog-Diving-Scoring."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, fbeta_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v2"))

from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from seq_model import SequenceDeselector, train_bigru
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.scoring import two_view

CLIPS_DIR = ROOT / "analyzed-clips"
PLANES_DIR = ROOT / "planes"
SPLITS_PATH = ROOT / "out" / "ml_deselection" / "splits.json"
RF_REPORT_PATH = ROOT / "out" / "ml_deselection" / "report.json"
BASELINE_PATH = CLIPS_DIR / "results" / "2026-11-27T20-00-32.json"
OUT_DIR = ROOT / "out" / "ml_deselection_v2"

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


def collect_clips_v2(
    clip_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], list[str]]:
    Xs, ys, seqs, cids = [], [], [], []
    for cid in clip_ids:
        cdir = CLIPS_DIR / cid
        dets = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        fsize = load_frame_size(cdir)
        orig_idx, X = extract_clip_features_v2(dets, fsize)
        if len(orig_idx) == 0:
            continue
        y = np.array([1 if dets[i].get("accepted") is True else 0 for i in orig_idx], dtype=np.int32)
        Xs.append(X)
        ys.append(y)
        seqs.append((X, y))
        cids.append(cid)
    return np.vstack(Xs), np.concatenate(ys), seqs, cids


def eval_point_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float) -> dict[str, Any]:
    y_pred = (y_prob >= thresh).astype(np.int32)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "f2": float(f2),
        "cm": cm,
        "thresh": float(thresh),
    }


def tune_threshold_f2(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    return max(
        (eval_point_metrics(y_true, y_prob, float(t)) for t in np.linspace(0.15, 0.85, 29)),
        key=lambda d: (round(d["f2"], 4), round(d["f1"], 4), d["recall"]),
    )


def prepare_suite_clips_v2(
    clip_ids: list[str],
    mode: str,
    model: Any = None,
    thresh: float = 0.5,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Prepare clips for ``suite.run_suite`` under 'gt', 'tabular', or 'seq'."""
    clips = []
    recs_by_clip: dict[str, list[dict]] = {}

    for cid in clip_ids:
        cdir = CLIPS_DIR / cid
        dets = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        m_path = cdir / "manifest.json"
        setup_id = None
        if m_path.exists():
            setup_id = json.loads(m_path.read_text(encoding="utf-8")).get("plane", {}).get("setup_id")
        p_path = (PLANES_DIR / f"{setup_id}.pool.json") if setup_id else (cdir / "plane.json")
        if not p_path.exists():
            cam = two_view.camera_of(cid)
            matches = sorted(PLANES_DIR.glob(f"{cam}_*.pool.json"))
            p_path = matches[0] if matches else (cdir / "plane.json")
        plane_doc = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None
        fsize = load_frame_size(cdir)

        if mode in ("tabular", "seq"):
            orig_idx, X = extract_clip_features_v2(dets, fsize)
            if len(orig_idx) > 0:
                if mode == "seq":
                    probs = model.predict_clip_probs(X)
                else:
                    probs = model.predict_proba(X)[:, 1]
                for idx, prob in zip(orig_idx, probs):
                    dets[idx]["accepted"] = bool(prob >= thresh)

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
            "plane_doc": plane_doc,
            "gt": gt,
            "frame_size": list(fsize),
        })
        recs_by_clip[cid] = dets
    return clips, recs_by_clip


def run_v2(clip_ids: list[str], mode: str, model: Any = None, thresh: float = 0.5) -> dict[str, Any]:
    clips, recs = prepare_suite_clips_v2(clip_ids, mode, model=model, thresh=thresh)
    return suite.run_suite(
        clips,
        [PIPELINE_V2_CFG],
        output_calibration="scale",
        single_view_flags=True,
        records_by_clip=recs,
    )


def summarize_baseline_on_test(test_ids: list[str]) -> dict[str, Any]:
    """Extract M1 and per-clip errors on ``test_ids`` from 2026-11-27T20-00-32.json."""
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

    print(f"Splits: train={len(train_ok)}, val={len(val_ok)}, test={len(test_ok)}, extra={len(extra_train)}")

    X_tr, y_tr, seq_tr, _ = collect_clips_v2(train_ok)
    X_tr_ext, y_tr_ext, seq_tr_ext, _ = collect_clips_v2(train_ok + extra_train)
    X_va, y_va, seq_va, _ = collect_clips_v2(val_ok)
    X_te, y_te, seq_te, _ = collect_clips_v2(test_ok)
    print(f"Points: tr={len(y_tr)}, tr+ext={len(y_tr_ext)}, va={len(y_va)}, te={len(y_te)}")

    # --- Model 1: Physics-Informed Hybrid (RANSAC + LogReg / HGB) ---
    m1_candidates = []
    for use_ext, (X_t, y_t) in [(False, (X_tr, y_tr)), (True, (X_tr_ext, y_tr_ext))]:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42))
        lr.fit(X_t, y_t)
        m1_candidates.append(("logreg", use_ext, lr, tune_threshold_f2(y_va, lr.predict_proba(X_va)[:, 1])))

        hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=42)
        hgb.fit(X_t, y_t)
        m1_candidates.append(("hgb", use_ext, hgb, tune_threshold_f2(y_va, hgb.predict_proba(X_va)[:, 1])))

    m1_name, m1_ext, m1_model, m1_val = max(m1_candidates, key=lambda c: (round(c[3]["f2"], 4), round(c[3]["f1"], 4)))
    print(f"\n[Model 1: Physics-Informed Hybrid] best={m1_name} extra={m1_ext} val_F2={m1_val['f2']:.4f} @ t={m1_val['thresh']:.2f}")
    joblib.dump({"model": m1_model, "thresh": m1_val["thresh"], "features": FEATURE_NAMES_V2}, OUT_DIR / "physics_hybrid.joblib")

    # --- Model 2: Tuned GBDT (HistGradientBoostingClassifier + class_weight + F2) ---
    m2_candidates = []
    for use_ext, (X_t, y_t) in [(False, (X_tr, y_tr)), (True, (X_tr_ext, y_tr_ext))]:
        for max_depth in (4, 6, 8):
            for lr_rate in (0.03, 0.05, 0.1):
                for min_leaf in (5, 15):
                    gbdt = HistGradientBoostingClassifier(
                        max_iter=300,
                        max_depth=max_depth,
                        learning_rate=lr_rate,
                        min_samples_leaf=min_leaf,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        random_state=42,
                    )
                    gbdt.fit(X_t, y_t)
                    val_m = tune_threshold_f2(y_va, gbdt.predict_proba(X_va)[:, 1])
                    m2_candidates.append(((max_depth, lr_rate, min_leaf), use_ext, gbdt, val_m))

    m2_cfg, m2_ext, m2_model, m2_val = max(m2_candidates, key=lambda c: (round(c[3]["f2"], 4), round(c[3]["f1"], 4)))
    print(f"[Model 2: Tuned GBDT] best_cfg={m2_cfg} extra={m2_ext} val_F2={m2_val['f2']:.4f} @ t={m2_val['thresh']:.2f}")
    joblib.dump({"model": m2_model, "thresh": m2_val["thresh"], "features": FEATURE_NAMES_V2}, OUT_DIR / "tuned_gbdt.joblib")


    # --- Model 3: Sequence Model (PyTorch Bi-GRU) ---
    m3_candidates = []
    for use_ext, s_tr in [(False, seq_tr), (True, seq_tr_ext)]:
        seq_model, _ = train_bigru(s_tr, seq_va, in_dim=len(FEATURE_NAMES_V2), epochs=60, seed=42)
        p_va_seq = np.concatenate([seq_model.predict_clip_probs(x) for x, _ in seq_va])
        val_m = tune_threshold_f2(y_va, p_va_seq)
        m3_candidates.append((use_ext, seq_model, val_m))

    m3_ext, m3_model, m3_val = max(m3_candidates, key=lambda c: (round(c[2]["f2"], 4), round(c[2]["f1"], 4)))
    print(f"[Model 3: PyTorch Bi-GRU] extra={m3_ext} val_F2={m3_val['f2']:.4f} @ t={m3_val['thresh']:.2f}")
    torch.save(
        {"state_dict": m3_model.model.state_dict(), "mean": m3_model.mean, "std": m3_model.std, "thresh": m3_val["thresh"]},
        OUT_DIR / "bigru.pt",
    )

    # --- Test Set Evaluation ---
    p_te_m1 = m1_model.predict_proba(X_te)[:, 1]
    p_te_m2 = m2_model.predict_proba(X_te)[:, 1]
    p_te_m3 = np.concatenate([m3_model.predict_clip_probs(x) for x, _ in seq_te])

    te_pt = {
        "physics_hybrid": eval_point_metrics(y_te, p_te_m1, m1_val["thresh"]),
        "tuned_gbdt": eval_point_metrics(y_te, p_te_m2, m2_val["thresh"]),
        "bigru_seq": eval_point_metrics(y_te, p_te_m3, m3_val["thresh"]),
    }

    res_m1 = run_v2(test_ok, "tabular", model=m1_model, thresh=m1_val["thresh"])
    res_m2 = run_v2(test_ok, "tabular", model=m2_model, thresh=m2_val["thresh"])
    res_m3 = run_v2(test_ok, "seq", model=m3_model, thresh=m3_val["thresh"])
    res_gt = run_v2(test_ok, "gt")

    rf_report = json.loads(RF_REPORT_PATH.read_text(encoding="utf-8"))
    baseline_te = summarize_baseline_on_test(test_ok)

    gt_rows = {r["clip_id"]: r["runs"][0] for r in res_gt["rows"]}
    per_clip_cmp: dict[str, dict[str, Any]] = {}
    for cid in test_ok:
        per_clip_cmp[cid] = {
            "gt": gt_rows[cid].get("score_error_in"),
            "baseline_20_00_32": baseline_te["per_clip"].get(cid),
            "physics_hybrid": next(r["runs"][0].get("score_error_in") for r in res_m1["rows"] if r["clip_id"] == cid),
            "tuned_gbdt": next(r["runs"][0].get("score_error_in") for r in res_m2["rows"] if r["clip_id"] == cid),
            "bigru_seq": next(r["runs"][0].get("score_error_in") for r in res_m3["rows"] if r["clip_id"] == cid),
        }

    report = {
        "val_best": {"physics_hybrid": m1_val, "tuned_gbdt": m2_val, "bigru_seq": m3_val},
        "test_point_metrics": te_pt,
        "test_end_to_end": {
            "physics_hybrid": {"M1": res_m1["M1"]["vs_gt"], "jump": res_m1["jump"]["vs_gt0"]},
            "tuned_gbdt": {"M1": res_m2["M1"]["vs_gt"], "jump": res_m2["jump"]["vs_gt0"]},
            "bigru_seq": {"M1": res_m3["M1"]["vs_gt"], "jump": res_m3["jump"]["vs_gt0"]},
            "gt_labels": {"M1": res_gt["M1"]["vs_gt"], "jump": res_gt["jump"]["vs_gt0"]},
            "rf_baseline": {"M1": rf_report["test_ml_M1"], "jump": rf_report["test_ml_jump"]},
            "baseline_2026_11_27T20_00_32": baseline_te,
        },
        "per_clip_test_errors_in": per_clip_cmp,
    }
    (OUT_DIR / "report_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved report_v2.json successfully.")


if __name__ == "__main__":
    main()
