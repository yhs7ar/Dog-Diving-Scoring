"""Train, ablate, tune, and evaluate ML per-point deselection on Dog-Diving-Scoring."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))

from features_ml import FEATURE_NAMES, extract_clip_features
from test_bench import deselection, suite
from test_bench.deselection import features as _F
from test_bench.scoring import two_view

CLIPS_DIR = ROOT / "analyzed-clips"
PLANES_DIR = ROOT / "planes"
BASELINE_PATH = CLIPS_DIR / "results" / "2026-11-27T20-00-32.json"
OUT_DIR = ROOT / "out" / "ml_deselection"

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


def build_splits(seed: int = 42) -> dict[str, Any]:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    b_ok = {
        r["clip_id"]
        for r in baseline["rows"]
        if r["runs"][0]["score"]["status"] == "ok" and r["runs"][0]["score_error_in"] is not None
    }

    ok_jumps = sorted({two_view.jump_id_of(cid) for cid in b_ok})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ok_jumps))
    n_train = int(round(0.70 * len(ok_jumps)))
    n_val = int(round(0.15 * len(ok_jumps)))
    train_jumps = {ok_jumps[i] for i in perm[:n_train]}
    val_jumps = {ok_jumps[i] for i in perm[n_train : n_train + n_val]}
    test_jumps = {ok_jumps[i] for i in perm[n_train + n_val :]}

    extra_train_clips: list[str] = []
    for d in sorted(CLIPS_DIR.iterdir()):
        if not d.is_dir() or d.name == "results" or d.name in b_ok:
            continue
        gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
        if gt.get("gt_in") is not None:
            continue
        dets = json.loads((d / "detections.json").read_text(encoding="utf-8"))
        pts = [r for r in dets if r.get("tailset") or r.get("nose")]
        n_acc = sum(1 for r in pts if r.get("accepted") is True)
        if len(pts) > 0 and n_acc >= 1:
            jid = two_view.jump_id_of(d.name)
            if jid not in test_jumps and jid not in val_jumps:
                extra_train_clips.append(d.name)

    return {
        "b_ok": sorted(b_ok),
        "train_jumps": sorted(train_jumps),
        "val_jumps": sorted(val_jumps),
        "test_jumps": sorted(test_jumps),
        "extra_train_clips": sorted(extra_train_clips),
    }


def collect_points(clip_ids: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    Xs, ys, cids = [], [], []
    for cid in clip_ids:
        cdir = CLIPS_DIR / cid
        dets = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        fsize = load_frame_size(cdir)
        orig_idx, X = extract_clip_features(dets, fsize)
        if len(orig_idx) == 0:
            continue
        y = np.array([1 if dets[i].get("accepted") is True else 0 for i in orig_idx], dtype=np.int32)
        Xs.append(X)
        ys.append(y)
        cids.extend([cid] * len(orig_idx))
    return np.vstack(Xs), np.concatenate(ys), cids


def eval_point_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float) -> dict[str, Any]:
    y_pred = (y_prob >= thresh).astype(np.int32)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {"precision": float(p), "recall": float(r), "f1": float(f1), "cm": cm, "thresh": float(thresh)}


def prepare_suite_clips(
    clip_ids: list[str],
    mode: str,
    model: Any = None,
    thresh: float = 0.5,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Prepare clips for ``suite.run_suite`` under 'gt', 'shipped', or 'ml' deselection."""
    clips = []
    recs_by_clip: dict[str, list[dict]] = {}
    shipped = deselection.shipped_rules() if mode == "shipped" else None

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

        if mode == "ml":
            orig_idx, X = extract_clip_features(dets, fsize)
            if len(orig_idx) > 0:
                probs = model.predict_proba(X)[:, 1]
                for idx, prob in zip(orig_idx, probs):
                    dets[idx]["accepted"] = bool(prob >= thresh)
        elif mode == "shipped":
            for rec in dets:
                if rec.get("tailset") or rec.get("nose"):
                    rec["accepted"] = True
            dets = deselection.apply_rules(dets, shipped, frame_size=fsize, plane_doc=plane_doc)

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
    clips, recs = prepare_suite_clips(clip_ids, mode, model=model, thresh=thresh)
    return suite.run_suite(
        clips,
        [PIPELINE_V2_CFG],
        output_calibration="scale",
        single_view_flags=True,
        records_by_clip=recs,
    )


def main() -> None:
    splits = build_splits(seed=42)
    (OUT_DIR / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    b_ok = splits["b_ok"]
    train_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["train_jumps"])]
    val_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["val_jumps"])]
    test_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["test_jumps"])]
    extra_train = splits["extra_train_clips"]

    print(f"Splits (n_ok={len(b_ok)}): train={len(train_ok)}, val={len(val_ok)}, test={len(test_ok)}, extra_train={len(extra_train)}")

    X_tr, y_tr, _ = collect_points(train_ok)
    X_tr_ext, y_tr_ext, _ = collect_points(train_ok + extra_train)
    X_va, y_va, _ = collect_points(val_ok)
    X_te, y_te, _ = collect_points(test_ok)
    print(f"Points: train={len(y_tr)} (pos={y_tr.sum()}), train+extra={len(y_tr_ext)} (pos={y_tr_ext.sum()}), val={len(y_va)} (pos={y_va.sum()}), test={len(y_te)} (pos={y_te.sum()})")

    # 1. Ablation: train with vs without extra non-gt_in clips
    rf_base = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_base.fit(X_tr, y_tr)
    p_va_base = rf_base.predict_proba(X_va)[:, 1]

    rf_ext = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_ext.fit(X_tr_ext, y_tr_ext)
    p_va_ext = rf_ext.predict_proba(X_va)[:, 1]

    # HGB baseline
    hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42)
    hgb.fit(X_tr, y_tr)
    p_va_hgb = hgb.predict_proba(X_va)[:, 1]

    best_t_base = max((eval_point_metrics(y_va, p_va_base, t) for t in np.linspace(0.2, 0.8, 25)), key=lambda d: (round(d["f1"], 4), d["recall"]))
    best_t_ext = max((eval_point_metrics(y_va, p_va_ext, t) for t in np.linspace(0.2, 0.8, 25)), key=lambda d: (round(d["f1"], 4), d["recall"]))
    best_t_hgb = max((eval_point_metrics(y_va, p_va_hgb, t) for t in np.linspace(0.2, 0.8, 25)), key=lambda d: (round(d["f1"], 4), d["recall"]))

    print(f"\nVal F1 (RF base): {best_t_base['f1']:.4f} @ thresh={best_t_base['thresh']:.2f}")
    print(f"Val F1 (RF +extra): {best_t_ext['f1']:.4f} @ thresh={best_t_ext['thresh']:.2f}")
    print(f"Val F1 (HGB base): {best_t_hgb['f1']:.4f} @ thresh={best_t_hgb['thresh']:.2f}")

    use_extra = best_t_ext["f1"] > best_t_base["f1"]
    best_model = rf_ext if use_extra else rf_base
    best_thresh = best_t_ext["thresh"] if use_extra else best_t_base["thresh"]
    if best_t_hgb["f1"] > max(best_t_base["f1"], best_t_ext["f1"]):
        best_model = hgb
        best_thresh = best_t_hgb["thresh"]

    joblib.dump({"model": best_model, "thresh": best_thresh, "features": FEATURE_NAMES}, OUT_DIR / "model.joblib")

    # 2. Test point-level metrics
    p_te = best_model.predict_proba(X_te)[:, 1]
    te_pt_metrics = eval_point_metrics(y_te, p_te, best_thresh)
    print(f"\nTest Point Metrics: P={te_pt_metrics['precision']:.4f}, R={te_pt_metrics['recall']:.4f}, F1={te_pt_metrics['f1']:.4f}, CM={te_pt_metrics['cm']}")

    # Top feature importances
    if hasattr(best_model, "feature_importances_"):
        imps = sorted(zip(FEATURE_NAMES, best_model.feature_importances_), key=lambda x: -x[1])
        print("\nTop 10 Feature Importances:")
        for name, val in imps[:10]:
            print(f"  {name}: {val:.4f}")

    # 3. End-to-end pipeline_v2 evaluation on test_ok
    res_ml_te = run_v2(test_ok, "ml", model=best_model, thresh=best_thresh)
    res_gt_te = run_v2(test_ok, "gt")
    print("\n--- Test Split End-to-End (pipeline_v2) ---")
    print("ML M1:", res_ml_te["M1"]["vs_gt"])
    print("ML jump:", res_ml_te["jump"]["vs_gt0"])
    print("GT-labels M1:", res_gt_te["M1"]["vs_gt"])
    print("GT-labels jump:", res_gt_te["jump"]["vs_gt0"])

    # Per-clip wins/regressions on test_ok
    ml_rows = {r["clip_id"]: r["runs"][0] for r in res_ml_te["rows"]}
    gt_rows = {r["clip_id"]: r["runs"][0] for r in res_gt_te["rows"]}
    print("\nPer-clip Test comparison (ML vs GT-labels):")
    for cid in test_ok:
        e_ml = ml_rows[cid].get("score_error_in")
        e_gt = gt_rows[cid].get("score_error_in")
        s_ml = ml_rows[cid]["score"]["status"]
        s_gt = gt_rows[cid]["score"]["status"]
        diff_str = f"{e_ml - e_gt:+.2f} in" if (e_ml is not None and e_gt is not None) else f"status {s_gt}->{s_ml}"
        print(f"  {cid}: ML={e_ml if e_ml is not None else s_ml} | GT={e_gt if e_gt is not None else s_gt} ({diff_str})")

    report = {
        "splits": {k: len(v) for k, v in splits.items()},
        "val_ablation": {"rf_base": best_t_base, "rf_extra": best_t_ext, "hgb_base": best_t_hgb, "used_extra": use_extra},
        "test_point_metrics": te_pt_metrics,
        "test_ml_M1": res_ml_te["M1"]["vs_gt"],
        "test_ml_jump": res_ml_te["jump"]["vs_gt0"],
        "test_gt_M1": res_gt_te["M1"]["vs_gt"],
        "test_gt_jump": res_gt_te["jump"]["vs_gt0"],
    }
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
