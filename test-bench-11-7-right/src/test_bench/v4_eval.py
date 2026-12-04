"""Consolidated v4 deselection training, evaluation, and inference entrypoint.

Uses ``configs/pipeline_v4.json``, ``detections_v4.json``, ``features_v4.py``,
and ``models/bigru_v4.pt`` / ``models/rf_v4.joblib``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from . import suite
from .deselection.features_v4 import (
    FEATURE_NAMES_V4,
    _fit_ransac_parabola_px,
    extract_clip_features_v4,
)
from .deselection.ml_bigru import BiGRUClassifier, apply_safety_net
from .pipeline_v4 import DETECTIONS_FILENAME, filter_valid_clips

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLIPS_DIR = ROOT / "analyzed-clips"
DEFAULT_PLANES_DIR = ROOT / "planes"
DEFAULT_CFG_PATH = ROOT / "configs" / "pipeline_v4.json"
DEFAULT_BIGRU_PATH = ROOT / "models" / "bigru_v4.pt"
DEFAULT_RF_PATH = ROOT / "models" / "rf_v4.joblib"

WINSOR_COLS = ["accel_mag", "dtheta_dt", "loo_delta_rmse"]
WINSOR_IDX = [FEATURE_NAMES_V4.index(c) for c in WINSOR_COLS]
PRE_TAKEOFF_IDX = FEATURE_NAMES_V4.index("is_pre_takeoff")


def jump_id(cid: str) -> str:
    return cid.rsplit("_", 1)[0]


def load_plane_doc(cid: str, planes_dir: Path = DEFAULT_PLANES_DIR) -> dict[str, Any] | None:
    if cid.endswith("_camera0"):
        p = planes_dir / "camera0_2026-11-20_01-44-19.pool.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    elif cid.endswith("_camera1"):
        p = planes_dir / "camera1_2026-11-20_01-48-37.pool.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def load_frame_size(cdir: Path) -> tuple[int, int]:
    m_path = cdir / "manifest.json"
    if m_path.exists():
        m = json.loads(m_path.read_text(encoding="utf-8"))
        w = m.get("video", {}).get("width") or m.get("width")
        h = m.get("video", {}).get("height") or m.get("height")
        if w and h:
            return int(w), int(h)
    return 960, 600


def recover_candidates(
    recs: list[dict[str, Any]],
    max_resid_px: float = 25.0,
    max_step_px: float = 120.0,
) -> int:
    """Recover ``candidates[1:]`` for deselected frames using RANSAC + kinematics."""
    acc = [
        (i, int(recs[i]["frame"]), recs[i]["tailset"])
        for i in range(len(recs))
        if recs[i].get("accepted") and recs[i].get("tailset") is not None
    ]
    if len(acc) < 5:
        return 0
    acc.sort(key=lambda t: t[1])
    frames_all = [int(r.get("frame", idx)) for idx, r in enumerate(recs)]
    f0, f1 = min(frames_all), max(frames_all)
    span = max(1.0, float(f1 - f0))

    t_acc = np.array([(f - f0) / span for _, f, _ in acc], dtype=np.float64)
    x_acc = np.array([float(ts[0]) for _, _, ts in acc], dtype=np.float64)
    y_acc = np.array([float(ts[1]) for _, _, ts in acc], dtype=np.float64)
    _, _, _, inl_mask, _ = _fit_ransac_parabola_px(t_acc, x_acc, y_acc)
    if np.sum(inl_mask > 0.5) < 4:
        return 0
    inl = inl_mask > 0.5
    cx = np.polyfit(t_acc[inl], x_acc[inl], 1)
    cy = np.polyfit(t_acc[inl], y_acc[inl], 2)

    acc_frames = np.array([f for _, f, _ in acc], dtype=np.int64)
    recovered = 0
    for i, r in enumerate(recs):
        if r.get("accepted"):
            continue
        cands = r.get("candidates") or []
        if len(cands) <= 1:
            continue
        f = int(r.get("frame", i))
        t = (f - f0) / span
        px = float(np.polyval(cx, t))
        py = float(np.polyval(cy, t))

        pos = int(np.searchsorted(acc_frames, f))
        prev_pt = acc[pos - 1] if pos > 0 else None
        next_pt = acc[pos] if pos < len(acc) else None

        best_cand = None
        best_res = max_resid_px
        for cand in cands[1:]:
            ts = cand.get("tailset")
            if ts is None or len(ts) < 2:
                continue
            cx_i, cy_i = float(ts[0]), float(ts[1])
            res = float(np.hypot(cx_i - px, cy_i - py))
            if res > best_res:
                continue
            ok = True
            if prev_pt is not None:
                dt = max(1, f - prev_pt[1])
                dx = cx_i - float(prev_pt[2][0])
                dy = cy_i - float(prev_pt[2][1])
                if dx < -15.0 * dt or dy < -30.0 * dt or np.hypot(dx, dy) > max_step_px * dt:
                    ok = False
            if ok and next_pt is not None:
                dt = max(1, next_pt[1] - f)
                dx = float(next_pt[2][0]) - cx_i
                dy = float(next_pt[2][1]) - cy_i
                if dx < -15.0 * dt or dy < -30.0 * dt or np.hypot(dx, dy) > max_step_px * dt:
                    ok = False
            if ok:
                best_res = res
                best_cand = cand
        if best_cand is not None:
            r["tailset"] = best_cand["tailset"]
            r["nose"] = best_cand.get("nose")
            r["box_conf"] = float(best_cand.get("box_conf", 0.0))
            r["accepted"] = True
            recovered += 1
    return recovered


def eval_clips(
    cids: list[str],
    recs_by_cid: dict[str, list[dict[str, Any]]],
    cfg: dict[str, Any],
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    planes_dir: Path = DEFAULT_PLANES_DIR,
) -> dict[str, Any]:
    clips = []
    for cid in cids:
        cdir = clips_dir / cid
        plane = load_plane_doc(cid, planes_dir=planes_dir)
        if plane is None:
            continue
        gt_path = cdir / "ground_truth.json"
        if not gt_path.exists():
            continue
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        pts = [
            {
                "frame": int(r["frame"]),
                "x": float(r["tailset"][0]),
                "y": float(r["tailset"][1]),
                "kp_conf": float(r["tailset"][2]) if len(r["tailset"]) > 2 else 0.0,
            }
            for r in recs_by_cid[cid]
            if r.get("accepted") is True and r.get("tailset") is not None and len(r["tailset"]) >= 2
        ]
        clips.append({
            "clip_id": cid,
            "points": pts,
            "gt": gt,
            "plane_doc": plane,
            "frame_size": list(load_frame_size(cdir)),
        })
    res = suite.run_suite(
        clips,
        [cfg],
        output_calibration=cfg.get("output_calibration", "scale"),
        single_view_flags=bool(cfg.get("single_view_flags", True)),
        records_by_clip={c["clip_id"]: recs_by_cid[c["clip_id"]] for c in clips},
    )
    m1 = res["M1"]["vs_gt"]
    jmp = res["jump"]["vs_gt0"]
    return {
        "clips_ok": m1["n_ok"],
        "clips_total": m1["n_total"],
        "clip_mae": m1.get("mean_abs_in", float("nan")),
        "clip_rmse": m1.get("rmse_in", float("nan")),
        "jumps_ok": jmp["n_ok"],
        "jumps_total": jmp["n_total"],
        "jump_mae": jmp.get("mean_abs_in", float("nan")),
        "jump_rmse": jmp.get("rmse_in", float("nan")),
    }


def load_dataset(
    clips_dir: Path = DEFAULT_CLIPS_DIR,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[list[int], np.ndarray, np.ndarray]], dict[str, list[str]]]:
    all_cids = filter_valid_clips(clips_dir)
    valid_cids = []
    for cid in all_cids:
        cdir = clips_dir / cid
        if not (cdir / DETECTIONS_FILENAME).is_file():
            continue
        m = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        if m.get("classification") == "missing_frames":
            continue
        valid_cids.append(cid)

    jumps = sorted({jump_id(c) for c in valid_cids})
    rng = np.random.default_rng(42)
    rng.shuffle(jumps)
    splits_path = ROOT / "out" / "ml_deselection" / "splits.json"
    if splits_path.exists():
        sp = json.loads(splits_path.read_text(encoding="utf-8"))
        test_j = set(sp["test_jumps"])
        val_j = set(sp["val_jumps"])
    else:
        n_test = max(1, round(0.15 * len(jumps)))
        n_val = max(1, round(0.15 * len(jumps)))
        test_j = set(jumps[:n_test])
        val_j = set(jumps[n_test : n_test + n_val])

    split_cids: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for c in valid_cids:
        j = jump_id(c)
        if j in test_j:
            split_cids["test"].append(c)
        elif j in val_j:
            split_cids["val"].append(c)
        else:
            split_cids["train"].append(c)

    raw_recs: dict[str, list[dict[str, Any]]] = {}
    feats: dict[str, tuple[list[int], np.ndarray, np.ndarray]] = {}
    for cid in valid_cids:
        cdir = clips_dir / cid
        recs = json.loads((cdir / DETECTIONS_FILENAME).read_text(encoding="utf-8"))
        raw_recs[cid] = recs
        fs = load_frame_size(cdir)
        v_idx, X = extract_clip_features_v4(recs, frame_size=fs)
        y = np.array([1 if recs[i].get("accepted") else 0 for i in v_idx], dtype=np.int64)
        feats[cid] = (v_idx, X, y)
    return raw_recs, feats, split_cids


def build_recs_with_fixes(
    raw_recs: dict[str, list[dict[str, Any]]],
    feats: dict[str, tuple[list[int], np.ndarray, np.ndarray]],
    cids: list[str],
    probs_acc: dict[str, np.ndarray],
    thresh_acc: float,
    use_safety: bool = False,
    use_pre_gate: bool = False,
    use_recovery: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for cid in cids:
        recs = [dict(r) for r in raw_recs[cid]]
        v_idx, X, _ = feats[cid]
        for r in recs:
            r["accepted"] = False
        if len(v_idx) > 0:
            p_acc = probs_acc[cid]
            t_acc = thresh_acc
            if use_safety:
                apply_safety_net(recs, v_idx, p_acc, t_acc, n_min=8, safety_mode="adaptive")
            else:
                for idx, pa in zip(v_idx, p_acc):
                    recs[idx]["accepted"] = bool(pa >= t_acc)
            if use_pre_gate:
                for k, idx in enumerate(v_idx):
                    if X[k, PRE_TAKEOFF_IDX] >= 0.5:
                        recs[idx]["accepted"] = False
            if use_recovery:
                recover_candidates(recs)
        out[cid] = recs
    return out


def compute_winsor_and_norm(
    feats: dict[str, tuple[list[int], np.ndarray, np.ndarray]],
    train_cids: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_all = np.concatenate([feats[c][1] for c in train_cids if len(feats[c][1]) > 0], axis=0)
    lo = np.min(X_all[:, WINSOR_IDX], axis=0).astype(np.float32)
    hi = np.max(X_all[:, WINSOR_IDX], axis=0).astype(np.float32)
    mean = X_all.mean(axis=0).astype(np.float32)
    std = np.maximum(X_all.std(axis=0), 1e-6).astype(np.float32)
    return lo, hi, mean, std


def apply_winsor_norm(X: np.ndarray, lo: np.ndarray, hi: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def train_bigru_v4(
    feats: dict[str, tuple[list[int], np.ndarray, np.ndarray]],
    train_cids: list[str],
    epochs: int = 35,
    lr: float = 1e-3,
) -> tuple[BiGRUClassifier, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lo, hi, mean, std = compute_winsor_and_norm(feats, train_cids)
    seqs = []
    pos_cnt, neg_cnt = 0, 0
    for c in train_cids:
        _, X, y = feats[c]
        if len(X) == 0:
            continue
        Xn = apply_winsor_norm(X, lo, hi, mean, std)
        seqs.append((torch.from_numpy(Xn).float(), torch.from_numpy(y).float()))
        pos_cnt += int(y.sum())
        neg_cnt += int(len(y) - y.sum())

    pos_weight = torch.tensor([neg_cnt / max(1, pos_cnt)], dtype=torch.float32)
    torch.manual_seed(42)
    model = BiGRUClassifier(in_dim=len(FEATURE_NAMES_V4), hidden_dim=64, num_layers=2, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for _ in range(epochs):
        for X_t, y_t in seqs:
            opt.zero_grad()
            logits = model(X_t.unsqueeze(0)).squeeze(0)
            loss = loss_fn(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model, lo, hi, mean, std


def tune_thresh_on_val(
    raw_recs: dict[str, list[dict[str, Any]]],
    feats: dict[str, tuple[list[int], np.ndarray, np.ndarray]],
    val_cids: list[str],
    probs_val: dict[str, np.ndarray],
    cfg: dict[str, Any],
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    planes_dir: Path = DEFAULT_PLANES_DIR,
) -> tuple[float, dict[str, Any]]:
    best_t = 0.5
    best_score = (1e9, 1e9)
    best_metrics: dict[str, Any] = {}
    for t in np.linspace(0.25, 0.85, 13):
        recs_v = build_recs_with_fixes(raw_recs, feats, val_cids, probs_val, float(t))
        m = eval_clips(val_cids, recs_v, cfg, clips_dir=clips_dir, planes_dir=planes_dir)
        fail_rate = 1.0 - (m["jumps_ok"] / max(1, m["jumps_total"]))
        j_mae = m["jump_mae"] if not np.isnan(m["jump_mae"]) else 1e6
        score = (fail_rate, j_mae)
        if score < best_score:
            best_score = score
            best_t = float(t)
            best_metrics = m
    return best_t, best_metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate v4 deselection + scoring pipeline.")
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--planes-dir", type=Path, default=DEFAULT_PLANES_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG_PATH)
    args = parser.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    raw_recs, feats, splits = load_dataset(clips_dir=args.clips_dir)
    train_cids, val_cids, test_cids = splits["train"], splits["val"], splits["test"]

    oracle_probs = {c: np.array([float(y) for y in feats[c][2]], dtype=np.float32) for c in test_cids}
    oracle_recs = build_recs_with_fixes(
        raw_recs, feats, test_cids, oracle_probs, 0.5, use_safety=False, use_pre_gate=True, use_recovery=True
    )
    print("Manual Oracle (with pre_gate + cands[1:] recovery):",
          eval_clips(test_cids, oracle_recs, cfg, clips_dir=args.clips_dir, planes_dir=args.planes_dir))

    X_tr = np.concatenate([feats[c][1] for c in train_cids if len(feats[c][1]) > 0], axis=0)
    y_tr = np.concatenate([feats[c][2] for c in train_cids if len(feats[c][2]) > 0], axis=0)
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    rf_val_p = {c: rf.predict_proba(feats[c][1])[:, 1] if len(feats[c][1]) > 0 else np.zeros(0) for c in val_cids}
    rf_test_p = {c: rf.predict_proba(feats[c][1])[:, 1] if len(feats[c][1]) > 0 else np.zeros(0) for c in test_cids}
    rf_t, _ = tune_thresh_on_val(raw_recs, feats, val_cids, rf_val_p, cfg, args.clips_dir, args.planes_dir)
    rf_recs = build_recs_with_fixes(raw_recs, feats, test_cids, rf_test_p, rf_t)
    rf_f1 = f1_score(
        np.concatenate([feats[c][2] for c in test_cids]),
        np.concatenate([(rf_test_p[c] >= rf_t).astype(int) for c in test_cids]),
    )
    print(f"RF v4 (val_t={rf_t:.3f}, test_f1={rf_f1:.4f}):",
          eval_clips(test_cids, rf_recs, cfg, clips_dir=args.clips_dir, planes_dir=args.planes_dir))

    model, lo, hi, mean, std = train_bigru_v4(feats, train_cids)
    with torch.no_grad():
        bg_val_p = {
            c: torch.sigmoid(model(torch.from_numpy(apply_winsor_norm(feats[c][1], lo, hi, mean, std)).float().unsqueeze(0)).squeeze(0)).numpy()
            if len(feats[c][1]) > 0 else np.zeros(0)
            for c in val_cids
        }
        bg_test_p = {
            c: torch.sigmoid(model(torch.from_numpy(apply_winsor_norm(feats[c][1], lo, hi, mean, std)).float().unsqueeze(0)).squeeze(0)).numpy()
            if len(feats[c][1]) > 0 else np.zeros(0)
            for c in test_cids
        }
    bg_t, _ = tune_thresh_on_val(raw_recs, feats, val_cids, bg_val_p, cfg, args.clips_dir, args.planes_dir)
    bg_recs = build_recs_with_fixes(raw_recs, feats, test_cids, bg_test_p, bg_t)
    bg_f1 = f1_score(
        np.concatenate([feats[c][2] for c in test_cids]),
        np.concatenate([(bg_test_p[c] >= bg_t).astype(int) for c in test_cids]),
    )
    print(f"BiGRU v4 (val_t={bg_t:.3f}, test_f1={bg_f1:.4f}):",
          eval_clips(test_cids, bg_recs, cfg, clips_dir=args.clips_dir, planes_dir=args.planes_dir))


if __name__ == "__main__":
    main()
