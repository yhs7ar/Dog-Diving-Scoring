"""ML Deselection v4: 3-Round Detection + Deselection (Threshold Fishing)."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import joblib
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v2"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v3"))

from eval_two_round import CLIPS_DIR, OUT_DIR as V2_DIR, SPLITS_PATH, additive_fill, find_raw
from eval_v3 import apply_safety_net, fmt, load_plane_doc, two_view_consistent_frames
from features_ml import extract_clip_features
from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from seq_model import BiGRUClassifier, SequenceDeselector
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.fallback_redetect import DEFAULT_KP_CONF, filter_raw_records
from test_bench.scoring import two_view
from train_eval_v2 import PIPELINE_V2_CFG, load_frame_size

OUT_V4 = ROOT / "out" / "ml_deselection_v4"
OUT_V4.mkdir(parents=True, exist_ok=True)
V1_DIR = ROOT / "out" / "ml_deselection"

R3_INCREMENTS = [
    ("r3_b045_k30", 0.045, 0.30),
    ("r3_b035_k25", 0.035, 0.25),
    ("r3_b030_k20", 0.030, 0.20),
]


def load_three_round_dets(cid: str, r3_box: float, r3_kp: float) -> list[dict[str, Any]]:
    cdir = CLIPS_DIR / cid
    base_recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
    raw_p = find_raw(cid)
    if raw_p is None:
        return base_recs
    raw_recs = json.loads(raw_p.read_text(encoding="utf-8")).get("records", [])
    gated2 = filter_raw_records(base_recs, raw_recs, box_conf=0.06, kp_conf=DEFAULT_KP_CONF)
    dets2 = additive_fill(base_recs, gated2)
    gated3 = filter_raw_records(dets2, raw_recs, box_conf=r3_box, kp_conf=r3_kp)
    return additive_fill(dets2, gated3)


def eval_method(
    cids: list[str],
    r3_box: float,
    r3_kp: float,
    mode: str,
    model: Any,
    thresh: float,
    safety_mode: str = "none",
    n_min: int = 0,
    tv_mode: str = "none",
    tv_tol: float = 3.0,
    tv_boost: float = 0.25,
) -> dict[str, Any]:
    dets_by_cid = {cid: load_three_round_dets(cid, r3_box, r3_kp) for cid in cids}
    planes_by_cid = {cid: load_plane_doc(cid) for cid in cids}
    tv_frames = two_view_consistent_frames(dets_by_cid, planes_by_cid, tol_ft=tv_tol) if tv_mode != "none" else {}

    clips, recs_by_clip = [], {}
    for cid in cids:
        cdir = CLIPS_DIR / cid
        dets = dets_by_cid[cid]
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        fsize = load_frame_size(cdir)
        if mode == "rf_v1":
            orig_idx, X = extract_clip_features(dets, fsize)
        else:
            orig_idx, X = extract_clip_features_v2(dets, fsize)

        if len(orig_idx) > 0:
            probs = model.predict_clip_probs(X).copy() if mode == "seq" else model.predict_proba(X)[:, 1]
            if tv_mode == "boost":
                cframes = tv_frames.get(cid, set())
                for i, idx in enumerate(orig_idx):
                    if int(dets[idx].get("frame", -1)) in cframes:
                        probs[i] = min(1.0, probs[i] + tv_boost)
            apply_safety_net(dets, orig_idx, probs, thresh, n_min, safety_mode)

        pts = [
            {"frame": int(r["frame"]), "x": float(kp[0]), "y": float(kp[1]), "kp_conf": float(kp[2]) if len(kp) > 2 else 0.0}
            for r in dets if r.get("accepted") is True and (kp := _F.keypoint(r)) is not None
        ]
        clips.append({"clip_id": cid, "points": pts, "plane_doc": planes_by_cid[cid], "gt": gt, "frame_size": list(fsize)})
        recs_by_clip[cid] = dets

    return suite.run_suite(clips, [PIPELINE_V2_CFG], output_calibration="scale", single_view_flags=True, records_by_clip=recs_by_clip)


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_cids = [c for c in splits["b_ok"] if two_view.jump_id_of(c) in set(splits["test_jumps"])]

    rf_ckpt = joblib.load(V1_DIR / "model.joblib")
    phys_ckpt = joblib.load(V2_DIR / "physics_hybrid.joblib")
    gbdt_ckpt = joblib.load(V2_DIR / "tuned_gbdt.joblib")
    seq_ckpt = torch.load(V2_DIR / "bigru.pt", weights_only=False)
    net = BiGRUClassifier(in_dim=len(FEATURE_NAMES_V2))
    net.load_state_dict(seq_ckpt["state_dict"])
    m3 = SequenceDeselector(net, seq_ckpt["mean"], seq_ckpt["std"])
    th = float(seq_ckpt["thresh"])

    all_results: dict[str, Any] = {}
    for tag, r3_box, r3_kp in R3_INCREMENTS:
        print(f"\n=== {tag} (box_conf={r3_box}, kp_conf={r3_kp}) ===")
        variants = {
            "rf_baseline": eval_method(test_cids, r3_box, r3_kp, "rf_v1", rf_ckpt["model"], float(rf_ckpt["thresh"])),
            "physics_hybrid": eval_method(test_cids, r3_box, r3_kp, "tabular", phys_ckpt["model"], float(phys_ckpt["thresh"])),
            "tuned_gbdt": eval_method(test_cids, r3_box, r3_kp, "tabular", gbdt_ckpt["model"], float(gbdt_ckpt["thresh"])),
            "bigru_3r": eval_method(test_cids, r3_box, r3_kp, "seq", m3, th),
            "bigru_3r_adapt_n6": eval_method(test_cids, r3_box, r3_kp, "seq", m3, th, safety_mode="adaptive", n_min=6),
            "bigru_3r_adapt_n8": eval_method(test_cids, r3_box, r3_kp, "seq", m3, th, safety_mode="adaptive", n_min=8),
            "bigru_3r_tv_adapt_n6": eval_method(test_cids, r3_box, r3_kp, "seq", m3, th, safety_mode="adaptive", n_min=6, tv_mode="boost"),
            "bigru_3r_tv_adapt_n8": eval_method(test_cids, r3_box, r3_kp, "seq", m3, th, safety_mode="adaptive", n_min=8, tv_mode="boost"),
        }
        all_results[tag] = {}
        for k, v in variants.items():
            print(fmt(k, v))
            all_results[tag][k] = {"M1": v["M1"]["vs_gt"], "jump": v["jump"]["vs_gt0"]}

    (OUT_V4 / "report_v4.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_V4 / 'report_v4.json'}")


if __name__ == "__main__":
    main()
