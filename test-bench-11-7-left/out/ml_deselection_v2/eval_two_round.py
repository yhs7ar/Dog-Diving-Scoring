"""Evaluate the 3 ML deselection v2 models with two-round detection (fallback_redetect)."""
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

from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from seq_model import BiGRUClassifier, SequenceDeselector
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.fallback_redetect import DEFAULT_KP_CONF, filter_raw_records
from test_bench.scoring import two_view
from train_eval_v2 import PIPELINE_V2_CFG, load_frame_size

CLIPS_DIR = ROOT / "analyzed-clips"
PLANES_DIR = ROOT / "planes"
SPLITS_PATH = ROOT / "out" / "ml_deselection" / "splits.json"
OUT_DIR = ROOT / "out" / "ml_deselection_v2"
RAW_DIRS = [
    ROOT / "out" / "fallback_redetect_all" / "raw",
    ROOT / "out" / "fallback_redetect" / "raw",
]


def find_raw(cid: str) -> pathlib.Path | None:
    for d in RAW_DIRS:
        p = d / f"{cid}.raw.json"
        if p.is_file():
            return p
    return None


def additive_fill(base_recs: list[dict[str, Any]], gated_recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_frame = {int(r["frame"]): dict(r) for r in base_recs if "frame" in r}
    for r in gated_recs:
        f = int(r["frame"])
        cur = by_frame.get(f)
        if cur is None or not cur.get("accepted"):
            by_frame[f] = dict(r)
    return [by_frame[k] for k in sorted(by_frame)]


def run_two_round(test_ids: list[str], mode: str, model: Any, thresh: float) -> dict[str, Any]:
    clips, recs_by_clip = [], {}
    for cid in test_ids:
        cdir = CLIPS_DIR / cid
        base_recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        raw_p = find_raw(cid)
        if raw_p is not None:
            raw_recs = json.loads(raw_p.read_text(encoding="utf-8")).get("records", [])
            gated = filter_raw_records(base_recs, raw_recs, box_conf=0.06, kp_conf=DEFAULT_KP_CONF)
            dets = additive_fill(base_recs, gated)
        else:
            dets = base_recs

        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        m_path = cdir / "manifest.json"
        setup_id = json.loads(m_path.read_text(encoding="utf-8")).get("plane", {}).get("setup_id") if m_path.exists() else None
        p_path = (PLANES_DIR / f"{setup_id}.pool.json") if setup_id else (cdir / "plane.json")
        if not p_path.exists():
            matches = sorted(PLANES_DIR.glob(f"{two_view.camera_of(cid)}_*.pool.json"))
            p_path = matches[0] if matches else (cdir / "plane.json")
        plane_doc = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None
        fsize = load_frame_size(cdir)

        orig_idx, X = extract_clip_features_v2(dets, fsize)
        if len(orig_idx) > 0:
            probs = model.predict_clip_probs(X) if mode == "seq" else model.predict_proba(X)[:, 1]
            for idx, prob in zip(orig_idx, probs):
                dets[idx]["accepted"] = bool(prob >= thresh)

        pts = [
            {"frame": int(r["frame"]), "x": float(kp[0]), "y": float(kp[1]), "kp_conf": float(kp[2]) if len(kp) > 2 else 0.0}
            for r in dets if r.get("accepted") is True and (kp := _F.keypoint(r)) is not None
        ]
        clips.append({"clip_id": cid, "points": pts, "plane_doc": plane_doc, "gt": gt, "frame_size": list(fsize)})
        recs_by_clip[cid] = dets

    return suite.run_suite(clips, [PIPELINE_V2_CFG], output_calibration="scale", single_view_flags=True, records_by_clip=recs_by_clip)


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_ok = [c for c in splits["b_ok"] if two_view.jump_id_of(c) in set(splits["test_jumps"])]

    m1 = joblib.load(OUT_DIR / "physics_hybrid.joblib")
    m2 = joblib.load(OUT_DIR / "tuned_gbdt.joblib")
    ckpt = torch.load(OUT_DIR / "bigru.pt", weights_only=False)
    net = BiGRUClassifier(in_dim=len(FEATURE_NAMES_V2))
    net.load_state_dict(ckpt["state_dict"])
    m3_model = SequenceDeselector(net, ckpt["mean"], ckpt["std"])

    res = {
        "physics_hybrid_2r": run_two_round(test_ok, "tabular", m1["model"], m1["thresh"]),
        "tuned_gbdt_2r": run_two_round(test_ok, "tabular", m2["model"], m2["thresh"]),
        "bigru_seq_2r": run_two_round(test_ok, "seq", m3_model, ckpt["thresh"]),
    }
    summary = {
        k: {"M1": v["M1"]["vs_gt"], "jump": v["jump"]["vs_gt0"]}
        for k, v in res.items()
    }
    (OUT_DIR / "report_two_round.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in summary.items():
        m1_s, j_s = v["M1"], v["jump"]
        print(f"{k:20s} | M1: n={m1_s['n_ok']}/{m1_s['n_total']} mean={m1_s['mean']:.2f} med={m1_s['median']:.2f} <=6in={m1_s['<= 6 in']} | jump: n={j_s['n_ok']}/{j_s['n_total']} mean={j_s['mean']:.2f} med={j_s['median']:.2f}")


if __name__ == "__main__":
    main()
