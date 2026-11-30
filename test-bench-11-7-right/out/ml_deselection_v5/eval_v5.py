"""ML Deselection v5: Evaluate 3 YOLO re-detection settings on test_ok."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
from typing import Any

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v2"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v3"))

from eval_two_round import CLIPS_DIR, OUT_DIR as V2_DIR, SPLITS_PATH, additive_fill
from eval_v3 import apply_safety_net, load_plane_doc
from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from seq_model import BiGRUClassifier, SequenceDeselector
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.scoring import two_view
from train_eval_v2 import PIPELINE_V2_CFG, load_frame_size

OUT_V5 = ROOT / "out" / "ml_deselection_v5"
RAW_V5_DIR = OUT_V5 / "out_v5"


def select_best_candidates_and_fill(
    base_recs: list[dict[str, Any]],
    raw_recs: list[dict[str, Any]],
    m3: SequenceDeselector,
    fsize: tuple[int, int],
    kp_conf: float = 0.10,
) -> list[dict[str, Any]]:
    """Additive fill into base_recs; when max_det > 1, score candidates with Bi-GRU."""
    base_accepted_frames = {
        int(r["frame"]) for r in base_recs if r.get("accepted") is True and _F.keypoint(r) is not None
    }
    raw_by_frame = {int(r["frame"]): r for r in raw_recs if "frame" in r}
    # Start with base_recs (copy)
    merged = copy.deepcopy(base_recs)
    merged_by_frame = {int(r["frame"]): i for i, r in enumerate(merged) if "frame" in r}

    # First pass: collect single-candidate fills or pick best among multiple candidates
    to_fill: list[dict[str, Any]] = []
    for f, r in sorted(raw_by_frame.items()):
        if f in base_accepted_frames:
            continue
        cands = [
            c for c in r.get("candidates", [])
            if c.get("tailset") is not None and float(c["tailset"][2]) >= kp_conf
        ]
        if not cands:
            continue
        if len(cands) == 1:
            best_c = cands[0]
        else:
            # Score each candidate in context with Bi-GRU
            best_p = -1.0
            best_c = cands[0]
            for c in cands:
                trial = copy.deepcopy(merged)
                cand_rec = {
                    "frame": f,
                    "nose": c["nose"],
                    "tailset": c["tailset"],
                    "box_conf": c["box_conf"],
                    "track_id": c.get("track_id"),
                    "accepted": True,
                }
                if f in merged_by_frame:
                    trial[merged_by_frame[f]] = cand_rec
                else:
                    trial.append(cand_rec)
                    trial.sort(key=lambda x: int(x.get("frame", 0)))
                orig_idx, X = extract_clip_features_v2(trial, fsize)
                if len(orig_idx) == 0:
                    continue
                probs = m3.predict_clip_probs(X)
                pos = [i for i, idx in enumerate(orig_idx) if int(trial[idx].get("frame", -1)) == f]
                p = float(probs[pos[0]]) if pos else 0.0
                if p > best_p:
                    best_p = p
                    best_c = c
        to_fill.append({
            "frame": f,
            "nose": best_c["nose"],
            "tailset": best_c["tailset"],
            "box_conf": best_c["box_conf"],
            "track_id": best_c.get("track_id"),
            "accepted": True,
        })
    return additive_fill(base_recs, to_fill)


def eval_setting(
    setting: str,
    test_cids: list[str],
    m3: SequenceDeselector,
    thresh: float,
) -> dict[str, Any]:
    clips, recs_by_clip = [], {}
    for cid in test_cids:
        cdir = CLIPS_DIR / cid
        base_recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        raw_p = RAW_V5_DIR / setting / f"{cid}.raw.json"
        raw_recs = json.loads(raw_p.read_text(encoding="utf-8")).get("records", []) if raw_p.exists() else []
        fsize = load_frame_size(cdir)
        dets = select_best_candidates_and_fill(base_recs, raw_recs, m3, fsize, kp_conf=0.10)

        orig_idx, X = extract_clip_features_v2(dets, fsize)
        if len(orig_idx) > 0:
            probs = m3.predict_clip_probs(X).copy()
            apply_safety_net(dets, orig_idx, probs, thresh, n_min=6, safety_mode="adaptive")

        pts = [
            {"frame": int(r["frame"]), "x": float(kp[0]), "y": float(kp[1]), "kp_conf": float(kp[2]) if len(kp) > 2 else 0.0}
            for r in dets if r.get("accepted") is True and (kp := _F.keypoint(r)) is not None
        ]
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        clips.append({"clip_id": cid, "points": pts, "plane_doc": load_plane_doc(cid), "gt": gt, "frame_size": list(fsize)})
        recs_by_clip[cid] = dets

    return suite.run_suite(clips, [PIPELINE_V2_CFG], output_calibration="scale", single_view_flags=True, records_by_clip=recs_by_clip)


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_cids = [c for c in splits["b_ok"] if two_view.jump_id_of(c) in set(splits["test_jumps"])]

    ckpt = torch.load(V2_DIR / "bigru.pt", weights_only=False)
    net = BiGRUClassifier(in_dim=len(FEATURE_NAMES_V2))
    net.load_state_dict(ckpt["state_dict"])
    m3 = SequenceDeselector(net, ckpt["mean"], ckpt["std"])
    th = float(ckpt["thresh"])

    report = {}
    for setting in ["multibox_lowkp", "tta_lowkp", "roi_crop"]:
        res = eval_setting(setting, test_cids, m3, th)
        m1, j = res["M1"]["vs_gt"], res["jump"]["vs_gt0"]
        print(
            f"{setting:18s} | M1: n={m1['n_ok']}/{m1['n_total']} mean={m1['mean']:.2f} med={m1['median']:.2f} <=6in={m1['<= 6 in']} "
            f"| jump: n={j['n_ok']}/{j['n_total']} mean={j['mean']:.2f} med={j['median']:.2f}"
        )
        per_clip = {c["clip_id"]: c.get("err_in") for c in res["M1"].get("per_clip", [])}
        report[setting] = {"M1": m1, "jump": j, "per_clip_err_in": per_clip}

    (OUT_V5 / "report_v5.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT_V5 / "report_v5.json")


if __name__ == "__main__":
    main()
