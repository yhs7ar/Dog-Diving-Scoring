"""ML Deselection v7: Local gating & thresholding experiments on roi_crop_640_gated."""
from __future__ import annotations

import copy
import json
import math
import pathlib
import sys
from typing import Any

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v2"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v3"))

from eval_two_round import CLIPS_DIR, OUT_DIR as V2_DIR, SPLITS_PATH, additive_fill
from eval_v3 import apply_safety_net, load_plane_doc
from features_v2 import extract_clip_features_v2
from seq_model import BiGRUClassifier, SequenceDeselector
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.scoring import two_view
from train_eval_v2 import PIPELINE_V2_CFG, load_frame_size

RAW_ROI_DIR = ROOT / "out" / "ml_deselection_v6" / "out_v6" / "roi_crop_640_gated"
ROI_FITS_PATH = ROOT / "out" / "ml_deselection_v5" / "roi_fits.json"
REPORT_V3_PATH = ROOT / "out" / "ml_deselection_v3" / "report_v3.json"
REPORT_V6_PATH = ROOT / "out" / "ml_deselection_v6" / "report_v6.json"
OUT_V7 = ROOT / "out" / "ml_deselection_v7"


def filter_candidates(
    cands: list[dict[str, Any]],
    pred_uv: list[float] | None,
    two_tier: bool,
    nose_check: bool,
    kp_conf_min: float = 0.25,
) -> list[dict[str, Any]]:
    """Filter ROI candidates using optional two-tier gating and nose-tailset check."""
    kept: list[dict[str, Any]] = []
    for c in cands:
        ts = c.get("tailset")
        if ts is None:
            continue
        conf = float(ts[2])
        if two_tier:
            if pred_uv is None:
                continue
            dist = math.hypot(float(ts[0]) - pred_uv[0], float(ts[1]) - pred_uv[1])
            if not ((conf >= 0.45 and dist <= 60.0) or (0.25 <= conf < 0.45 and dist <= 25.0)):
                continue
        elif conf < kp_conf_min:
            continue
        if nose_check:
            nose = c.get("nose")
            if nose is None:
                continue
            nt_dist = math.hypot(float(nose[0]) - float(ts[0]), float(nose[1]) - float(ts[1]))
            if nt_dist < 15.0 or nt_dist > 250.0:
                continue
        kept.append(c)
    return kept


def select_and_fill_v7(
    base_recs: list[dict[str, Any]],
    raw_recs: list[dict[str, Any]],
    expected_uv: dict[str, list[float]],
    m3: SequenceDeselector,
    fsize: tuple[int, int],
    two_tier: bool,
    nose_check: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Select best filtered ROI candidates and additive-fill into base_recs."""
    base_accepted_frames = {
        int(r["frame"]) for r in base_recs if r.get("accepted") is True and _F.keypoint(r) is not None
    }
    raw_by_frame = {int(r["frame"]): r for r in raw_recs if "frame" in r}
    merged = copy.deepcopy(base_recs)
    merged_by_frame = {int(r["frame"]): i for i, r in enumerate(merged) if "frame" in r}

    to_fill: list[dict[str, Any]] = []
    roi_frames: set[int] = set()
    for f, r in sorted(raw_by_frame.items()):
        if f in base_accepted_frames:
            continue
        cands = filter_candidates(r.get("candidates", []), expected_uv.get(str(f)), two_tier, nose_check)
        if not cands:
            continue
        if len(cands) == 1:
            best_c = cands[0]
        else:
            best_p, best_c = -1.0, cands[0]
            for c in cands:
                trial = copy.deepcopy(merged)
                cand_rec = {
                    "frame": f, "nose": c["nose"], "tailset": c["tailset"],
                    "box_conf": c["box_conf"], "track_id": c.get("track_id"), "accepted": True,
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
                    best_p, best_c = p, c
        roi_frames.add(f)
        to_fill.append({
            "frame": f, "nose": best_c["nose"], "tailset": best_c["tailset"],
            "box_conf": best_c["box_conf"], "track_id": best_c.get("track_id"), "accepted": True,
        })
    return additive_fill(base_recs, to_fill), roi_frames


def eval_variant(
    test_cids: list[str],
    roi_fits: dict[str, Any],
    m3: SequenceDeselector,
    thresh: float,
    two_tier: bool,
    strict_roi: bool,
    roi_thresh_offset: float,
    nose_check: bool,
) -> dict[str, Any]:
    """Evaluate one gating/thresholding variant on test_ok clips."""
    clips, recs_by_clip = [], {}
    for cid in test_cids:
        cdir = CLIPS_DIR / cid
        base_recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        raw_p = RAW_ROI_DIR / f"{cid}.raw.json"
        raw_recs = json.loads(raw_p.read_text(encoding="utf-8")).get("records", []) if raw_p.exists() else []
        fsize = load_frame_size(cdir)
        expected_uv = roi_fits.get(cid, {}).get("expected_uv", {})
        dets, roi_frames = select_and_fill_v7(base_recs, raw_recs, expected_uv, m3, fsize, two_tier, nose_check)

        orig_idx, X = extract_clip_features_v2(dets, fsize)
        if len(orig_idx) > 0:
            probs = m3.predict_clip_probs(X).copy()
            apply_safety_net(dets, orig_idx, probs, thresh, n_min=6, safety_mode="adaptive")
            if strict_roi:
                roi_th = thresh + roi_thresh_offset
                for idx, p in zip(orig_idx, probs):
                    if int(dets[idx]["frame"]) in roi_frames:
                        dets[idx]["accepted"] = bool(float(p) >= roi_th)

        pts = [
            {"frame": int(r["frame"]), "x": float(kp[0]), "y": float(kp[1]), "kp_conf": float(kp[2]) if len(kp) > 2 else 0.0}
            for r in dets if r.get("accepted") is True and (kp := _F.keypoint(r)) is not None
        ]
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        clips.append({"clip_id": cid, "points": pts, "plane_doc": load_plane_doc(cid), "gt": gt, "frame_size": list(fsize)})
        recs_by_clip[cid] = dets

    return suite.run_suite(clips, [PIPELINE_V2_CFG], output_calibration="scale", single_view_flags=True, records_by_clip=recs_by_clip)


def diff_vs(per_clip: dict[str, Any], ref_per_clip: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Return (wins, regressions) against a reference per-clip error dict."""
    wins, regs = {}, {}
    for cid, err in per_clip.items():
        ref_err = ref_per_clip.get(cid)
        if err is not None and ref_err is not None:
            d = err - ref_err
            if d < -0.1:
                wins[cid] = round(d, 2)
            elif d > 0.1:
                regs[cid] = round(d, 2)
    return wins, regs


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    test_cids = [c for c in splits["b_ok"] if two_view.jump_id_of(c) in set(splits["test_jumps"])]
    roi_fits = json.loads(ROI_FITS_PATH.read_text(encoding="utf-8"))

    ckpt = torch.load(V2_DIR / "bigru.pt", weights_only=False)
    net = BiGRUClassifier(in_dim=len(ckpt["mean"]))
    net.load_state_dict(ckpt["state_dict"])
    m3 = SequenceDeselector(net, ckpt["mean"], ckpt["std"])
    th = float(ckpt["thresh"])

    v3 = json.loads(REPORT_V3_PATH.read_text(encoding="utf-8")).get("bigru_2r_adaptive_n6", {})
    v6 = json.loads(REPORT_V6_PATH.read_text(encoding="utf-8")).get("roi_crop_640_gated", {})
    v3_pc, v6_pc = v3.get("per_clip_err_in", {}), v6.get("per_clip_err_in", {})

    variants = [
        ("1_two_tier", True, False, 0.0, False),
        ("2_strict_roi_t0", False, True, 0.0, False),
        ("2_strict_roi_t10", False, True, 0.10, False),
        ("3_combined_t0", True, True, 0.0, True),
        ("3_combined_t10", True, True, 0.10, True),
    ]

    report: dict[str, Any] = {"baseline_v3": v3, "baseline_v6": v6}
    for name, two_tier, strict_roi, offset, nose_check in variants:
        res = eval_variant(test_cids, roi_fits, m3, th, two_tier, strict_roi, offset, nose_check)
        m1, j = res["M1"]["vs_gt"], res["jump"]["vs_gt0"]
        print(
            f"{name:18s} | M1: {m1['n_ok']}/{m1['n_total']} mean={m1['mean']:.2f} med={m1['median']:.2f} <=6in={m1['<= 6 in']} "
            f"| jump: {j['n_ok']}/{j['n_total']} mean={j['mean']:.2f} med={j['median']:.2f}"
        )
        pc = {c["clip_id"]: c.get("err_in") for c in res["M1"].get("per_clip", [])}
        w3, r3 = diff_vs(pc, v3_pc)
        w6, r6 = diff_vs(pc, v6_pc)
        report[name] = {
            "M1": m1, "jump": j, "per_clip_err_in": pc,
            "wins_vs_v3": w3, "regressions_vs_v3": r3,
            "wins_vs_v6": w6, "regressions_vs_v6": r6,
        }

    OUT_V7.mkdir(parents=True, exist_ok=True)
    (OUT_V7 / "report_v7.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved", OUT_V7 / "report_v7.json")


if __name__ == "__main__":
    main()
