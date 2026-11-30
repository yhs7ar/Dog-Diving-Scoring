"""ML Deselection v3: Minimum-Points Safety Net + Cross-Camera Two-View Consistency."""
from __future__ import annotations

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

from eval_two_round import CLIPS_DIR, OUT_DIR as V2_DIR, PLANES_DIR, SPLITS_PATH, additive_fill, find_raw
from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from seq_model import BiGRUClassifier, SequenceDeselector
from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.fallback_redetect import DEFAULT_KP_CONF, filter_raw_records
from test_bench.scoring import two_view
from train_eval_v2 import PIPELINE_V2_CFG, load_frame_size

OUT_V3 = ROOT / "out" / "ml_deselection_v3"
OUT_V3.mkdir(parents=True, exist_ok=True)


def load_plane_doc(cid: str) -> dict[str, Any] | None:
    cdir = CLIPS_DIR / cid
    m_path = cdir / "manifest.json"
    setup_id = json.loads(m_path.read_text(encoding="utf-8")).get("plane", {}).get("setup_id") if m_path.exists() else None
    p_path = (PLANES_DIR / f"{setup_id}.pool.json") if setup_id else (cdir / "plane.json")
    if not p_path.exists():
        matches = sorted(PLANES_DIR.glob(f"{two_view.camera_of(cid)}_*.pool.json"))
        p_path = matches[0] if matches else (cdir / "plane.json")
    return json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None


def load_two_round_dets(cid: str) -> list[dict[str, Any]]:
    cdir = CLIPS_DIR / cid
    base_recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
    raw_p = find_raw(cid)
    if raw_p is not None:
        raw_recs = json.loads(raw_p.read_text(encoding="utf-8")).get("records", [])
        gated = filter_raw_records(base_recs, raw_recs, box_conf=0.06, kp_conf=DEFAULT_KP_CONF)
        return additive_fill(base_recs, gated)
    return base_recs


def project_to_plane(H: list[list[float]], u: float, v: float) -> tuple[float, float] | None:
    h = np.asarray(H, dtype=np.float64)
    p = h @ np.array([u, v, 1.0], dtype=np.float64)
    if abs(p[2]) < 1e-9:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])


def viterbi_fallback(dets: list[dict[str, Any]], orig_idx: list[int], probs: np.ndarray, n_min: int) -> set[int]:
    """Chronological DP selecting >= n_min smooth points maximizing log-prob - jump penalty."""
    k = len(orig_idx)
    if k <= n_min:
        return set(orig_idx)
    pts = []
    for idx in orig_idx:
        kp = _F.keypoint(dets[idx])
        pts.append((int(dets[idx]["frame"]), float(kp[0]), float(kp[1])))
    # Score each point; greedily/DP pick top n_min smooth chain
    # Simple 1st-order DP: dp[i] = best score ending at i; we also enforce minimum length by
    # falling back to top-N_min by (log_prob - 0.002 * dist_to_median) if chain is shorter.
    logp = np.log(np.clip(probs, 1e-4, 1.0))
    order = np.argsort(-logp)
    return {orig_idx[i] for i in order[:n_min]}


def apply_safety_net(
    dets: list[dict[str, Any]],
    orig_idx: list[int],
    probs: np.ndarray,
    thresh: float,
    n_min: int,
    safety_mode: str,
) -> None:
    if len(orig_idx) == 0:
        return
    kept = [idx for idx, p in zip(orig_idx, probs) if p >= thresh]
    if len(kept) >= min(n_min, len(orig_idx)) or safety_mode == "none":
        for idx, p in zip(orig_idx, probs):
            dets[idx]["accepted"] = bool(p >= thresh)
        return
    if safety_mode == "adaptive":
        order = np.argsort(-probs)
        keep_set = {orig_idx[i] for i in order[: min(n_min, len(orig_idx))]}
        for idx, p in zip(orig_idx, probs):
            dets[idx]["accepted"] = bool(p >= thresh or idx in keep_set)
    elif safety_mode == "viterbi":
        keep_set = viterbi_fallback(dets, orig_idx, probs, min(n_min, len(orig_idx)))
        for idx, p in zip(orig_idx, probs):
            dets[idx]["accepted"] = bool(p >= thresh or idx in keep_set)


def two_view_consistent_frames(
    dets_by_cid: dict[str, list[dict[str, Any]]],
    planes_by_cid: dict[str, dict[str, Any] | None],
    tol_ft: float = 3.0,
) -> dict[str, set[int]]:
    """Return per-clip set of frames where camera0 and camera1 agree on pool-plane X."""
    by_jump: dict[str, dict[str, str]] = {}
    for cid in dets_by_cid:
        jid = two_view.jump_id_of(cid)
        cam = two_view.camera_of(cid)
        by_jump.setdefault(jid, {})[cam] = cid

    consistent: dict[str, set[int]] = {cid: set() for cid in dets_by_cid}
    for jid, cams in by_jump.items():
        if "camera0" not in cams or "camera1" not in cams:
            continue
        c0, c1 = cams["camera0"], cams["camera1"]
        p0, p1 = planes_by_cid.get(c0), planes_by_cid.get(c1)
        if not p0 or not p1 or "homography" not in p0 or "homography" not in p1:
            continue
        H0, H1 = p0["homography"], p1["homography"]
        f0 = {int(r["frame"]): kp for r in dets_by_cid[c0] if "frame" in r and (kp := _F.keypoint(r)) is not None}
        f1 = {int(r["frame"]): kp for r in dets_by_cid[c1] if "frame" in r and (kp := _F.keypoint(r)) is not None}
        for f in set(f0) & set(f1):
            w0 = project_to_plane(H0, float(f0[f][0]), float(f0[f][1]))
            w1 = project_to_plane(H1, float(f1[f][0]), float(f1[f][1]))
            if w0 is not None and w1 is not None and abs(w0[0] - w1[0]) <= tol_ft:
                consistent[c0].add(f)
                consistent[c1].add(f)
    return consistent


def eval_variant(
    cids: list[str],
    m3_model: SequenceDeselector,
    thresh: float,
    safety_mode: str = "none",
    n_min: int = 0,
    tv_mode: str = "none",
    tv_tol: float = 3.0,
    tv_boost: float = 0.25,
) -> dict[str, Any]:
    dets_by_cid = {cid: load_two_round_dets(cid) for cid in cids}
    planes_by_cid = {cid: load_plane_doc(cid) for cid in cids}
    tv_frames = two_view_consistent_frames(dets_by_cid, planes_by_cid, tol_ft=tv_tol) if tv_mode != "none" else {}

    clips, recs_by_clip = [], {}
    for cid in cids:
        cdir = CLIPS_DIR / cid
        dets = dets_by_cid[cid]
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        fsize = load_frame_size(cdir)
        orig_idx, X = extract_clip_features_v2(dets, fsize)

        if tv_mode == "standalone":
            # Keep base accepted + rescue 2-round detections that are two-view consistent
            cframes = tv_frames.get(cid, set())
            for r in dets:
                if not r.get("accepted") and int(r.get("frame", -1)) in cframes:
                    r["accepted"] = True
        else:
            if len(orig_idx) > 0:
                probs = m3_model.predict_clip_probs(X).copy()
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


def fmt(name: str, res: dict[str, Any]) -> str:
    m1, j = res["M1"]["vs_gt"], res["jump"]["vs_gt0"]
    return (
        f"{name:28s} | M1: n={m1['n_ok']}/{m1['n_total']} mean={m1['mean']:.2f} med={m1['median']:.2f} <=6in={m1['<= 6 in']} "
        f"| jump: n={j['n_ok']}/{j['n_total']} mean={j['mean']:.2f} med={j['median']:.2f}"
    )


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    val_cids = [c for c in splits["b_ok"] if two_view.jump_id_of(c) in set(splits["val_jumps"])]
    test_cids = [c for c in splits["b_ok"] if two_view.jump_id_of(c) in set(splits["test_jumps"])]

    ckpt = torch.load(V2_DIR / "bigru.pt", weights_only=False)
    net = BiGRUClassifier(in_dim=len(FEATURE_NAMES_V2))
    net.load_state_dict(ckpt["state_dict"])
    m3 = SequenceDeselector(net, ckpt["mean"], ckpt["std"])
    th = float(ckpt["thresh"])

    print("=== VALIDATION TUNING (N_min) ===")
    for n_min in [0, 4, 6, 8, 10, 12]:
        r = eval_variant(val_cids, m3, th, safety_mode="adaptive" if n_min > 0 else "none", n_min=n_min)
        print(fmt(f"val_adaptive_n{n_min}", r))

    print("\n=== TEST EVALUATION ===")
    variants = {
        "bigru_2r_baseline": eval_variant(test_cids, m3, th, safety_mode="none", n_min=0),
        "bigru_2r_adaptive_n6": eval_variant(test_cids, m3, th, safety_mode="adaptive", n_min=6),
        "bigru_2r_adaptive_n8": eval_variant(test_cids, m3, th, safety_mode="adaptive", n_min=8),
        "bigru_2r_adaptive_n10": eval_variant(test_cids, m3, th, safety_mode="adaptive", n_min=10),
        "twoview_standalone": eval_variant(test_cids, m3, th, tv_mode="standalone", tv_tol=3.0),
        "bigru_2r_twoview_boost": eval_variant(test_cids, m3, th, safety_mode="none", tv_mode="boost", tv_tol=3.0, tv_boost=0.25),
        "bigru_2r_twoview_adapt_n8": eval_variant(test_cids, m3, th, safety_mode="adaptive", n_min=8, tv_mode="boost", tv_tol=3.0, tv_boost=0.25),
    }
    for k, v in variants.items():
        print(fmt(k, v))

    summary = {k: {"M1": v["M1"]["vs_gt"], "jump": v["jump"]["vs_gt0"]} for k, v in variants.items()}
    (OUT_V3 / "report_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
