"""Evaluate 2-round iterative deselection for all 4 v3 methods on test."""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Callable

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v2"))
sys.path.insert(0, str(ROOT / "out" / "ml_deselection_v3"))

from features_v2 import FEATURE_NAMES_V2, extract_clip_features_v2
from methods_dp_irls import irls_parabolic_deselect, viterbi_dp_deselect
from tcn_model import TCNClassifier, TCNDeselector
from train_eval_v3 import (
    OUT_DIR,
    SPLITS_PATH,
    collect_clips_v3,
    eval_mask_fn,
    run_suite_with_fn,
    summarize_baseline_on_test,
)
from two_view_consistency import two_view_consistency_deselect
from test_bench.scoring import two_view


def _two_round_single(
    dets: list[dict[str, Any]],
    fsize: tuple[int, int],
    single_fn: Callable[[list[dict[str, Any]], tuple[int, int]], tuple[list[int], np.ndarray]],
) -> tuple[list[int], np.ndarray]:
    """Run single_fn twice: Round 1 filters dets, Round 2 re-runs on survivors."""
    idx1, keep1 = single_fn(dets, fsize)
    if len(idx1) == 0:
        return [], np.zeros(0, dtype=bool)
    kept_indices_1 = [idx1[k] for k, flag in enumerate(keep1) if flag]
    if not kept_indices_1:
        return idx1, keep1

    sub_dets = [dets[i] for i in kept_indices_1]
    sub_idx2, keep2 = single_fn(sub_dets, fsize)
    final_kept_set = {kept_indices_1[sub_idx2[k]] for k, flag in enumerate(keep2) if flag}
    final_keep = np.array([i in final_kept_set for i in idx1], dtype=bool)
    return idx1, final_keep


def main() -> None:
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    r3 = json.loads((OUT_DIR / "report_v3.json").read_text(encoding="utf-8"))
    b_ok = splits["b_ok"]
    test_ok = [c for c in b_ok if two_view.jump_id_of(c) in set(splits["test_jumps"])]
    _, test_raw = collect_clips_v3(test_ok)

    dp_p = r3["val_best"]["viterbi_dp"]["params"]
    irls_p = r3["val_best"]["irls_parabolic"]["params"]
    tv_p = r3["val_best"]["two_view_epipolar"]["params"]

    ckpt = torch.load(OUT_DIR / "tcn.pt", map_location="cpu", weights_only=False)
    tcn_net = TCNClassifier(in_dim=len(FEATURE_NAMES_V2))
    tcn_net.load_state_dict(ckpt["state_dict"])
    tcn_model = TCNDeselector(tcn_net, ckpt["mean"], ckpt["std"])
    tcn_thresh = float(ckpt["thresh"])

    def dp_2r(cid: str, dets: list[dict[str, Any]], fs: tuple[int, int], p: Any) -> tuple[list[int], np.ndarray]:
        return _two_round_single(dets, fs, lambda d, f: viterbi_dp_deselect(d, f, **dp_p))

    def irls_2r(cid: str, dets: list[dict[str, Any]], fs: tuple[int, int], p: Any) -> tuple[list[int], np.ndarray]:
        return _two_round_single(dets, fs, lambda d, f: irls_parabolic_deselect(d, f, **irls_p))

    def tcn_2r(cid: str, dets: list[dict[str, Any]], fs: tuple[int, int], p: Any) -> tuple[list[int], np.ndarray]:
        def _once(d: list[dict[str, Any]], f: tuple[int, int]) -> tuple[list[int], np.ndarray]:
            oi, X = extract_clip_features_v2(d, f)
            if not oi:
                return [], np.zeros(0, dtype=bool)
            return oi, tcn_model.predict_clip_probs(X) >= tcn_thresh
        return _two_round_single(dets, fs, _once)

    # Precompute Round-1 survivors for two-view so partner uses Round-1 survivors in Round 2
    tv_r1_dets: dict[str, list[dict[str, Any]]] = {}
    for cid in test_ok:
        d = test_raw[cid]
        jid = two_view.jump_id_of(cid)
        oc = "camera1" if two_view.camera_of(cid) == "camera0" else "camera0"
        ocid = f"{jid}_{oc}"
        odets = test_raw[ocid]["dets"] if ocid in test_raw else None
        oplane = test_raw[ocid]["plane_doc"] if ocid in test_raw else None
        oi, keep = two_view_consistency_deselect(d["dets"], d["plane_doc"], odets, oplane, **tv_p)
        kept_set = {oi[k] for k, fl in enumerate(keep) if fl}
        tv_r1_dets[cid] = [d["dets"][i] for i in range(len(d["dets"])) if i in kept_set]

    def tv_2r(cid: str, dets: list[dict[str, Any]], fs: tuple[int, int], p: Any) -> tuple[list[int], np.ndarray]:
        jid = two_view.jump_id_of(cid)
        oc = "camera1" if two_view.camera_of(cid) == "camera0" else "camera0"
        ocid = f"{jid}_{oc}"
        odets1 = test_raw[ocid]["dets"] if ocid in test_raw else None
        oplane = test_raw[ocid]["plane_doc"] if ocid in test_raw else None
        oi1, keep1 = two_view_consistency_deselect(dets, p, odets1, oplane, **tv_p)
        kept1 = [oi1[k] for k, fl in enumerate(keep1) if fl]
        if not kept1:
            return oi1, keep1
        sub_dets = [dets[i] for i in kept1]
        odets2 = tv_r1_dets.get(ocid)
        oi2, keep2 = two_view_consistency_deselect(sub_dets, p, odets2, oplane, **tv_p)
        final_set = {kept1[oi2[k]] for k, fl in enumerate(keep2) if fl}
        return oi1, np.array([i in final_set for i in oi1], dtype=bool)

    methods = {
        "viterbi_dp_2r": dp_2r,
        "irls_parabolic_2r": irls_2r,
        "tcn_1d_2r": tcn_2r,
        "two_view_epipolar_2r": tv_2r,
    }
    test_point_metrics = {name: eval_mask_fn(test_ok, test_raw, fn) for name, fn in methods.items()}
    suites = {name: run_suite_with_fn(test_ok, test_raw, fn) for name, fn in methods.items()}
    report = {
        "test_point_metrics": test_point_metrics,
        "test_M1": {k: v["M1"]["vs_gt"] for k, v in suites.items()},
        "test_jump": {k: v["jump"]["vs_gt0"] for k, v in suites.items()},
    }
    (OUT_DIR / "report_v3_2round.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== 2-ROUND TEST POINT METRICS ===")
    for name, m in test_point_metrics.items():
        print(f"{name:22s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} F2={m['f2']:.3f} CM={m['cm']}")
    print("\n=== 2-ROUND TEST DOWNSTREAM M1 & JUMP ===")
    for name in methods:
        m1 = report["test_M1"][name]
        jmp = report["test_jump"][name]
        print(f"{name:22s} n_ok={m1['n_ok']}/{m1['n_total']} mean={m1['mean']:.2f} med={m1['median']:.2f} <=6={m1['le_6']} | jump n_ok={jmp['n_ok']}/{jmp['n_total']} mean={jmp['mean']:.2f}")


if __name__ == "__main__":
    main()
