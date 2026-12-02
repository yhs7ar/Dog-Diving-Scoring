"""Compare PyTorch (.pt) vs TensorRT (.engine) detections using the exact end-to-end-app pipeline.

Applies identical:
  1. Auto-deselection: end-to-end-app v4 BiGRU deselection (bigru_v4.pt + safety net + pre-takeoff gate + candidate recovery)
  2. Scoring: end-to-end-app/configs/pipeline_v4.json (traj_v2, selection=all, n_points=20, takeoff_prior=True, output_calibration=scale, single_view_flags=True)
  3. Error analysis: MAE, RMSE, bias, median abs error, within 6"/12", failure counts, and per-clip diff.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TB_SRC = ROOT / "src"
E2E_ROOT = ROOT.parent / "end-to-end-app"
E2E_SRC = E2E_ROOT / "src"

if str(TB_SRC) not in sys.path:
    sys.path.insert(0, str(TB_SRC))

from dog_diving import trajectory as traj_mod  # noqa: E402
from test_bench import ingest as ingest_mod  # noqa: E402
from test_bench import manifest as man_mod  # noqa: E402
from test_bench import suite as suite_mod  # noqa: E402

# Preload dog_diving.deselection.features from test_bench.deselection.features
import types as _types  # noqa: E402
from test_bench.deselection import features as _tb_feat  # noqa: E402
from test_bench import fallback_redetect as _tb_fb  # noqa: E402
_desel_pkg = _types.ModuleType("dog_diving.deselection")
_desel_pkg.__path__ = [str(E2E_SRC / "dog_diving" / "deselection")]
sys.modules["dog_diving.deselection"] = _desel_pkg
sys.modules["dog_diving.deselection.features"] = _tb_feat
sys.modules["dog_diving.fallback_redetect"] = _tb_fb
from dog_diving.deselection.ml_bigru import BiGRUClassifier as _BiGRU, SequenceDeselector as _SeqDesel, load_deselector as _load_desel  # noqa: E402
_BiGRU.load = classmethod(lambda cls, p: _load_desel(p)[0])
_SeqDesel.predict_proba = lambda self, X: self.predict_clip_probs(X)
from dog_diving.deselection.v4_deselect import deselect_v4  # noqa: E402

DEFAULT_BIGRU = E2E_ROOT / "models" / "bigru_v4.pt"
DEFAULT_E2E_CFG = E2E_ROOT / "configs" / "pipeline_v4.json"
DEFAULT_CLIPS_DIR = ROOT / "analyzed-clips"
DEFAULT_TRT_DIR = ROOT / "data" / "clips_tensorrt"


def run_pipeline_for_source(
    source_name: str,
    clips_dir: Path,
    det_root: Path | None,
    bigru_path: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run deselection + scoring for either 'pt' (det_root=None) or 'trt' (det_root=clips_tensorrt)."""
    ids = sorted(
        p.name for p in clips_dir.iterdir()
        if p.is_dir() and (p / "manifest.json").is_file()
    )

    prepared_clips = []
    records_by_clip: dict[str, list[dict[str, Any]]] = {}
    desel_stats = {
        "n_clips": 0,
        "total_records": 0,
        "accepted_before_desel": 0,
        "accepted_after_desel": 0,
        "deselected_by_v4": 0,
        "clips_lt_8_accepted": 0,
    }

    for cid in ids:
        cdir = clips_dir / cid
        man = man_mod.read_manifest(cdir)
        if man.get("classification") in cfg.get("exclude_classifications", ["recording_error"]):
            continue

        det_path = (det_root / cid / "detections_v4.json") if det_root is not None else (cdir / "detections.json")
        if not det_path.is_file():
            continue

        raw_recs = man_mod.read_json(det_path)
        recs = copy.deepcopy(raw_recs)
        w, h = int(man["meta"]["width"]), int(man["meta"]["height"])

        n_before = sum(1 for r in recs if r.get("accepted"))
        deselect_v4(recs, frame_size=(w, h), bigru_path=bigru_path)
        n_after = sum(1 for r in recs if r.get("accepted"))

        desel_stats["n_clips"] += 1
        desel_stats["total_records"] += len(recs)
        desel_stats["accepted_before_desel"] += n_before
        desel_stats["accepted_after_desel"] += n_after
        desel_stats["deselected_by_v4"] += max(0, n_before - n_after)
        if n_after < 8:
            desel_stats["clips_lt_8_accepted"] += 1

        records_by_clip[cid] = recs
        points = traj_mod.assemble(recs)
        plane = man_mod.clip_plane(man)
        if plane is None:
            sid = (man.get("plane") or {}).get("setup_id")
            if sid:
                p_file = ROOT / "planes" / f"{sid}.pool.json"
                if p_file.is_file():
                    plane = man_mod.read_json(p_file)
            if plane is None:
                cam_prefix = "camera0_" if "camera0" in cid else ("camera1_" if "camera1" in cid else None)
                if cam_prefix:
                    matches = sorted((ROOT / "planes").glob(f"{cam_prefix}*.pool.json"))
                    if matches:
                        plane = man_mod.read_json(matches[0])
        gt = (
            man_mod.read_json(cdir / "ground_truth.json")
            if (cdir / "ground_truth.json").is_file()
            else {"gt_in": None, "judge_present": False}
        )
        prepared_clips.append({
            "clip_id": cid,
            "points": points,
            "plane_doc": plane,
            "gt": gt,
            "frame_size": [w, h],
        })

    methods = [dict(m) for m in cfg["methods"]]
    for m in methods:
        if m.get("method") == "traj_v2":
            m["method"] = "traj_1_2"
    res = suite_mod.run_suite(
        prepared_clips,
        methods,
        triangulate_y=bool(cfg.get("triangulate_y", False)),
        output_calibration=str(cfg.get("output_calibration", "scale")),
        single_view_flags=bool(cfg.get("single_view_flags", True)),
        records_by_clip=records_by_clip,
    )

    per_clip = {}
    errs = []
    within_6 = 0
    within_12 = 0
    n_failed = 0
    for row in res["rows"]:
        cid = row["clip_id"]
        run0 = row["runs"][0]
        err_in = run0.get("score_error_in")
        pred_in = run0.get("score", {}).get("distance_in")
        gt_in = row["gt"].get("gt_in")
        signed_err = (pred_in - gt_in) if (pred_in is not None and gt_in is not None) else None
        per_clip[cid] = {
            "gt_in": gt_in,
            "pred_in": pred_in,
            "err_in": signed_err,
            "abs_err_in": err_in,
            "status": run0.get("score", {}).get("status"),
        }
        if err_in is not None and not math.isnan(err_in):
            errs.append(err_in)
            if err_in <= 6.0:
                within_6 += 1
            if err_in <= 12.0:
                within_12 += 1
        elif gt_in is not None:
            n_failed += 1

    n_scored = len(errs)
    mae = (sum(errs) / n_scored) if n_scored else None
    rmse = math.sqrt(sum(e * e for e in errs) / n_scored) if n_scored else None
    signed_errs = [v["err_in"] for v in per_clip.values() if v["err_in"] is not None]
    bias = (sum(signed_errs) / len(signed_errs)) if signed_errs else None
    sorted_errs = sorted(errs)
    median_err = sorted_errs[n_scored // 2] if n_scored else None

    summary = {
        "source": source_name,
        "deselection": desel_stats,
        "scoring": {
            "n_scored": n_scored,
            "n_failed": n_failed,
            "mae_in": round(mae, 3) if mae is not None else None,
            "rmse_in": round(rmse, 3) if rmse is not None else None,
            "bias_in": round(bias, 3) if bias is not None else None,
            "median_abs_err_in": round(median_err, 3) if median_err is not None else None,
            "max_abs_err_in": round(max(errs), 3) if errs else None,
            "within_6in_pct": round(100.0 * within_6 / n_scored, 2) if n_scored else None,
            "within_12in_pct": round(100.0 * within_12 / n_scored, 2) if n_scored else None,
        },
        "two_view": res.get("two_view", {}).get("averages"),
        "per_clip": per_clip,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare PT vs TRT on test-bench-11-7-right.")
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--pt-dir", type=Path, default=None)
    parser.add_argument("--trt-dir", type=Path, default=DEFAULT_TRT_DIR)
    parser.add_argument("--bigru", type=Path, default=DEFAULT_BIGRU)
    parser.add_argument("--config", type=Path, default=DEFAULT_E2E_CFG)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "pt_vs_trt_comparison.json")
    args = parser.parse_args()

    cfg = man_mod.read_json(args.config)
    print(f"Using config: {args.config} (method={cfg['methods'][0]['method']}, selection={cfg['methods'][0]['selection']})")

    pt_res = run_pipeline_for_source("pytorch", args.clips_dir, args.pt_dir, args.bigru, cfg)
    trt_res = run_pipeline_for_source("tensorrt", args.clips_dir, args.trt_dir, args.bigru, cfg)

    # Error analysis diff
    diffs = []
    for cid, pt_c in pt_res["per_clip"].items():
        trt_c = trt_res["per_clip"].get(cid)
        if not trt_c:
            continue
        if pt_c["abs_err_in"] is not None and trt_c["abs_err_in"] is not None:
            diffs.append({
                "clip_id": cid,
                "gt_in": pt_c["gt_in"],
                "pt_pred_in": pt_c["pred_in"],
                "trt_pred_in": trt_c["pred_in"],
                "pt_abs_err_in": pt_c["abs_err_in"],
                "trt_abs_err_in": trt_c["abs_err_in"],
                "delta_abs_err_in": round(trt_c["abs_err_in"] - pt_c["abs_err_in"], 3),
            })
    diffs.sort(key=lambda d: abs(d["delta_abs_err_in"]), reverse=True)

    report = {
        "config": cfg,
        "pytorch": pt_res,
        "tensorrt": trt_res,
        "top_diffs": diffs[:15],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    man_mod.write_json(args.out, report)

    print("\n=== COMPARISON SUMMARY ===")
    for label, r in [("PyTorch (.pt)", pt_res), ("TensorRT (.engine)", trt_res)]:
        d = r["deselection"]
        s = r["scoring"]
        print(f"\n[{label}]")
        print(f"  Clips: {d['n_clips']} | Total dets: {d['total_records']} | Acc before: {d['accepted_before_desel']} | Acc after: {d['accepted_after_desel']} | <8 acc clips: {d['clips_lt_8_accepted']}")
        print(f"  Scored: {s['n_scored']} | Failed: {s['n_failed']} | MAE: {s['mae_in']} in | RMSE: {s['rmse_in']} in | Bias: {s['bias_in']} in | Median: {s['median_abs_err_in']} in | <=6\": {s['within_6in_pct']}% | <=12\": {s['within_12in_pct']}%")
    print(f"\nFull report saved to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
