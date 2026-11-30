"""Consolidated v3 pipeline evaluation entrypoint (2-round detection + BiGRU adaptive n_min=8)."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

from test_bench import suite
from test_bench.deselection import features as _F
from test_bench.deselection.ml_bigru import deselect_records, load_deselector
from test_bench.scoring import two_view

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLIPS_DIR = ROOT / "analyzed-clips"
PLANES_DIR = ROOT / "planes"
SPLITS_PATH = ROOT / "out" / "ml_deselection" / "splits.json"
DEFAULT_CFG_PATH = ROOT / "configs" / "pipeline_v2.json"
REPORT_V3_PATH = ROOT / "out" / "ml_deselection_v3" / "report_v3.json"
EXCLUDED_STATUSES = {"recording_error", "missing_frames"}


def load_plane_doc(cid: str) -> dict[str, Any] | None:
    """Load the pool plane document for ``cid`` (falling back to clip-local ``plane.json``)."""
    cdir = CLIPS_DIR / cid
    m_path = cdir / "manifest.json"
    setup_id = (
        json.loads(m_path.read_text(encoding="utf-8")).get("plane", {}).get("setup_id")
        if m_path.exists()
        else None
    )
    p_path = (PLANES_DIR / f"{setup_id}.pool.json") if setup_id else (cdir / "plane.json")
    if not p_path.exists():
        matches = sorted(PLANES_DIR.glob(f"{two_view.camera_of(cid)}_*.pool.json"))
        p_path = matches[0] if matches else (cdir / "plane.json")
    return json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None


def find_raw(cid: str, raw_dir: pathlib.Path | None = None) -> pathlib.Path | None:
    """Locate round-2 raw detections for ``cid``."""
    if raw_dir is not None:
        p = raw_dir / f"{cid}.raw.json"
        return p if p.exists() else None
    for sub in ("fallback_redetect_all", "fallback_redetect"):
        p = ROOT / "out" / sub / "raw" / f"{cid}.raw.json"
        if p.exists():
            return p
    return None


def load_frame_size(cdir: pathlib.Path) -> tuple[int, int]:
    """Read ``(width, height)`` from ``manifest.json`` or default to ``(1920, 1080)``."""
    m_path = cdir / "manifest.json"
    if m_path.exists():
        m = json.loads(m_path.read_text(encoding="utf-8"))
        w = m.get("video", {}).get("width") or m.get("width")
        h = m.get("video", {}).get("height") or m.get("height")
        if w and h:
            return int(w), int(h)
    return 1920, 1080


def select_clip_ids(split: str) -> list[str]:
    """Select clip IDs for ``test`` (from splits.json) or ``all`` valid clips."""
    if split == "test":
        splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
        test_jumps = set(splits["test_jumps"])
        return [c for c in splits["b_ok"] if two_view.jump_id_of(c) in test_jumps]
    if split == "all":
        cids: list[str] = []
        for cdir in sorted(CLIPS_DIR.iterdir()):
            if not cdir.is_dir() or not (cdir / "detections.json").is_file():
                continue
            m_path = cdir / "manifest.json"
            if m_path.is_file():
                status = json.loads(m_path.read_text(encoding="utf-8")).get("status")
                if status in EXCLUDED_STATUSES:
                    continue
            cids.append(cdir.name)
        return cids
    raise ValueError(f"Unknown split {split!r}; expected 'test' or 'all'")


def run_v3_eval(
    cfg_path: pathlib.Path = DEFAULT_CFG_PATH,
    split: str = "test",
    raw_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run the v3 pipeline on ``split`` and return suite results + per-clip stats."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    desel_cfg = cfg["deselection"]
    model, thresh = load_deselector(ROOT / desel_cfg["model_path"])
    cids = select_clip_ids(split)

    clips: list[dict[str, Any]] = []
    records_by_clip: dict[str, list[dict[str, Any]]] = {}
    clip_stats: dict[str, dict[str, Any]] = {}

    for cid in cids:
        cdir = CLIPS_DIR / cid
        base_recs = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        raw_p = find_raw(cid, raw_dir=raw_dir)
        raw_recs = (
            json.loads(raw_p.read_text(encoding="utf-8")).get("records", [])
            if raw_p is not None
            else None
        )
        frame_size = load_frame_size(cdir)
        dets = deselect_records(
            base_recs,
            frame_size,
            model,
            thresh,
            raw_recs=raw_recs,
            n_min=int(desel_cfg["n_min"]),
            box_conf=float(desel_cfg["box_conf"]),
            kp_conf=float(desel_cfg.get("kp_conf", 0.30)),
            safety_mode=str(desel_cfg.get("safety_mode", "adaptive")),
        )
        clip_stats[cid] = {
            "n_base": len(base_recs),
            "n_2r": len(dets),
            "n_accepted": sum(1 for r in dets if r.get("accepted")),
        }
        records_by_clip[cid] = dets
        gt_path = cdir / "ground_truth.json"
        gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.is_file() else {"gt_in": None, "judge_present": False}
        pts = [
            {
                "frame": int(r["frame"]),
                "x": float(kp[0]),
                "y": float(kp[1]),
                "kp_conf": float(kp[2]) if len(kp) > 2 else 0.0,
            }
            for r in dets
            if r.get("accepted") is True and (kp := _F.keypoint(r)) is not None
        ]
        clips.append({
            "clip_id": cid,
            "points": pts,
            "gt": gt,
            "plane_doc": load_plane_doc(cid),
            "frame_size": list(frame_size),
        })

    res = suite.run_suite(
        clips,
        [cfg],
        output_calibration=cfg.get("output_calibration", "scale"),
        single_view_flags=bool(cfg.get("single_view_flags", True)),
        records_by_clip=records_by_clip,
    )
    res["clip_stats"] = clip_stats
    return res


def _rmse(errs: list[float]) -> float | None:
    return math.sqrt(sum(e * e for e in errs) / len(errs)) if errs else None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run v3 pipeline (2-round + BiGRU adaptive n_min=8).")
    p.add_argument("--config", type=pathlib.Path, default=DEFAULT_CFG_PATH)
    p.add_argument("--split", choices=("test", "all"), default="test")
    p.add_argument("--raw-dir", type=pathlib.Path, default=None)
    p.add_argument("--out", type=pathlib.Path, default=None)
    args = p.parse_args(argv)

    res = run_v3_eval(cfg_path=args.config, split=args.split, raw_dir=args.raw_dir)
    m1 = res["M1"]["vs_gt"]
    jmp = res["jump"]["vs_gt0"]
    clip_errs = [abs(float(r["runs"][0]["score_error_in"])) for r in res["rows"] if r["runs"][0].get("score_error_in") is not None]
    print("=== AGGREGATE METRICS ===")
    print(f"M1 (vs_gt):   {m1.get('n_ok')}/{m1.get('n_total')} | MAE={m1.get('mean_in')} | RMSE={_rmse(clip_errs)} | median={m1.get('median_in')}")
    print(f"Jump (vs_gt0): {jmp.get('n_ok')}/{jmp.get('n_total')} | MAE={jmp.get('mean_in')} | median={jmp.get('median_in')}")

    print("\n=== PER-CLIP BREAKDOWN ===")
    for row in res["rows"]:
        cid = row["clip_id"]
        run = row["runs"][0]
        st = res["clip_stats"][cid]
        err = run.get("score_error_in")
        err_str = f"{err:.2f} in" if err is not None else "N/A"
        reason = run.get("reason") or run.get("error") or ""
        print(f"{cid:20s} | n_base={st['n_base']:3d} | n_2r={st['n_2r']:3d} | n_acc={st['n_accepted']:3d} | m1_err={err_str:>8s} | status={run.get('status', 'ok')} {reason}")

    if args.split == "test" and REPORT_V3_PATH.exists():
        ref = json.loads(REPORT_V3_PATH.read_text(encoding="utf-8")).get("bigru_2r_adaptive_n8")
        if ref:
            print("\n=== PARITY CHECK vs report_v3.json ===")
            print(f"ref M1:   {ref['M1']['n_ok']}/{ref['M1']['n_total']} | mean={ref['M1']['mean_in']:.2f} | median={ref['M1']['median_in']:.2f}")
            print(f"ref Jump: {ref['jump']['n_ok']}/{ref['jump']['n_total']} | mean={ref['jump']['mean_in']:.2f} | median={ref['jump']['median_in']:.2f}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
