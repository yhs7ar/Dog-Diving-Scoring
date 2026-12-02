"""Convert per-clip detections_v4.json directories into consolidated Parquet files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("clip_id", pa.string()),
    ("frame", pa.int32()),
    ("accepted", pa.bool_()),
    ("deselected", pa.bool_()),
    ("reject_reason", pa.string()),
    ("box_conf", pa.float32()),
    ("track_id", pa.int32()),
    ("nose_x", pa.float32()),
    ("nose_y", pa.float32()),
    ("nose_conf", pa.float32()),
    ("tailset_x", pa.float32()),
    ("tailset_y", pa.float32()),
    ("tailset_conf", pa.float32()),
    ("n_candidates", pa.int16()),
    ("candidates_json", pa.string()),
])


def _kp(pt: list[float] | None) -> tuple[float | None, float | None, float | None]:
    if not pt or len(pt) < 2:
        return None, None, None
    return float(pt[0]), float(pt[1]), (float(pt[2]) if len(pt) > 2 and pt[2] is not None else None)


def convert_dir(src_dir: Path, out_path: Path, filename: str = "detections_v4.json") -> tuple[int, int]:
    rows: list[dict[str, Any]] = []
    clips = sorted(p for p in src_dir.iterdir() if p.is_dir() and (p / filename).is_file())
    for cdir in clips:
        recs = json.loads((cdir / filename).read_text(encoding="utf-8"))
        for i, r in enumerate(recs):
            nx, ny, nc = _kp(r.get("nose"))
            tx, ty, tc = _kp(r.get("tailset"))
            cands = r.get("candidates") or []
            rows.append({
                "clip_id": cdir.name,
                "frame": int(r.get("frame", i)),
                "accepted": bool(r.get("accepted", False)),
                "deselected": r.get("deselected"),
                "reject_reason": r.get("reject_reason"),
                "box_conf": float(r["box_conf"]) if r.get("box_conf") is not None else None,
                "track_id": int(r["track_id"]) if r.get("track_id") is not None else None,
                "nose_x": nx, "nose_y": ny, "nose_conf": nc,
                "tailset_x": tx, "tailset_y": ty, "tailset_conf": tc,
                "n_candidates": len(cands),
                "candidates_json": json.dumps(cands) if cands else None,
            })
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    return len(clips), len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--analyzed-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.analyzed_dir is not None:
        for fname, out_name in [("detections.json", "analyzed_clips_detections.parquet"), ("detections_v4.json", "analyzed_clips_detections_v4.parquet")]:
            n_clips, n_rows = convert_dir(args.analyzed_dir, args.out_dir / out_name, filename=fname)
            sz = (args.out_dir / out_name).stat().st_size / 1024.0
            print(f"{out_name}: {n_clips} clips, {n_rows} rows, {sz:.1f} KB")
        return 0
    for sub, name in [("clips_pytorch", "detections_v4_pt.parquet"), ("clips_tensorrt", "detections_v4_trt.parquet")]:
        n_clips, n_rows = convert_dir(args.raw_root / sub, args.out_dir / name)
        sz = (args.out_dir / name).stat().st_size / 1024.0
        print(f"{name}: {n_clips} clips, {n_rows} rows, {sz:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
