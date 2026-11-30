#!/usr/bin/env python
"""D1 — feature dump for the pre-bake stage (PLAN-autodeselection.md §6 D1, §3 F1–F11).

Writes ``out/prebake/features/<clip>.csv`` (one row per detection record that carries a
body keypoint) for

* every **old** row with a tailset (the pipeline's own detections, 1,227 across 117 dirs),
* every **raw-only** row from the ``conf=0.03`` re-detect (raw rows whose frame the old set
  does not carry; 772 across the 66 clips that have a raw file).

Read-only with respect to ``analyzed-clips/``: it opens ``detections.json``/``manifest.json``
and writes only under ``out/prebake/features/``.  The D1 gate re-hashes every
``detections.json`` afterwards to prove it.

Usage::

    python out/prebake_features.py                     # the 83 suite clips (D0 copy set)
    python out/prebake_features.py --all               # every analysed dir
    python out/prebake_features.py --clips <clip_id> […]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as M  # noqa: E402
from test_bench.deselection import features as F  # noqa: E402

ROOT = REPO / "analyzed-clips"
OUT = REPO / "out" / "prebake" / "features"
#: The 83 suite clips, as frozen by D0 (`out/prebake/copies/<run_id>/`); the plan's 1,999-row
#: coverage number is stated on this set, so this is the default scope.  ``--all`` widens it.
COPIES = REPO / "out" / "prebake" / "copies"
RAW = Path(os.environ.get(
    "RAW_DIR",
    r"G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging/out"))

COLUMNS = [
    "clip", "camera", "frame", "source", "accepted", "deselected", "has_tailset",
    "px", "py",
    "x_ft", "y_ft", "d_center_ft", "behind_dock_ft", "in_pool", "region",
    "edge_px", "edge_frac",
    "body_px", "body_ratio",
    "run_n", "run_x_span", "run_x_span_ft", "run_y_span", "run_rms_px", "run_radius_px",
    "run_net_dy",
    "run_motion", "run_coherence",
    "d_arc_px", "in_span", "arc_side", "ref_rms_px", "ref_x0", "ref_x1",
    "ref_frame0", "ref_frame1",
    "d_time_px", "dt_bracket", "bracket_dx_px",
    "phase",
    "box_conf", "kp_conf",
]


def _raw_path(cid: str) -> Path:
    return RAW / f"{cid}.raw.json"


def clip_rows(cid: str) -> tuple[list[dict], dict]:
    """Feature rows for one clip plus a coverage record."""
    cdir = ROOT / cid
    det = M.read_json(cdir / "detections.json")
    man = M.read_manifest(cdir)
    meta = man.get("meta") or {}
    size = (int(meta["width"]), int(meta["height"]))
    plane = M.clip_plane(man)
    camera = M.camera_tag(man) or ""

    rp = _raw_path(cid)
    raw_recs = None
    if rp.is_file():
        raw = json.loads(rp.read_text(encoding="utf-8"))
        raw_recs = raw.get("records") or []

    ctx = F.build_context(cid, camera, det, plane, size, raw_records=raw_recs)

    rows: list[dict] = []
    # The union's own rule: the old record wins a frame *when it carries a tailset*; a frame
    # whose old record has none is candidate space for the raw pass.
    old_frames = {int(r["frame"]) for r in det if F.tailset(r) is not None}
    n_old = 0
    for r in det:
        if not F.tailset(r):
            continue
        row = F.features_for(r, ctx, "old")
        if row is None:
            continue
        rows.append(row)
        n_old += 1

    n_raw_only = 0
    if raw_recs:
        for r in raw_recs:
            if not F.tailset(r):
                continue
            if int(r["frame"]) in old_frames:
                continue
            row = F.features_for(r, ctx, "raw")
            if row is None:
                continue
            rows.append(row)
            n_raw_only += 1
    rows.sort(key=lambda d: (d["frame"], 0 if d["source"] == "old" else 1))

    cov = {"clip": cid, "camera": camera, "has_plane": plane is not None,
           "has_raw": raw_recs is not None, "has_ref": ctx.ref is not None,
           "n_old_rows": n_old, "n_raw_only": n_raw_only,
           "n_accepted": len(ctx.accepted),
           "ref_rms_px": None if ctx.ref is None else round(ctx.ref.rms_px, 3)}
    return rows, cov


def write_csv(cid: str, rows: list[dict]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{cid}.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--all", action="store_true",
                    help="every analysed dir, not just the 83 suite clips")
    args = ap.parse_args(argv)

    if args.clips:
        clips = args.clips
    elif args.all:
        clips = sorted(p.name for p in ROOT.iterdir() if (p / "detections.json").is_file())
    else:
        runs = sorted(p for p in COPIES.iterdir() if p.is_dir() and p.name[0].isdigit())
        if runs:
            clips = sorted(p.name for p in runs[-1].iterdir() if (p / "detections.json").is_file())
        else:                                             # no D0 copies on this host
            clips = sorted(p.name for p in ROOT.iterdir()
                           if (p / "detections.json").is_file())
    cov: list[dict] = []
    totals = {"old": 0, "raw": 0, "planes": 0, "refs": 0, "raw_clips": 0}
    for cid in clips:
        rows, c = clip_rows(cid)
        write_csv(cid, rows)
        cov.append(c)
        totals["old"] += c["n_old_rows"]
        totals["raw"] += c["n_raw_only"]
        totals["planes"] += int(c["has_plane"])
        totals["refs"] += int(c["has_ref"])
        totals["raw_clips"] += int(c["has_raw"])

    idx = OUT / "_coverage.json"
    idx.write_text(json.dumps({"clips": len(clips), "totals": totals, "per_clip": cov},
                              indent=1), encoding="utf-8")
    print(f"clips {len(clips)}  old rows {totals['old']}  raw-only rows {totals['raw']}  "
          f"total {totals['old'] + totals['raw']}")
    print(f"plane docs {totals['planes']}/{len(clips)}  reference fits {totals['refs']}/{len(clips)}  "
          f"clips with raw {totals['raw_clips']}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
