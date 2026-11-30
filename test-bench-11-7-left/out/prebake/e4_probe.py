"""E4 probe — what R3 (trainer) and R4 (one body per frame) can see on the bake table.

Read-only over ``out/prebake/copies``.  Writes only ``out/prebake/E4_probe.json``.
The point is to size the two sentences before writing them into ``rules.py``:
* R3's three conjuncts (static in world ft over >=1 s, behind the dock edge, on no chain that
  reaches the water) — how many rows carry each, and on which label class;
* R4's premise (a frame holds one dog position) — how many frames in the old table carry more
  than one row at all, and how many of those are near-duplicates (<=3 px).
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
sys.path.insert(0, str(ROOT / "src"))

from test_bench import manifest as M                        # noqa: E402
from test_bench.deselection import apply as A              # noqa: E402
from test_bench.deselection import features as F           # noqa: E402
from test_bench.deselection import geometry as G           # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
AUDIT = ROOT / "out" / "deselected_audit.csv"


def causes() -> dict[tuple[str, str], str]:
    out = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["clip"], str(int(r["frame"])))] = r["cause"]
    return out


def main() -> int:
    cs = causes()
    clip_ids = sorted(p.name for p in BASE.iterdir()
                      if p.is_dir() and (p / "detections.json").is_file())
    rows = []
    multi = Counter()
    near_dup = Counter()
    for cid in clip_ids:
        cdir = BASE / cid
        man = M.read_manifest(cdir)
        recs = M.read_json(cdir / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        ctx = F.build_context(cid, A.camera_of(cid), recs, M.clip_plane(man), size)
        by_frame = defaultdict(list)
        for rec in recs:
            k = F.keypoint(rec)
            if k is None:
                continue
            by_frame[int(rec["frame"])].append(rec)
        for f, lst in by_frame.items():
            if len(lst) > 1:
                multi["frames_with_multi"] += 1
                multi["rows_in_multi"] += len(lst)
                pts = [F.keypoint(r) for r in lst]
                px = [(float(p[0]), float(p[1])) for p in pts]
                far = max(np.hypot(a[0] - b[0], a[1] - b[1])
                          for i, a in enumerate(px) for b in px[i + 1:])
                if far <= 3.0:
                    near_dup["frames"] += 1
                    near_dup["rows"] += len(lst)
                multi.setdefault("max_multi", 0)
                multi["max_multi"] = max(multi["max_multi"], len(lst))
        for rec in recs:
            row = F.features_for(rec, ctx, "old")
            if row is None:
                continue
            cause = cs.get((cid, str(int(rec["frame"]))))
            rows.append({"clip": cid, "frame": int(rec["frame"]),
                         "accepted": bool(rec.get("accepted")),
                         "deselected": bool(rec.get("deselected")),
                         "cause": cause, "x_ft": row.get("x_ft"),
                         "y_ft": row.get("y_ft"), "in_pool": row.get("in_pool"),
                         "behind_dock_ft": row.get("behind_dock_ft"),
                         "run_n": row.get("run_n"), "run_x_span_ft": row.get("run_x_span_ft"),
                         "run_x_span": row.get("run_x_span"), "run_y_span": row.get("run_y_span"),
                         "run_radius_px": row.get("run_radius_px"),
                         "run_motion": row.get("run_motion"), "run_net_dy": row.get("run_net_dy"),
                         "phase": row.get("phase"), "px": row["px"], "py": row["py"],
                         "edge_frac": row.get("edge_frac")})

    # --- R3 conjuncts, per class -----------------------------------------------------------
    def cls(r):
        if r["accepted"]:
            return "accepted"
        if r["deselected"]:
            return f"des::{r['cause']}"
        return "other"

    # Chain-level world span: needs the chain, so recompute per (clip, run) from the rows.
    chains = defaultdict(list)
    for r in rows:
        chains[(r["clip"], r["run_n"], r["run_x_span"])].append(r)
    agg = defaultdict(lambda: Counter())
    for key, members in chains.items():
        span_ft = [m["run_x_span_ft"] for m in members if m["run_x_span_ft"] is not None]
        duration_s = (max(m["frame"] for m in members)
                      - min(m["frame"] for m in members) + 1) / 30.0
        static_w = bool(span_ft) and max(span_ft) < 0.5
        static_px = (all(m["run_x_span"] is not None for m in members)
                     and max(m["run_x_span"] for m in members) < 20.0
                     and max(m["run_y_span"] for m in members) < 20.0)
        long = duration_s >= 1.0
        behind = all((m["behind_dock_ft"] or 0.0) > 0 for m in members if m["x_ft"] is not None)
        reached = any(m["in_pool"] for m in members if m["in_pool"] is not None)
        for m in members:
            c = agg[cls(m)]
            c["n"] += 1
            c["long"] += long
            c["static_world"] += static_w
            c["static_px"] += static_px
            c["behind"] += behind
            c["reaches_water"] += reached
            c["R3_world"] += long and static_w and behind and not reached
            c["R3_px"] += long and static_px and behind and not reached
            c["R3_world_no_water"] += long and static_w and not reached
            c["static_world_only"] += static_w and long

    out = {"scope": {"clips": len(clip_ids), "rows": len(rows),
                     "accepted": sum(r["accepted"] for r in rows),
                     "deselected": sum(r["deselected"] for r in rows)},
           "r4": {"multi": dict(multi), "near_duplicate": dict(near_dup)},
           "r3": {k: dict(v) for k, v in sorted(agg.items())}}
    (PRE / "E4_probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["scope"]))
    print("r4", out["r4"])
    keys = ["n", "long", "static_world", "static_px", "behind", "reaches_water",
            "R3_world", "R3_px", "R3_world_no_water", "static_world_only"]
    print(f"{'class':28s}" + "".join(f"{k[:12]:>14s}" for k in keys))
    for k, v in out["r3"].items():
        print(f"{k:28s}" + "".join(f"{v.get(x,0):14d}" for x in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
