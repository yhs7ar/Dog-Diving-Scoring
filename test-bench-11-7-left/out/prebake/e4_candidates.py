"""E4 candidate probe — how many frames carry >=2 candidate rows (R4's population).

Read-only.  Writes ``out/prebake/E4_candidates.json``.
"""
from __future__ import annotations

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
from test_bench.deselection import rules as RU             # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"


def main() -> int:
    clip_ids = sorted(p.name for p in BASE.iterdir()
                      if p.is_dir() and (p / "detections.json").is_file())
    tally = Counter()
    per_clip = {}
    spreads = []
    model_gap = []
    for cid in clip_ids:
        cdir = BASE / cid
        raw = A.load_raw(cid, "raw")
        if not raw:
            tally["clips_no_raw"] += 1
            continue
        man = M.read_manifest(cdir)
        recs = M.read_json(cdir / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        cands = A._candidates(recs, raw)
        tally["clips_with_raw"] += 1
        tally["candidates"] += len(cands)
        if not cands:
            continue
        ctx = F.build_context(cid, A.camera_of(cid), recs, M.clip_plane(man), size,
                              raw_records=cands)
        rows = [r for r in (F.features_for(c, ctx, "raw") for c in cands) if r]
        by_frame = defaultdict(list)
        for r in rows:
            by_frame[int(r["frame"])].append(r)
        stack = {f: v for f, v in by_frame.items() if len(v) >= 2}
        per_clip[cid] = {"cands": len(cands), "frames": len(by_frame),
                         "stacked_frames": len(stack),
                         "max_per_frame": max((len(v) for v in by_frame.values()), default=0)}
        tally["frames_with_candidate"] += len(by_frame)
        tally["stacked_frames"] += len(stack)
        tally["rows_in_stacks"] += sum(len(v) for v in stack.values())
        for f, v in stack.items():
            pts = [(r["px"], r["py"]) for r in v]
            spreads.append(max(np.hypot(a[0] - b[0], a[1] - b[1])
                               for i, a in enumerate(pts) for b in pts[i + 1:]))
            # B5 (the control's collapse) requires radius 12 px, >=3 members, >=4 frame span;
            # a per-frame stack cannot satisfy min_frame_span 4, so B5 cannot see it.
            dts = [r.get("d_time_px") for r in v]
            if all(d is not None for d in dts):
                model_gap.append(max(dts) - min(dts))
    out = {"tally": dict(tally),
           "stack_spread_px": {"n": len(spreads),
                               "p50": round(float(np.median(spreads)), 2) if spreads else None,
                               "max": round(max(spreads), 2) if spreads else None},
           "stack_model_gap_px": {"n": len(model_gap),
                                  "p50": round(float(np.median(model_gap)), 2) if model_gap else None,
                                  "max": round(max(model_gap), 2) if model_gap else None},
           "per_clip": per_clip}
    (PRE / "E4_candidates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["tally"]))
    print(json.dumps(out["stack_spread_px"]), json.dumps(out["stack_model_gap_px"]))
    for cid, v in sorted(per_clip.items(), key=lambda kv: -kv[1]["stacked_frames"])[:12]:
        print(cid, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
