"""E4 chain probe — the stationary chains, and which of R3's three conjuncts each fails.

Read-only over ``out/prebake/copies``; writes ``out/prebake/E4_stationary_chains.json``.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
sys.path.insert(0, str(ROOT / "src"))

from test_bench import manifest as M                        # noqa: E402
from test_bench.deselection import apply as A              # noqa: E402
from test_bench.deselection import features as F           # noqa: E402
from test_bench.deselection import geometry as G           # noqa: E402
from test_bench.deselection import runs as RN              # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
AUDIT = ROOT / "out" / "deselected_audit.csv"


def main() -> int:
    cs = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cs[(r["clip"], str(int(r["frame"])))] = r["cause"]
    clip_ids = sorted(p.name for p in BASE.iterdir()
                      if p.is_dir() and (p / "detections.json").is_file())
    chains = []
    for cid in clip_ids:
        cdir = BASE / cid
        man = M.read_manifest(cdir)
        recs = M.read_json(cdir / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        ctx = F.build_context(cid, A.camera_of(cid), recs, M.clip_plane(man), size)
        pts = []
        for r in recs:
            k = F.keypoint(r)
            if k is not None:
                pts.append((int(r["frame"]), float(k[0]), float(k[1])))
        pts.sort(key=lambda p: p[0])
        by_frame = {int(r["frame"]): r for r in recs if F.keypoint(r) is not None}
        for blk in RN.run_stats([(p[0], p[1], p[2], None) for p in pts], float(size[1])):
            chains.append({"clip": cid, "blk": blk,
                           "members": [by_frame[int(p[0])] for p in blk["run"]],
                           "ctx": ctx, "size": size})
    stat = [c for c in chains if c["blk"]["stats"]["x_span"] < 20
            and c["blk"]["stats"]["y_span"] < 20]
    out = []
    for c in stat:
        recs, ctx = c["members"], c["ctx"]
        pf = ctx.plane
        f0, f1 = recs[0]["frame"], recs[-1]["frame"]
        ws, behind, inpool, acc, des, causes = [], 0, 0, 0, 0, Counter()
        for r in recs:
            k = F.keypoint(r)
            w = G.px_to_world(pf, k[0], k[1]) if pf is not None else None
            if w is not None:
                ws.append(w)
                if w[0] < 0:
                    behind += 1
                if G.in_pool(pf, w[0], w[1]):
                    inpool += 1
            if r.get("accepted"):
                acc += 1
            elif r.get("deselected"):
                des += 1
                causes[cs.get((c["clip"], str(int(r["frame"]))), "none")] += 1
        span_ft = None
        if len(ws) >= 2:
            X = np.array([w[0] for w in ws])
            Y = np.array([w[1] for w in ws])
            span_ft = float(max(X.max() - X.min(), Y.max() - Y.min()))
        out.append({"clip": c["clip"], "f0": int(f0), "f1": int(f1),
                    "dur": round((f1 - f0 + 1) / 30.0, 2), "n": len(recs),
                    "acc": acc, "des": des, "causes": dict(causes),
                    "span_ft": None if span_ft is None else round(span_ft, 3),
                    "span_px": c["blk"]["stats"]["x_span"],
                    "yspan_px": c["blk"]["stats"]["y_span"],
                    "behind": behind, "inpool": inpool,
                    "region": c["blk"]["region"], "motion": c["blk"]["motion"],
                    "tailset_frac": round(sum(1 for r in recs if F.tailset(r) is not None)
                                          / len(recs), 2)})
    out.sort(key=lambda d: -d["des"])
    (PRE / "E4_stationary_chains.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"chains {len(chains)} stationary {len(stat)}")
    print(f"{'clip':20s}{'f0':>7s}{'f1':>7s}{'dur':>6s}{'n':>4s}{'acc':>4s}{'des':>4s}"
          f"{'spanft':>9s}{'spx':>6s}{'yspx':>6s}{'beh':>5s}{'pool':>5s}{'ts':>5s} causes")
    for d in out[:50]:
        print(f"{d['clip']:20s}{d['f0']:7d}{d['f1']:7d}{d['dur']:6.2f}{d['n']:4d}{d['acc']:4d}"
              f"{d['des']:4d}{str(d['span_ft']):>9s}{d['span_px']:6.1f}{d['yspan_px']:6.1f}"
              f"{d['behind']:5d}{d['inpool']:5d}{d['tailset_frac']:5.2f} {d['causes']}")
    # conjunct tally over chains, weighted by deselected rows
    strict = [d for d in out if d["des"] > 0]
    for name, f in (("long>=1s", lambda d: d["dur"] >= 1.0),
                    ("static world<0.5ft", lambda d: d["span_ft"] is not None and d["span_ft"] < 0.5),
                    ("behind (all)", lambda d: d["behind"] == d["n"]),
                    ("no member in pool", lambda d: d["inpool"] == 0)):
        print(f"{name:20s} chains {sum(1 for d in out if f(d)):3d}/{len(out)}  "
              f"des rows {sum(d['des'] for d in out if f(d)):3d}/{sum(d['des'] for d in out)}")
    allthree = [d for d in out if d["dur"] >= 1.0 and d["span_ft"] is not None
                and d["span_ft"] < 0.5 and d["inpool"] == 0]
    print("long&static&no-pool chains:", len(allthree),
          "des rows", sum(d["des"] for d in allthree),
          "acc rows", sum(d["acc"] for d in allthree))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
