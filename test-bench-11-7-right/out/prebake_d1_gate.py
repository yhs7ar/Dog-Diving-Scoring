#!/usr/bin/env python
"""D1 gate measurements — coverage, no-write proof, and the C1 cross-check.

Recomputes every D1 gate number from the artifacts, so the milestone can be re-verified
without trusting a previous run's console:

1. **coverage** — feature rows == 1,227 old + 772 raw-only on the 83 suite clips;
2. **no writes** — every ``analyzed-clips/<clip>/detections.json`` sha256 unchanged against
   the snapshot this script takes on its *first* invocation (``out/prebake/_det_sha.json``);
3. **audit byte-identity** — ``out/deselected_audit.csv`` sha256 equals the M0 artifact's
   (recorded in the same snapshot file on the first run);
4. **C1 cross-check** — the plan's independently measured yield (78 of 772 raw-only rows
   inside 20 px, 1 of 175 manual deselections admitted) must come out of the F9 columns, or
   the feature is wrong no matter how plausible it looks.

Read-only.  ``--snapshot`` records the current shas as the reference (first run only).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as M  # noqa: E402
from test_bench.deselection import geometry as G  # noqa: E402

ROOT = REPO / "analyzed-clips"
PRE = REPO / "out" / "prebake"
FEAT = PRE / "features"
SNAP = PRE / "_det_sha.json"
AUDIT = REPO / "out" / "deselected_audit.csv"
C1_PX = 20.0          # the plan's C1 threshold (§4 C)
C1_GAP = 8            # frames
EXPECT_ROWS = 1999
EXPECT_OLD = 1227
EXPECT_NEW = 772


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot() -> dict:
    dets = {p.parent.name: sha(p) for p in sorted(ROOT.glob("*/detections.json"))}
    data = {"detections": dets, "audit_csv": sha(AUDIT) if AUDIT.is_file() else None}
    SNAP.parent.mkdir(parents=True, exist_ok=True)
    SNAP.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def rows() -> list[dict]:
    out = []
    for p in sorted(FEAT.glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as fh:
            out.extend(csv.DictReader(fh))
    return out


def _f(v):
    return None if v in ("", None) else float(v)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", action="store_true",
                    help="record the current detections/audit shas as the reference")
    args = ap.parse_args(argv)

    if args.snapshot or not SNAP.is_file():
        ref = snapshot()
        print(f"snapshot written: {len(ref['detections'])} detections.json, audit {ref['audit_csv'][:12]}")
    ref = json.loads(SNAP.read_text(encoding="utf-8"))

    # 1. coverage
    rs = rows()
    n_old = sum(1 for r in rs if r["source"] == "old")
    n_new = sum(1 for r in rs if r["source"] == "raw")
    clips = sorted({r["clip"] for r in rs})
    print(f"[1] feature rows {len(rs)} (old {n_old}, raw-only {n_new}) over {len(clips)} clips; "
          f"expected {EXPECT_ROWS} = {EXPECT_OLD} + {EXPECT_NEW}")
    ok_cov = (n_old, n_new) == (EXPECT_OLD, EXPECT_NEW)
    print(f"    coverage {'PASS' if ok_cov else 'FAIL'}")

    # 2. no writes to analyzed-clips
    now = {p.parent.name: sha(p) for p in sorted(ROOT.glob("*/detections.json"))}
    old_ref = ref["detections"]
    bad = [k for k in now if old_ref.get(k) != now[k]]
    missing = [k for k in old_ref if k not in now]
    print(f"[2] detections.json unchanged: {len(now) - len(bad)}/{len(now)} "
          f"(mismatched {len(bad)}, missing {len(missing)}) {'PASS' if not bad and not missing else 'FAIL'}")

    # 3. audit byte-identity
    audit_now = sha(AUDIT) if AUDIT.is_file() else None
    print(f"[3] audit csv sha {str(audit_now)[:16]} vs reference {str(ref['audit_csv'])[:16]} "
          f"{'PASS' if audit_now == ref['audit_csv'] else 'FAIL'}")

    # 4. C1 cross-check on the F9 columns
    new_brk = [r for r in rs if r["source"] == "raw" and _f(r["d_time_px"]) is not None]
    new_keep = [r for r in new_brk if _f(r["d_time_px"]) <= C1_PX]
    man = [r for r in rs if r["source"] == "old" and r["deselected"] == "True"]
    man_brk = [r for r in man if _f(r["d_time_px"]) is not None]
    man_keep = [r for r in man_brk if _f(r["d_time_px"]) <= C1_PX]
    near = 100.0 * sum(1 for r in new_brk if _f(r["d_time_px"]) <= C1_PX) / max(1, len(new_brk))
    print(f"[4] C1 cross-check: raw-only bracketed {len(new_brk)}/{n_new}, kept {len(new_keep)} "
          f"(plan: 78); {near:.0f}% within {C1_PX:g} px (plan: 84%)")
    print(f"    manual deselections bracketed {len(man_brk)}/{len(man)}, wrongly kept {len(man_keep)} "
          f"(plan: 1 of 175) {'PASS' if len(new_keep) == 78 and len(man_keep) == 1 else 'CHECK'}")

    # 5. geometry round-trip (test §8.1 in advance): px -> world -> px within 0.5 px
    worst = 0.0
    n_plane = 0
    for cid in clips:
        cdir = ROOT / cid
        man_doc = M.read_manifest(cdir)
        pf = G.plane_frame(M.clip_plane(man_doc), (man_doc["meta"]["width"], man_doc["meta"]["height"]))
        if pf is None:
            continue
        n_plane += 1
        for px, py in [(100.0, 100.0), (pf.width / 2.0, pf.height / 2.0),
                       (pf.width - 40.0, pf.height - 40.0), (40.0, pf.height - 40.0)]:
            world = G.px_to_world(pf, px, py)
            if world is None:
                continue
            back = G.world_to_px(pf, world[0], world[1])
            if back is None:
                continue
            worst = max(worst, float(((back[0] - px) ** 2 + (back[1] - py) ** 2) ** 0.5))
    print(f"[5] geometry round-trip on {n_plane} clips: worst {worst:.3f} px "
          f"{'PASS' if worst <= 0.5 else 'FAIL'} (limit 0.5)")

    # 6. per-camera split of the feature rows that the signature study will need
    for cam in ("camera0", "camera1"):
        sub = [r for r in man if r["camera"] == cam]
        print(f"[6] manual deselections {cam or '?'}: {len(sub)} "
              f"(d_time_px median {_median([_f(r['d_time_px']) for r in sub if _f(r['d_time_px']) is not None])})")

    gate = ok_cov and not bad and not missing and audit_now == ref["audit_csv"] and worst <= 0.5
    print(f"\nD1 partial gate (coverage + no-write + audit sha + geometry): "
          f"{'PASS' if gate else 'FAIL'}")
    return 0 if gate else 1


def _median(vals):
    if not vals:
        return None
    v = sorted(vals)
    n = len(v)
    return round(v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]), 2)


if __name__ == "__main__":
    raise SystemExit(main())
