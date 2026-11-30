"""E5 study — R5's window edge measured on the 83-clip table, before any arm is baked.

``PLAN-physics-v2.md`` §5 E5 (R5: *the fit window ends at the frame where descent ends*).  This
script produces the numbers the arm's gate reads, on the read-only D0 copies:

1. **falsification first** (skill §4): the class R5 must not remove — the run-up the operator says
   is always valid (accepted rows before the launch) — is counted before the target class.
2. **sensitivity**: the edge is recomputed at 1 / 2 / 3 px per frame so the default 2 px is a
   measured choice, not a guess.
3. **per-clip geometry**: where each clip's window closes, how many accepted rows sit after it,
   and whether the clip carries raw re-detect evidence (§4.5's 17 no-raw clips).
4. **envelope** (skill §3): the accepted image-y step distribution the 2 px bar is compared against.

Writes ``out/prebake/E5_metrics.json`` and prints the tables.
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

from test_bench import manifest as M                       # noqa: E402
from test_bench.deselection import apply as A             # noqa: E402
from test_bench.deselection import features as F          # noqa: E402
from test_bench.deselection import rules as R             # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
AUDIT = ROOT / "out" / "deselected_audit.csv"
TS = (1.0, 2.0, 3.0)


def audit_causes() -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["clip"], str(int(r["frame"])))] = r["cause"]
    return out


def classify(rec: dict, cause: str | None) -> str:
    if rec.get("accepted"):
        return "accepted"
    if rec.get("deselected"):
        return f"des::{cause or 'unlabelled'}"
    return "rejected_other"


def main() -> int:
    causes = audit_causes()
    clip_ids = sorted(p.name for p in BASE.iterdir()
                      if p.is_dir() and (p / "detections.json").is_file())
    knobs = {t: {"R5": {"t_descent_px": t}} for t in TS}

    per_t: dict[str, dict] = {}
    per_clip: dict[str, dict] = {}
    v_y_accepted: list[float] = []
    v_y_into_des: list[float] = []
    for t in TS:
        per_t[str(t)] = {"fires": Counter(), "n": Counter()}
    no_raw = [c for c in clip_ids if not A.load_raw(c, "raw")]

    for cid in clip_ids:
        cdir = BASE / cid
        man = M.read_manifest(cdir)
        records = M.read_json(cdir / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        plane = M.clip_plane(man)
        camera = A.camera_of(cid)
        acc = sorted((r for r in records if r.get("accepted") and F.keypoint(r) is not None),
                     key=lambda r: int(r["frame"]))
        # run-up without a reference (E3's method): the dock is a plateau in image y, so the launch
        # is the first accepted row more than 8 px above the median of the first five accepted rows.
        launch = None
        if len(acc) >= 5:
            plateau = float(np.median([float(F.keypoint(r)[1]) for r in acc[:5]]))
            for r in acc:
                if float(F.keypoint(r)[1]) < plateau - 8.0:
                    launch = int(r["frame"])
                    break

        for t in TS:
            ctx = F.build_context(cid, camera, records, plane, size, descent_t_px=t)
            buckets = per_t[str(t)]
            for rec in records:
                row = F.features_for(rec, ctx, "old")
                if row is None:
                    continue
                cls = classify(rec, causes.get((cid, str(int(rec["frame"])))))
                fired = R.r5(row, **knobs[t]["R5"]) is not None
                keys = [cls]
                if rec.get("accepted"):
                    keys.append("accepted::ALL")
                    if launch is not None and int(rec["frame"]) < launch:
                        keys.append("MUST-NOT-REMOVE::runup")
                    if row.get("phase") == "pre":
                        keys.append("MUST-NOT-REMOVE::runup_phasepre")
                for k in keys:
                    buckets["n"][k] += 1
                    buckets["fires"][k] += int(fired)

        # per-clip geometry at the default 2 px (the arm's setting)
        ctx = F.build_context(cid, camera, records, plane, size)
        de = ctx.descent_end_frame
        acc_frames = [int(r["frame"]) for r in acc]
        after = [f for f in acc_frames if de is not None and f > de]
        per_clip[cid] = {
            "n_accepted": len(acc_frames), "apex_frame": (None if ctx.apex_frame is None
                                                          else round(ctx.apex_frame, 2)),
            "descent_end_frame": None if de is None else int(de),
            "n_accepted_after_end": len(after), "has_raw": cid not in no_raw,
            "launch_frame": launch,
            "first_accepted": acc_frames[0] if acc_frames else None,
            "last_accepted": acc_frames[-1] if acc_frames else None,
        }
        for rec in records:
            k = F.keypoint(rec)
            if k is None:
                continue
            st = ctx.steps.get(int(rec["frame"]))
            if st is None or st.get("v_y_px") is None:
                continue
            if rec.get("accepted"):
                v_y_accepted.append(abs(float(st["v_y_px"])))
            elif rec.get("deselected"):
                v_y_into_des.append(abs(float(st["v_y_px"])))

    def env(v: list[float]) -> dict:
        a = np.asarray(v, float)
        if not len(a):
            return {"n": 0}
        p95 = float(np.percentile(a, 95))
        return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 2),
                "p95": round(p95, 2), "p99": round(np.percentile(a, 99), 2),
                "max": round(float(a.max()), 1),
                "beyond_3x_p95": int((a > 3 * p95).sum())}

    table = {}
    for t in TS:
        b = per_t[str(t)]
        table[str(t)] = {k: {"fires": b["fires"][k], "n": b["n"][k],
                             "rate": round(b["fires"][k] / b["n"][k], 4) if b["n"][k] else None}
                         for k in sorted(b["n"])}
    fired_clips = {t: sum(1 for c, v in per_clip.items() if v["n_accepted_after_end"] > 0)
                   for t in (2.0,)}
    no_raw_changed = [c for c in no_raw if per_clip[c]["n_accepted_after_end"] > 0]
    unloseable = [c for c, v in per_clip.items() if v["descent_end_frame"] is None]

    doc = {
        "scope": {"clips": len(clip_ids), "clips_with_raw": len(clip_ids) - len(no_raw),
                  "clips_no_raw": len(no_raw),
                  "accepted_total": sum(v["n_accepted"] for v in per_clip.values()),
                  "accepted_after_end_at_2px": sum(v["n_accepted_after_end"]
                                                   for v in per_clip.values())},
        "knobs": {"R5": R.DEFAULT_R["R5"], "sensitivity_t_px": list(TS),
                  "window": F.DESCENT_WINDOW},
        "table_by_t": table,
        "clips_with_a_fire_at_2px": fired_clips[2.0],
        "clips_no_edge_at_2px": len(unloseable),
        "no_raw_clips": no_raw,
        "no_raw_clips_that_would_change_at_2px": no_raw_changed,
        "envelope_abs_v_y_px": {"accepted": env(v_y_accepted),
                                "into_deselected": env(v_y_into_des),
                                "note": "|v_y| px/frame of the step into a row; R5's 2 px bar "
                                        "is read against the accepted p50"},
        "per_clip": per_clip,
    }
    (PRE / "E5_metrics.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")

    print(f"clips {len(clip_ids)} (raw {len(clip_ids) - len(no_raw)}, no-raw {len(no_raw)}) "
          f"accepted {doc['scope']['accepted_total']} "
          f"after-end@2px {doc['scope']['accepted_after_end_at_2px']}")
    for t in TS:
        print(f"\n-- t_descent_px = {t}")
        for k, v in table[str(t)].items():
            print(f"  {k:34s} {v['fires']:4d}/{v['n']:4d} = {v['rate']}")
    print(f"\nclips with a fire @2px: {fired_clips[2.0]}  no-edge clips: {len(unloseable)}")
    print(f"no-raw clips that would change @2px: {len(no_raw_changed)}/{len(no_raw)} "
          f"{no_raw_changed}")
    print("envelope:", json.dumps(doc["envelope_abs_v_y_px"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
