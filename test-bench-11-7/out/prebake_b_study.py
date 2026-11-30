#!/usr/bin/env python
"""D2 — (B) rule study on the feature CSVs (``PLAN-autodeselection.md`` §6 D2, §4).

Read-only: it consumes ``out/prebake/features/<clip>.csv`` (D1's dump) and
``out/deselected_audit.csv`` (M0's causes) and writes only ``out/prebake/b_study.json``.

It answers the two halves of D2's gate that need no re-scoring:

* how much of the **accepted** class (B) removes — the gate allows ≤ 2%;
* how many **manual phase-error** deselections (``legit_stationary`` | ``legit_motion``) (B)
  reproduces — the gate wants ≥ 60% on train.

Shadow evaluation: a manual deselection is not an accepted row, so the rule is evaluated on its
features as if it were one.  That is the honest direction — a rule that fires on the technician's
own rejections is the rule the technician would have applied.

Bounds are ``ref0`` (the fit on the accepted set before any rejection), which is exactly the
reference D1's feature dump used, so ``d_arc_px``/``in_span``/``phase`` are (B)'s inputs already.

Usage::

    python out/prebake_b_study.py                # the 58 train clips
    python out/prebake_b_study.py --scope all    # all 83 suite clips (reported, never tuned on)
    python out/prebake_b_study.py --clips <clip_id> [...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from test_bench.deselection import rules as R  # noqa: E402

FEATURES = REPO / "out" / "prebake" / "features"
AUDIT = REPO / "out" / "deselected_audit.csv"
SPLIT = REPO / "out" / "holdout_split.json"
OUT = REPO / "out" / "prebake" / "b_study.json"

#: The classes the plan calls "phase error" — a real dog seen when it is not flying (§1.1).
PHASE_CLASSES = ("legit_stationary", "legit_motion")


def _truth(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes")


def load_clips(scope: str, only: list[str] | None) -> list[str]:
    if only:
        return sorted(only)
    if scope == "train":
        return sorted(json.loads(SPLIT.read_text(encoding="utf-8"))["train"])
    return sorted(p.stem for p in FEATURES.glob("*.csv") if not p.name.startswith("_"))


def load_causes() -> dict[tuple[str, int], str]:
    if not AUDIT.is_file():
        return {}
    out: dict[tuple[str, int], str] = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[(row["clip"], int(row["frame"]))] = row.get("cause") or ""
    return out


def read_rows(cid: str) -> list[dict]:
    p = FEATURES / f"{cid}.csv"
    if not p.is_file():
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def study(clips: list[str], knobs: dict | None = None) -> dict:
    causes = load_causes()
    per_clip: list[dict] = []
    acc_total = acc_rej = 0
    man_phase = man_phase_rej = 0
    manual_all = manual_rej = 0
    rule_acc: Counter = Counter()
    rule_man: Counter = Counter()
    rule_man_phase: Counter = Counter()
    rule_cams: dict[str, Counter] = defaultdict(Counter)
    by_cause: dict[str, dict] = defaultdict(lambda: {"n": 0, "rejected": 0})
    b5 = {"clips_with_candidates": 0, "clusters": 0, "collapsed": 0, "rejected_rows": 0,
          "rows_considered": 0, "accepted_touched": 0}
    emptied: list[dict] = []

    for cid in clips:
        rows = read_rows(cid)
        if not rows:
            continue
        camera = rows[0].get("camera") or ""
        accepted = [r for r in rows if r.get("source") == "old" and _truth(r.get("accepted"))]
        manual = [r for r in rows if _truth(r.get("deselected"))]
        cand = [r for r in rows if r.get("source") == "raw"]

        acc_rej_here = 0
        per_rule_clip: Counter = Counter()
        for r in accepted:
            ds = [d for d in R.b_decisions(r, knobs) if d.verdict == "reject"]
            if ds:
                acc_rej_here += 1
                for d in ds:
                    rule_acc[d.rule] += 1
                    rule_cams[d.rule][camera] += 1
                    per_rule_clip[d.rule] += 1
        acc_total += len(accepted)
        acc_rej += acc_rej_here
        if accepted and acc_rej_here >= len(accepted):
            emptied.append({"clip": cid, "n_accepted": len(accepted),
                            "rules": sorted(per_rule_clip)})

        man_here = man_phase_here = 0
        for r in manual:
            cause = causes.get((cid, int(r["frame"])), "unknown")
            ds = [d for d in R.b_decisions(r, knobs) if d.verdict == "reject"]
            manual_all += 1
            by_cause[cause]["n"] += 1
            if ds:
                manual_rej += 1
                by_cause[cause]["rejected"] += 1
                for d in ds:
                    rule_man[d.rule] += 1
                    rule_cams[d.rule][camera] += 1
            if cause in PHASE_CLASSES:
                man_phase += 1
                if ds:
                    man_phase_rej += 1
                    man_here += 1
                    for d in ds:
                        rule_man_phase[d.rule] += 1
                man_phase_here += 1

        clusters = R.collapse_candidates(cand, **(knobs or {}).get("B5", {})) if cand else []
        coll = [c for c in clusters if c["collapsed"]]
        if cand:
            b5["clips_with_candidates"] += 1
        b5["rows_considered"] += len(cand)
        b5["clusters"] += len(clusters)
        b5["collapsed"] += len(coll)
        b5["rejected_rows"] += sum(len(c["rejected_frames"]) for c in coll)

        per_clip.append({
            "clip": cid, "camera": camera, "n_accepted": len(accepted),
            "n_accepted_rejected": acc_rej_here, "n_manual": len(manual),
            "n_manual_phase": man_phase_here, "n_manual_phase_rejected": man_here,
            "b5_candidates": len(cand), "b5_clusters": len(clusters),
            "b5_collapsed": len(coll),
            "b5_rejected_rows": sum(len(c["rejected_frames"]) for c in coll),
        })

    def _rate(n: int, d: int) -> float | None:
        return round(n / d, 4) if d else None

    rules_out = {}
    for rid in ("B1", "B2", "B3", "B4"):
        cams = dict(rule_cams[rid])
        rules_out[rid] = {
            "fires_accepted": rule_acc[rid], "fires_manual": rule_man[rid],
            "fires_manual_phase": rule_man_phase[rid],
            "fp_rate_on_accepted": _rate(rule_acc[rid], acc_total),
            "recall_on_manual_phase": _rate(rule_man_phase[rid], man_phase),
            "cameras_fired": cams,
            "camera_conditional": bool(cams) and 0 in cams.values(),
        }
    rules_out["B5"] = {**b5, "note": "candidate-side only; accepted_touched must be 0"}

    return {
        "scope": {"clips": len(per_clip), "accepted": acc_total, "manual": manual_all,
                  "manual_phase": man_phase},
        "gate": {"accepted_removal_max": 0.02, "manual_phase_recall_min": 0.60},
        "accepted_removal": {"rejected": acc_rej, "of": acc_total,
                             "rate": _rate(acc_rej, acc_total)},
        "manual_phase_recall": {"rejected": man_phase_rej, "of": man_phase,
                                "rate": _rate(man_phase_rej, man_phase)},
        "manual_all_recall": {"rejected": manual_rej, "of": manual_all,
                              "rate": _rate(manual_rej, manual_all)},
        "by_cause": {k: {**v, "rate": _rate(v["rejected"], v["n"])}
                     for k, v in sorted(by_cause.items())},
        "rules": rules_out,
        "clips_emptied": emptied,
        "per_clip": per_clip,
    }


def print_summary(res: dict) -> None:
    s = res["scope"]
    print(f"clips {s['clips']}  accepted {s['accepted']}  manual {s['manual']}  "
          f"manual-phase {s['manual_phase']}")
    a = res["accepted_removal"]
    m = res["manual_phase_recall"]
    print(f"accepted removed   {a['rejected']}/{a['of']} = {a['rate']}   (gate <= 0.02)")
    print(f"manual phase recall {m['rejected']}/{m['of']} = {m['rate']}   (gate >= 0.60)")
    print(f"all-manual recall   {res['manual_all_recall']['rejected']}/"
          f"{res['manual_all_recall']['of']}")
    print(f"{'rule':4} {'acc':>5} {'man':>5} {'man_ph':>6} {'fp%':>7} {'recall':>7}  cameras")
    for rid, t in res["rules"].items():
        if rid == "B5":
            continue
        print(f"{rid:4} {t['fires_accepted']:5d} {t['fires_manual']:5d} "
              f"{t['fires_manual_phase']:6d} {100 * (t['fp_rate_on_accepted'] or 0):6.2f}% "
              f"{100 * (t['recall_on_manual_phase'] or 0):6.2f}%  {t['cameras_fired']}")
    b = res["rules"]["B5"]
    print(f"B5  candidates {b['rows_considered']}  clusters {b['clusters']}  "
          f"collapsed {b['collapsed']}  rejected rows {b['rejected_rows']}  "
          f"accepted touched {b['accepted_touched']}")
    print("by cause:", {k: f"{v['rejected']}/{v['n']}" for k, v in res["by_cause"].items()})
    if res["clips_emptied"]:
        print(f"clips emptied by B ({len(res['clips_emptied'])}):",
              [c["clip"] for c in res["clips_emptied"]])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("train", "all"), default="train")
    ap.add_argument("--clips", nargs="*", default=None)
    args = ap.parse_args(argv)
    clips = load_clips(args.scope, args.clips)
    res = study(clips)
    res["scope"]["name"] = "custom" if args.clips else args.scope
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print_summary(res)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
