#!/usr/bin/env python
"""A/B harness over the D0 copies — bake one config, score it, compare to baseline.

``PLAN-autodeselection.md`` §7.1/§7.2.  One config diff per run, against the current best
**and** against the baseline, on a fixed cell set (clips × 6 ``n_points``) with
**carry-forward**: an unscored cell takes its baseline value, so refusing a score can never
improve the mean.  Three aggregates are always printed together, never a bare mean:

* ``mean_cf`` — carry-forward over the fixed cells (**the gate number**);
* ``mean_scored`` + ``n_scored`` — the scored cells only;
* the unscored cells with the rule that emptied them.

The base copies under ``out/prebake/copies/<run_id>/`` are read-only.  Every run bakes into
its own scratch tree ``out/prebake/ab/<config_id>/work/`` and writes
``out/prebake/ab/<config_id>.json`` + ``<config_id>.csv``.

Usage::

    python out/prebake_ab.py --config-id off --rules "" --split all --expect-baseline
    python out/prebake_ab.py --config-id a3_only --rules A3 --split train
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parent
sys.path.insert(0, str(REPO / "src"))

from test_bench import suite as S  # noqa: E402
from test_bench.deselection import apply as A  # noqa: E402
from test_bench.deselection import features as F  # noqa: E402

PRE = OUT / "prebake"
DEFAULT_BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
SPLIT = OUT / "holdout_split.json"
CONFIGS = PRE / "configs"
AB = PRE / "ab"
C1_PX = 20.0                        # §4 C1 default; D3 tunes nothing here
D0 = {"mean": 15.420568, "median": 9.8795, "max": 97.5231, "acc": 90.827, "px": 18.949,
      "n_cells": 498, "n_scored": 378}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _f(v):
    return None if v is None else float(v)


def load_baseline(path: Path) -> dict[tuple[str, str], dict]:
    """``{(clip, n_points): run}`` from the D0 re-score of the copies (498 cells)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict] = {}
    for row in doc["rows"]:
        for run in row["runs"]:
            out[(row["clip_id"], str(run["n_points"]))] = run
    return out


def mean_cf(baked: list, base: list) -> tuple[float | None, int]:
    """Mean over the fixed cell set with carry-forward; returns (mean, n_carried)."""
    vals, carried = [], 0
    for b, v in zip(baked, base):
        if v is not None:
            vals.append(v)
        elif b is not None:
            vals.append(b)
            carried += 1
    return (float(sum(vals) / len(vals)) if vals else None), carried


def summarize(baked: list, base: list) -> dict:
    # NOTE: mean_cf()'s body prefers its SECOND positional (carry-forward as originally written),
    # so the treatment vector must be passed second: control first, baked second. Passing
    # (baked, base) here inverted the gate (see out/prebake/E0_arithmetic.md).
    m, carried = mean_cf(base, baked)
    scored = [v for v in baked if v is not None]
    vec = [v if v is not None else b for b, v in zip(base, baked)]
    vec = [v for v in vec if v is not None]
    return {"mean_cf": m, "n_carried": carried,
            "mean_scored": float(sum(scored) / len(scored)) if scored else None,
            "n_scored": len(scored), "n_cells": len(baked),
            "median_cf": statistics.median(vec) if vec else None,
            "max_cf": max(vec) if vec else None,
            "min_cf": min(vec) if vec else None}


def rounded(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        out[k] = round(float(v), 6) if isinstance(v, float) else v
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="path to a config JSON")
    ap.add_argument("--config-id", default=None)
    ap.add_argument("--rules", default=None, help="comma list, e.g. 'A3' or '' for off")
    ap.add_argument("--knobs", default=None, help="JSON: {\"A3\": {\"x_span_ft\": 1.0}}")
    ap.add_argument("--split", default="train", choices=("train", "holdout", "all"))
    ap.add_argument("--new-evidence", default=None,
                    help="attach candidate rows from this raw dir (or the name 'raw')")
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--baseline-results", default=None)
    ap.add_argument("--expect-baseline", action="store_true",
                    help="assert this config reproduces the baseline exactly (no-op lock)")
    args = ap.parse_args(argv)

    base_root = Path(args.base)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    clip_ids = sorted(p.name for p in base_root.iterdir() if p.is_dir() and
                      (p / "detections.json").is_file())
    if args.split == "train":
        ids = [c for c in clip_ids if c in set(split["train"])]
    elif args.split == "holdout":
        ids = [c for c in clip_ids if c in set(split["holdout"])]
    else:
        ids = clip_ids

    if args.config:
        config = A.PrebakeConfig.from_json(args.config)
    else:
        if not args.config_id:
            ap.error("--config-id (or --config) is required")
        rules = [r.strip() for r in (args.rules or "").split(",") if r.strip()]
        knobs = json.loads(args.knobs) if args.knobs else {}
        config = A.PrebakeConfig.from_dict({"config_id": args.config_id,
                                            "rules": {r: knobs.get(r, {}) for r in rules},
                                            "new_evidence": args.new_evidence})
    CONFIGS.mkdir(parents=True, exist_ok=True)
    (CONFIGS / f"{config.config_id}.json").write_text(json.dumps(config.as_dict(), indent=1),
                                                      encoding="utf-8")

    res_file = (Path(args.baseline_results) if args.baseline_results
                else next(iter(sorted((base_root / "results").glob("*.json")))))
    baseline = load_baseline(res_file)
    methods = json.loads((OUT / "suite_traj_1_2.json").read_text(encoding="utf-8"))["methods"]

    # --- bake + score -------------------------------------------------------------
    work = AB / config.config_id / "work"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    run_id = f"ab_{config.config_id}"
    stats: list[dict] = []
    clips = A.bake_suite(base_root, work, ids, config, run_id=run_id, stats=stats)
    broken = 0
    for cid in ids:
        if sha(work / cid / "detections.json") != sha(base_root / cid / "detections.json"):
            broken += 1
    res = S.run_suite(clips, methods)

    # --- (C) keep-gate accounting (D3's measured side) -----------------------------
    kept_new = sum(s["n_added"] for s in stats)
    kept_clips = sum(1 for s in stats if s["n_added"])
    cands = sum(s["n_candidates"] for s in stats)
    anomalies = [s["clip_id"] for s in stats if s["anomaly"]]
    rej_rules: dict[str, int] = {}
    for s in stats:
        for rid, n in s["rejected_rules"].items():
            rej_rules[rid] = rej_rules.get(rid, 0) + n
    clipped = [s for s in stats if s["n_added"]]

    # --- per-cell comparison ------------------------------------------------------
    cells, unscored, bad_lost = [], [], []
    per_clip = {}
    for row in res["rows"]:
        cid = row["clip_id"]
        base_cells = [baseline[(cid, str(m["n_points"]))] for m in methods]
        base_best = min([b["score_error_in"] for b in base_cells if b["score_error_in"] is not None],
                        default=None)
        baked_vals, base_vals, stat = [], [], []
        for run in row["runs"]:
            n = str(run["n_points"])
            b = baseline[(cid, n)]
            baked_vals.append(_f(run["score_error_in"]))
            base_vals.append(_f(b["score_error_in"]))
            stat.append(run["score"].get("status"))
            cells.append({"clip": cid, "n_points": n,
                          "base_in": _f(b["score_error_in"]), "baked_in": _f(run["score_error_in"]),
                          "base_px": _f(b["pixel_error_px"]), "baked_px": _f(run["pixel_error_px"]),
                          "base_acc": _f(b["accuracy_pct"]), "baked_acc": _f(run["accuracy_pct"]),
                          "status": run["score"].get("status")})
            if _f(run["score_error_in"]) is None:
                rule = "none (baseline also unscored)"
                unscored.append({"clip": cid, "n_points": n, "cause": run["score"].get("status"),
                                 "rule": rule})
        baked_scored = sum(1 for v in baked_vals if v is not None)
        if base_best is not None and base_best <= 5.0 and baked_scored == 0:
            bad_lost.append({"clip": cid, "base_best_in": base_best})
        per_clip[cid] = {"base_best_in": base_best,
                         "baked_best_in": min([v for v in baked_vals if v is not None],
                                              default=None),
                         "n_scored": baked_scored, "n_scored_base": sum(
                             1 for v in base_vals if v is not None),
                         "statuses": sorted(set(s for s in stat if s))}

    if len(cells) != 6 * len(ids):
        raise SystemExit(f"cell count {len(cells)} != 6 x {len(ids)} clips — harness bug, stop")

    agg_in = summarize([c["baked_in"] for c in cells], [c["base_in"] for c in cells])
    agg_px = summarize([c["baked_px"] for c in cells], [c["base_px"] for c in cells])
    agg_acc = summarize([c["baked_acc"] for c in cells], [c["base_acc"] for c in cells])

    n_changed = broken
    verdict = "MEASURED"
    if args.expect_baseline:
        ok = (n_changed == 0 and agg_in["mean_cf"] is not None
              and abs(agg_in["mean_cf"] - D0["mean"]) < 5e-6
              and agg_in["n_scored"] == D0["n_scored"] and agg_in["n_cells"] == D0["n_cells"])
        verdict = "BASELINE-REPRODUCED" if ok else "BASELINE-MISMATCH"
        if not ok:
            verdict += f" (changed {n_changed}, mean {agg_in['mean_cf']}, scored {agg_in['n_scored']})"

    doc = {"config": config.as_dict(), "config_id": config.config_id, "split": args.split,
           "n_clips": len(ids), "n_cells": len(cells), "base_root": str(base_root),
           "baseline_results": str(res_file), "verdict": verdict,
           "n_clips_detections_changed": n_changed, "aggregates": {
               "score_in": rounded(agg_in), "pixel_px": rounded(agg_px),
               "accuracy_pct": rounded(agg_acc)},
           "new_evidence": {"n_candidates": cands, "kept_new": kept_new,
                            "clips_with_keeps": kept_clips, "anomalies": anomalies,
                            "rejected_rules": rej_rules, "per_clip": clipped},
           "unscored": unscored, "lost_score_with_base_best_le_5": bad_lost,
           "per_clip": per_clip, "cells": cells}
    AB.mkdir(parents=True, exist_ok=True)
    (AB / f"{config.config_id}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    with open(AB / f"{config.config_id}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "n_points", "base_in", "baked_in", "delta_in", "base_px", "baked_px",
                    "status"])
        for c in sorted(cells, key=lambda c: (-abs((c["baked_in"] or 0) - (c["base_in"] or 0)),
                                              c["clip"], c["n_points"])):
            d = (None if (c["baked_in"] is None or c["base_in"] is None)
                 else round(c["baked_in"] - c["base_in"], 6))
            w.writerow([c["clip"], c["n_points"], c["base_in"], c["baked_in"], d, c["base_px"],
                        c["baked_px"], c["status"]])

    print(json.dumps({"config_id": config.config_id, "split": args.split, "clips": len(ids),
                      "cells": len(cells), "verdict": verdict,
                      "changed_files": n_changed,
                      "score_in": rounded(agg_in), "pixel_px": rounded(agg_px),
                      "kept_new": kept_new, "kept_clips": kept_clips, "candidates": cands,
                      "rejected_new_rules": rej_rules, "anomalies": anomalies,
                      "unscored": len(unscored), "lost_score": bad_lost}))
    if args.expect_baseline and verdict != "BASELINE-REPRODUCED":
        return 1
    if bad_lost:
        raise SystemExit(f"automatic gate failure: {bad_lost}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
