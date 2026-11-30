"""E3 study — R1/R2 firing rate per class, measured through the **production** rule path.

``PLAN-physics-v2.md`` §5 E3.  Reads the D0 copies (read-only) and writes only
``out/prebake/E3_metrics.json`` / ``E3_study.md``.

Why a second study when E2 already counted: E2 counted off its own CSV pass; this one calls
``features.features_for`` + ``rules.r_decisions`` — the functions ``apply.decide_row`` actually
uses — so the numbers are the ones the bake will produce.  A 3-clip consistency check against
``apply.prebake_clip`` is included and its result is stored.

Order follows the skill's §4 (falsification first): the class the rule **must not remove**
(accepted run-up, ``phase=pre``) is measured before the target class is looked at.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

np_median = np.median

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
sys.path.insert(0, str(ROOT / "src"))

from test_bench import manifest as M                       # noqa: E402
from test_bench.deselection import apply as A             # noqa: E402
from test_bench.deselection import features as F          # noqa: E402
from test_bench.deselection import rules as R             # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
AUDIT = ROOT / "out" / "deselected_audit.csv"
CONSISTENCY_CLIPS = 3


def audit_causes() -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["clip"], str(int(r["frame"])))] = r["cause"]
    return out


def main() -> int:
    causes = audit_causes()
    clip_ids = sorted(p.name for p in BASE.iterdir()
                      if p.is_dir() and (p / "detections.json").is_file())
    knobs_w = {"R1": {"form": "window"}}
    knobs_s = {"R1": {"form": "step"}}
    buckets: dict[str, Counter] = defaultdict(Counter)
    rows_total = accepted_total = des_total = 0
    per_clip: dict[str, dict] = {}
    consistency: list[dict] = []
    fires: list[dict] = []            # every firing row, for the contact-sheet sample
    speeds: dict[str, list[float]] = {"accepted": [], "into_deselected": []}

    for cid in clip_ids:
        cdir = BASE / cid
        man = M.read_manifest(cdir)
        records = M.read_json(cdir / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        ctx = F.build_context(cid, A.camera_of(cid), records, M.clip_plane(man), size)
        n_f = {"r1w": 0, "r1": 0, "r2": 0, "either": 0}
        # Run-up without a reference: the dock is a plateau in image y, so the launch is the
        # first accepted row more than 8 px above the median of the clip's first five accepted
        # rows, and everything accepted before it is the run-up the operator says is always valid.
        acc_rows = sorted((r for r in records
                           if r.get("accepted") and F.keypoint(r) is not None),
                          key=lambda r: int(r["frame"]))
        launch: int | None = None
        if len(acc_rows) >= 5:
            plateau = float(np_median([float(F.keypoint(r)[1]) for r in acc_rows[:5]]))
            for r in acc_rows:
                if float(F.keypoint(r)[1]) < plateau - 8.0:
                    launch = int(r["frame"])
                    break
        for rec in records:
            row = F.features_for(rec, ctx, "old")
            if row is None:
                continue
            rows_total += 1
            acc = bool(rec.get("accepted"))
            des = bool(rec.get("deselected"))
            accepted_total += acc
            des_total += des
            ph = row.get("phase")
            if row.get("v_x_px") is not None:
                if acc:
                    speeds["accepted"].append(abs(float(row["v_x_px"])))
                elif des:
                    speeds["into_deselected"].append(abs(float(row["v_x_px"])))
            dw = R.r_decisions(row, knobs_w)
            ds = R.r_decisions(row, knobs_s)
            cause = causes.get((cid, str(int(rec["frame"]))))
            keys = [f"accepted::{ph}" if acc else (f"des::phase={ph}" if des else "other")]
            if acc:
                keys.append("accepted::ALL")
            if des:
                keys.append("des::ALL")
                if cause:
                    keys.append(f"des::cause={cause}")
            if acc and ph == "pre":
                keys.append("MUST-NOT-REMOVE::runup")
            if acc and launch is not None and int(rec["frame"]) < launch:
                keys.append("MUST-NOT-REMOVE::runup_plateau")
            if acc and ph == "post":
                keys.append("accepted::post_swim_window")
            for k in keys:
                c = buckets[k]
                c["n"] += 1
                c["r1w"] += any(d.rule == "R1" for d in dw)
                c["r1"] += any(d.rule == "R1" for d in ds)
                c["r2"] += any(d.rule == "R2" for d in dw)
                c["either"] += bool(dw)
            if dw and acc:
                n_f["r1w"] += any(d.rule == "R1" for d in dw)
                n_f["r2"] += any(d.rule == "R2" for d in dw)
                n_f["either"] += 1
                for d in dw:
                    fires.append({"clip": cid, "frame": int(rec["frame"]), "rule": d.rule,
                                  "phase": ph, "feature": d.feature})
        per_clip[cid] = n_f

    # --- consistency: the study's rule calls == the bake's decisions -------------------
    cfg = A.PrebakeConfig.from_dict({"config_id": "e3_study", "rules": {"R1": {}, "R2": {}}})
    for cid in clip_ids[:CONSISTENCY_CLIPS]:
        res = A.prebake_clip(BASE / cid, config=cfg)
        baked = {int(f): v["rule"] for f, v in res.decisions.items()}
        man = M.read_manifest(BASE / cid)
        records = M.read_json(BASE / cid / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        ctx = F.build_context(cid, A.camera_of(cid), records, M.clip_plane(man), size)
        study = {}
        for rec in records:
            row = F.features_for(rec, ctx, "old")
            if row is None or not rec.get("accepted"):
                continue
            d = R.r_decisions(row, knobs_w)
            if d:
                study[int(rec["frame"])] = d[0].rule
        consistency.append({"clip": cid, "bake_n": len(baked), "study_n": len(study),
                            "identical": baked == study})

    def frac(c: Counter, k: str) -> float | None:
        return round(c[k] / c["n"], 4) if c["n"] else None

    table = {k: {"n": v["n"], "r1w": v["r1w"], "r1_step": v["r1"], "r2": v["r2"],
                 "either": v["either"], "r1w_frac": frac(v, "r1w"),
                 "r2_frac": frac(v, "r2")}
             for k, v in sorted(buckets.items())}
    up = buckets["MUST-NOT-REMOVE::runup"]
    acc_all = buckets["accepted::ALL"]
    des_all = buckets["des::ALL"]

    def env(v: list[float]) -> dict:
        a = np.asarray(v, float)
        if not len(a):
            return {"n": 0}
        p95 = float(np.percentile(a, 95))
        return {"n": int(len(a)),
                "p50": round(float(np.percentile(a, 50)), 2),
                "p95": round(p95, 2),
                "p99": round(float(np.percentile(a, 99)), 2),
                "max": round(float(a.max()), 1),
                "beyond_3x_p95": int((a > 3 * p95).sum()),
                "beyond_3x_p95_frac": round(float((a > 3 * p95).mean()), 4)}
    envelope = {k: env(v) for k, v in speeds.items()}
    envelope["note"] = ("|v_x| px/frame of the step into a row; R1's 15 px bar sits at "
                        f"{env(speeds['accepted']).get('p50')} = the accepted p50, i.e. the "
                        "threshold is the typical speed of legitimate motion, not an outlier bar")
    doc = {
        "scope": {"clips": len(clip_ids), "rows": rows_total, "accepted": accepted_total,
                  "deselected": des_total, "fires_accepted": len(fires)},
        "knobs": {"R1": R.DEFAULT_R["R1"], "R2": R.DEFAULT_R["R2"],
                  "shipping": R.SHIPPING_R},
        "must_not_remove_first": table.get("MUST-NOT-REMOVE::runup_plateau"),
        "table": table,
        "precision_on_removals_bound": {
            "note": "R removals land on accepted rows only; the label-free upper bound on "
                    "precision is breaks_within_firing/(all_firing) at the measured rates.",
            "r1w": f"{des_all['r1w']}/({des_all['r1w']}+{acc_all['r1w']})",
            "r1w_value": round(des_all["r1w"] / (des_all["r1w"] + acc_all["r1w"]), 4)
            if (des_all["r1w"] + acc_all["r1w"]) else None,
            "r2": f"{des_all['r2']}/({des_all['r2']}+{acc_all['r2']})",
            "r2_value": round(des_all["r2"] / (des_all["r2"] + acc_all["r2"]), 4)
            if (des_all["r2"] + acc_all["r2"]) else None,
        },
        "consistency_vs_bake": consistency,
        "envelope": envelope,
        "per_clip_fires": per_clip,
        "fires": fires,
    }
    (PRE / "E3_metrics.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")

    print(f"clips {len(clip_ids)} rows {rows_total} accepted {accepted_total} "
          f"deselected {des_total}")
    print(f"{'class':34s} {'n':>5s} {'R1w':>5s} {'R1s':>5s} {'R2':>5s} {'either':>6s} "
          f"{'R1w%':>7s} {'R2%':>7s}")
    for k, v in table.items():
        print(f"{k:34s} {v['n']:5d} {v['r1w']:5d} {v['r1_step']:5d} {v['r2']:5d} "
              f"{v['either']:6d} {v['r1w_frac']:7.2%} {v['r2_frac']:7.2%}")
    print("consistency:", consistency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
