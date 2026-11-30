"""E3 corrected paired reducer — the gate numbers, recomputed from the cells themselves.

``PLAN-physics-v2.md`` §5 E3 gate §4.1–§4.4.  Deliberately does **not** call
``out/prebake_ab.py::summarize`` (its carry-forward arithmetic is the E0 defect and its
call-site swap is not authorized): every number below is recomputed from ``ab/<arm>.json``'s
``cells`` list, which is the frozen per-cell record.

Conventions, stated before the numbers (skill §5):
* a *stable cell* is a (clip, n_points) scored in **both** the control and the arm;
* a *dead cell* is scored in the control and unscored in the arm — a failure under §4.3, never
  re-entered at the baseline value;
* a *new cell* is scored in the arm and not the control — reported, never mixed into the delta;
* the paired delta is the mean of (arm − control) over the stable cells, with sd/sem/CI95 and a
  clip-level bootstrap (the 6 ``n_points`` cells of one clip are not independent).

Writes ``out/prebake/E3_ab.json``.
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
AB = PRE / "ab"
BOOT = 20000
SEED = 20261125


def cells_of(arm: str) -> dict[tuple[str, str], dict]:
    doc = json.loads((AB / f"{arm}.json").read_text(encoding="utf-8"))
    return {(c["clip"], str(c["n_points"])): c for c in doc["cells"]}, doc


def ci95(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n < 2:
        return (float("nan"), float("nan"))
    sd = statistics.stdev(vals)
    sem = sd / (n ** 0.5)
    return (statistics.mean(vals) - 1.96 * sem, statistics.mean(vals) + 1.96 * sem)


def boot_clip(deltas: dict[str, list[float]]) -> dict:
    """Clip-level bootstrap of the paired delta (resample clips, keep their cells together)."""
    clips = sorted(deltas)
    rng = random.Random(SEED)
    means = []
    for _ in range(BOOT):
        pick = [clips[rng.randrange(len(clips))] for _ in clips]
        pool = [v for c in pick for v in deltas[c]]
        if pool:
            means.append(sum(pool) / len(pool))
    means.sort()
    return {"n_clips": len(clips), "boot_mean": statistics.mean(means),
            "ci95": [means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]],
            "p_delta_lt0": sum(1 for m in means if m < 0) / len(means)}


def removals_of(arm: str) -> dict:
    """Accepted rows the arm's bake turned into ``accepted:false``, by rule id."""
    work = AB / arm / "work"
    per_rule: dict[str, int] = {}
    n = 0
    for clip_dir in sorted(p for p in work.iterdir() if p.is_dir()):
        f = clip_dir / "detections.json"
        if not f.is_file():
            continue
        for rec in json.loads(f.read_text(encoding="utf-8")):
            auto = rec.get("auto") or {}
            if auto.get("verdict") == "reject" and rec.get("accepted") is False:
                rid = str(auto.get("rule"))
                per_rule[rid] = per_rule.get(rid, 0) + 1
                n += 1
    return {"n_removed": n, "by_rule": per_rule}


def compare(ctl: dict, arm: str) -> dict:
    a, doc = cells_of(arm)
    keys = sorted(set(ctl) | set(a))
    stable, died, new = [], [], []
    for k in keys:
        cv = ctl[k]["baked_in"] if k in ctl else None
        av = a[k]["baked_in"] if k in a else None
        if cv is not None and av is not None:
            stable.append((k, cv, av))
        elif cv is not None and av is None:
            died.append({"clip": k[0], "n_points": k[1], "control_in": cv,
                         "status": a[k]["status"] if k in a else "missing"})
        elif cv is None and av is not None:
            new.append({"clip": k[0], "n_points": k[1], "arm_in": av})
    ctl_vals = [v for (_k, v, _a) in stable]
    arm_vals = [v for (_k, _c, v) in stable]
    deltas = {k[0]: [] for k in ctl}
    for k, c, v in stable:
        deltas[k[0]].append(v - c)
    d = [v - c for (_k, c, v) in stable]
    per_clip = doc["per_clip"]
    lost = [{"clip": cid, "base_best_in": v["base_best_in"]}
            for cid, v in per_clip.items()
            if v["base_best_in"] is not None and v["base_best_in"] <= 5.0 and v["n_scored"] == 0]
    rem = removals_of(arm)
    return {
        "arm": arm,
        "n_cells": len(a), "n_scored": sum(1 for c in a.values() if c["baked_in"] is not None),
        "stable_cells": len(stable), "dead_cells": len(died), "new_cells": len(new),
        "dead_cell_list": died, "new_cell_list": new,
        "mean_control_stable": round(sum(ctl_vals) / len(ctl_vals), 6) if ctl_vals else None,
        "mean_arm_stable": round(sum(arm_vals) / len(arm_vals), 6) if arm_vals else None,
        "paired_delta": round(statistics.mean(d), 6) if d else None,
        "paired_sd": round(statistics.stdev(d), 6) if len(d) > 1 else None,
        "paired_sem": round(statistics.stdev(d) / len(d) ** 0.5, 6) if len(d) > 1 else None,
        "paired_ci95_analytic": [round(x, 4) for x in ci95(d)],
        "paired_bootstrap": boot_clip({k: v for k, v in deltas.items() if v}),
        "lost_score_with_base_best_le_5": lost,
        "detections_changed_clips": doc["n_clips_detections_changed"],
        "removals": rem,
        "harness_note": {"mean_cf_unused": doc["aggregates"]["score_in"]["mean_cf"],
                         "why": "prebake_ab.summarize carry-forward is the E0 defect; "
                                "not read as a gate number"},
    }


def main() -> int:
    ctl, ctl_doc = cells_of("e3_ctl")
    out = {"control": {"n_cells": len(ctl),
                       "n_scored": sum(1 for c in ctl.values() if c["baked_in"] is not None),
                       "mean_scored": round(sum(c["baked_in"] for c in ctl.values()
                                                if c["baked_in"] is not None)
                                            / max(1, sum(1 for c in ctl.values()
                                                         if c["baked_in"] is not None)), 6),
                       "n_removed": removals_of("e3_ctl")["n_removed"]},
           "arms": {}}
    for arm in ("e3_r1", "e3_r2", "e3_r1r2"):
        out["arms"][arm] = compare(ctl, arm)
    (PRE / "E3_ab.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"control: {out['control']['n_scored']}/{len(ctl)} scored, "
          f"mean {out['control']['mean_scored']}, removed {out['control']['n_removed']}")
    for arm, r in out["arms"].items():
        print(f"{arm:9s} removed {r['removals']['n_removed']:3d} {r['removals']['by_rule']} | "
              f"stable {r['stable_cells']} dead {r['dead_cells']} new {r['new_cells']} | "
              f"ctl {r['mean_control_stable']} arm {r['mean_arm_stable']} "
              f"Δ {r['paired_delta']} ± {r['paired_sem']} (sd {r['paired_sd']}) "
              f"CI {r['paired_ci95_analytic']} boot {r['paired_bootstrap']['ci95']} "
              f"P(Δ<0) {r['paired_bootstrap']['p_delta_lt0']:.3f} | lost {len(r['lost_score_with_base_best_le_5'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
