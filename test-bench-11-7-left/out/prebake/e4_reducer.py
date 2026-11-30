"""E4 corrected paired reducer — the gate numbers for the four E4 arms.

Reuses ``e3_reducer``'s arithmetic verbatim (stable/dead/new cell split, paired delta, clip-level
bootstrap) and never calls ``out/prebake_ab.py::summarize``; the call-site swap is still
unauthorised.

Control policy, stated before the numbers:
* ``e4_r3w`` and ``e4_r3`` are old-row arms and are paired against **e3_ctl** (A3+B5, no new
  evidence) — the plan's control;
* ``e4_ctl_raw`` measures what attaching the candidate rows costs, also against ``e3_ctl``;
* ``e4_r4`` is a candidate-side rule, so its **isolating** control is ``e4_ctl_raw`` (same rules
  plus the same candidates); pairing it against ``e3_ctl`` would credit R4 with the candidate
  evidence.  Both pairings are reported, labelled.

Writes ``out/prebake/E4_ab.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PRE = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(PRE))

from e3_reducer import cells_of, compare  # noqa: E402  (reuse, do not re-implement)


def main() -> int:
    ctl, _doc = cells_of("e3_ctl")
    raw_ctl, _ = cells_of("e4_ctl_raw")
    out = {"control_e3": {"n_cells": len(ctl),
                          "n_scored": sum(1 for c in ctl.values() if c["baked_in"] is not None)},
           "control_e3_raw_evidence": {"n_cells": len(raw_ctl),
                                       "n_scored": sum(1 for c in raw_ctl.values()
                                                       if c["baked_in"] is not None)},
           "arms": {}}
    for arm in ("e4_r3w", "e4_r3", "e4_ctl_raw"):
        out["arms"][arm] = {"control": "e3_ctl", **compare(ctl, arm)}
    out["arms"]["e4_r4"] = {"control": "e4_ctl_raw", **compare(raw_ctl, "e4_r4")}
    out["arms"]["e4_r4_vs_e3_ctl"] = {"control": "e3_ctl", **compare(ctl, "e4_r4")}
    (PRE / "E4_ab.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for arm, r in out["arms"].items():
        print(f"{arm:16s} ctl={r['control']:11s} removed {r['removals']['n_removed']:3d} "
              f"{r['removals']['by_rule']} | stable {r['stable_cells']} dead {r['dead_cells']} "
              f"new {r['new_cells']} | ctl {r['mean_control_stable']} arm {r['mean_arm_stable']} "
              f"Δ {r['paired_delta']} ± {r['paired_sem']} CI {r['paired_ci95_analytic']} "
              f"boot {r['paired_bootstrap']['ci95']} | changed {r['detections_changed_clips']} | "
              f"lost {len(r['lost_score_with_base_best_le_5'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
