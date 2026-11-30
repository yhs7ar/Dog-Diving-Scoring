"""M2 (T1/T2) — build the recency/confidence weight-sweep suite config.

Cross-product of 8 weight schemes x 6 n_points (selection `last_n`, method
`traj_1_2`).  ``fit_weight="uniform"`` maps to the unweighted fork fit in
``_fit_weights``, so it reproduces the 15.42-in baseline exactly (sanity).

``label`` rides along on each method entry (ignored by the method) so the
analysis script can group results without parsing scheme+param back together.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC_CFG = REPO / "out" / "suite_traj_1_2.json"
OUT_CFG = REPO / "out" / "suite_m2_weights.json"

N_POINTS = [4, 6, 8, 12, 20, "all"]
# (scheme, param, label)
SCHEMES = [
    ("uniform", None, "uniform (baseline)"),
    ("recency_linear", None, "recency_linear"),
    ("recency_exp", 0.5, "recency_exp l=0.5"),
    ("recency_exp", 1.0, "recency_exp l=1.0"),
    ("recency_exp", 2.0, "recency_exp l=2.0"),
    ("recency_hard", None, "recency_hard k=n/2"),
    ("conf", None, "conf"),
    ("conf_recency", None, "conf_recency"),
]


def main() -> None:
    src = json.loads(SRC_CFG.read_text())
    clips = src["clips"]
    methods = []
    for scheme, param, label in SCHEMES:
        for n in N_POINTS:
            m = {"method": "traj_1_2", "n_points": n, "selection": "last_n",
                 "fit_weight": scheme, "label": label}
            if param is not None:
                m["fit_weight_param"] = param
            methods.append(m)
    cfg = {"clips": clips, "methods": methods}
    OUT_CFG.write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"wrote {OUT_CFG.name}: clips={len(clips)} methods={len(methods)} "
          f"(schemes={len(SCHEMES)} x n_points={len(N_POINTS)})")


if __name__ == "__main__":
    main()
