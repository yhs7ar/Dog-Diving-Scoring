"""E0 probe — find the arithmetic that produced the stored 16.056233 (read-only).

The stored aggregate is not a function of the stored cells under the shipped mean_cf.
This tries plausible mis-pairings (list order skew) that would explain it, and prints the
one that reproduces all three stored metrics simultaneously, if any does.
"""
from __future__ import annotations

import json
from itertools import permutations
from pathlib import Path

AB = Path(__file__).resolve().parent / "ab"


def mean_cf(baked, base):
    vals, carried = [], 0
    for b, v in zip(baked, base):
        if v is not None:
            vals.append(v)
        elif b is not None:
            vals.append(b)
            carried += 1
    return sum(vals) / len(vals), carried


def orders(cells, field):
    """A few candidate orderings of one metric column."""
    idx = {
        "row": list(range(len(cells))),
        "clip": sorted(range(len(cells)), key=lambda i: (cells[i]["clip"], str(cells[i]["n_points"]))),
        "delta_abs": sorted(range(len(cells)),
                            key=lambda i: (-abs((cells[i]["baked_in"] or 0) - (cells[i]["base_in"] or 0)),
                                           cells[i]["clip"], str(cells[i]["n_points"]))),
        "delta_asc": sorted(range(len(cells)),
                            key=lambda i: ((cells[i]["baked_in"] or 0) - (cells[i]["base_in"] or 0),
                                           cells[i]["clip"], str(cells[i]["n_points"]))),
        "baked_asc": sorted(range(len(cells)),
                            key=lambda i: (cells[i]["baked_" + field] if cells[i]["baked_" + field]
                                           is not None else 1e9)),
        "base_asc": sorted(range(len(cells)),
                           key=lambda i: (cells[i]["base_" + field] if cells[i]["base_" + field]
                                          is not None else 1e9)),
    }
    return {k: [cells[i]["base_" + field] for i in v] for k, v in idx.items()}, \
           {k: [cells[i]["baked_" + field] for i in v] for k, v in idx.items()}


def main() -> None:
    d = json.loads((AB / "d3_c1.json").read_text(encoding="utf-8"))
    cells = d["cells"]
    targets = {"in": (16.056233, 4), "px": (18.600580, 4), "acc": (90.528275, 4)}
    hits = []
    for field, (tmean, tcarried) in targets.items():
        base_o, baked_o = orders(cells, field)
        for nb, base in base_o.items():
            for kb, baked in baked_o.items():
                for shift in (-1, 0, 1):
                    b = base[shift:] + base[:shift] if shift else base
                    m, c = mean_cf(baked, b)
                    if abs(m - tmean) < 5e-6 and c == tcarried:
                        hits.append((field, nb, kb, shift, m, c))
    print("reproducing mis-pairings:", hits if hits else "NONE")
    print("\ncanonical (row order, no shift):")
    for field, (tmean, tcarried) in targets.items():
        m, c = mean_cf([x["baked_" + field] for x in cells], [x["base_" + field] for x in cells])
        print(f"   {field}: {m:.6f} carried {c}  (stored {tmean:.6f} / {tcarried})")

    # what single carried value would be needed to reach the stored number at 293 cells?
    print("\nwhat the stored number would require:")
    for field, (tmean, tcarried) in targets.items():
        scored = [x["baked_" + field] for x in cells if x["baked_" + field] is not None]
        dead = [x["base_" + field] for x in cells
                if x["baked_" + field] is None and x["base_" + field] is not None]
        need = tmean * 293 - sum(scored) - sum(dead)
        print(f"   {field}: scored n={len(scored)} sum={sum(scored):.6f}; dead n={len(dead)} "
              f"sum={sum(dead):.6f}; to average {tmean} over 293 the 4th carried cell would have "
              f"to be {need:.6f}")

    # is such a value present anywhere in the baseline results for a train clip?
    res = Path(d["baseline_results"])
    doc = json.loads(res.read_text(encoding="utf-8"))
    split = json.loads((Path(__file__).resolve().parents[1] / "holdout_split.json").read_text())
    train = set(split["train"])
    pool = []
    for row in doc["rows"]:
        if row["clip_id"] not in train:
            continue
        for run in row["runs"]:
            for k in ("score_error_in", "score_error_px", "pixel_error_px"):
                v = run.get(k)
                if v is not None:
                    pool.append((k, row["clip_id"], run["n_points"], v))
    for field, (tmean, _) in targets.items():
        scored = [x["baked_" + field] for x in cells if x["baked_" + field] is not None]
        dead = [x["base_" + field] for x in cells
                if x["baked_" + field] is None and x["base_" + field] is not None]
        need = tmean * 293 - sum(scored) - sum(dead)
        near = sorted(pool, key=lambda t: abs(t[3] - need))[:3]
        print(f"   nearest baseline value to the required {need:.6f} ({field}): "
              + ", ".join(f"{a} {b}/n{c} = {v:.6f}" for a, b, c, v in near))


if __name__ == "__main__":
    main()
