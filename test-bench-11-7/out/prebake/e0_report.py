"""E0 — emit out/prebake/E0_arithmetic.md and E0_corrected_aggregates.json (read-only inputs).

Gate (PLAN-physics-v2 §5 E0): "reconcile mean_cf with its cells — reproduce 16.056233 from the
CSVs or declare the aggregate wrong and fix it. Gate: a written arithmetic trace."

Finding: 16.056233 reproduces exactly, but only under an inverted read of
``out/prebake_ab.py::mean_cf``: the function signature is ``mean_cf(baked, base)`` while the body
treats the FIRST argument as base (``for b, v in zip(baked, base)`` then ``if v is not None``
prefers ``v`` — the base column). So the gate number averages the CONTROL value wherever the
control is scored and only the treatment value on cells the control never scored. Control
artifacts (baked == base) are immune, which is why the no-op lock never caught it.

This script writes nothing except the two E0 artefacts, both under out/prebake/.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

PRE = Path(__file__).resolve().parent
AB = PRE / "ab"
CONTROL = "a3_only"


def cells_of(name: str) -> list[dict]:
    return json.loads((AB / f"{name}.json").read_text(encoding="utf-8"))["cells"]


def intend(cells: list[dict], field: str) -> tuple[float, int, float, int, list[float]]:
    """Documented carry-forward: treatment value where scored, control value where the
    treatment lost the cell. returns (mean, carried, numerator, denominator, values)."""
    vals, carried = [], 0
    for c in cells:
        v, b = c[f"baked_{field}"], c[f"base_{field}"]
        if v is not None:
            vals.append(v)
        elif b is not None:
            vals.append(b)
            carried += 1
    return sum(vals) / len(vals), carried, sum(vals), len(vals), vals


def shipped(cells: list[dict], field: str) -> tuple[float, int, int]:
    """Exactly out/prebake_ab.py::mean_cf as called — ``summarize`` passes (baked, base), and the
    body prefers the SECOND positional argument (the base column)."""
    vals, n_carried = [], 0
    for c in cells:
        baked, base = c[f"baked_{field}"], c[f"base_{field}"]
        for b, v in zip([baked], [base]):                   # b <- baked, v <- base
            if v is not None:                               # v is the BASE column
                vals.append(v)
            elif b is not None:                             # b is the BAKED column
                vals.append(b)
                n_carried += 1
    return sum(vals) / len(vals), n_carried, len(vals)


def scored(cells: list[dict], field: str = "in") -> dict[tuple[str, str], float]:
    return {(c["clip"], str(c["n_points"])): c[f"baked_{field}"]
            for c in cells if c[f"baked_{field}"] is not None}


def main() -> None:
    names = ["a3_only", "d3_ctl_a3_b5", "off", "d3_c1", "d3_c1c2", "d3_c5"]
    docs = {n: json.loads((AB / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    ctl_cells = docs[CONTROL]["cells"]
    ctl_in = scored(ctl_cells)

    print("== per-artifact reconciliation ==")
    table = {}
    for name in names:
        cells = docs[name]["cells"]
        row = {}
        for field in ("in", "px", "acc"):
            m_i, car_i, num_i, den_i, _ = intend(cells, field)
            m_s, car_s, den_s = shipped(cells, field)
            art = docs[name]["aggregates"][f"{ {'in': 'score_in', 'px': 'pixel_px', 'acc': 'accuracy_pct'}[field] }"]
            row[field] = {"intended_mean": m_i, "intended_numerator": num_i,
                          "intended_denominator": den_i, "intended_carried": car_i,
                          "shipped_mean": m_s, "shipped_denominator": den_s,
                          "shipped_carried": car_s, "stored_mean_cf": art["mean_cf"],
                          "stored_n_carried": art["n_carried"],
                          "reproduces_shipped": abs(m_s - art["mean_cf"]) < 5e-7,
                          "reproduces_intended": abs(m_i - art["mean_cf"]) < 5e-7}
        table[name] = row
        print(f"{name:14s} in: stored {row['in']['stored_mean_cf']:.6f} | "
              f"shipped {row['in']['shipped_mean']:.6f} ({row['in']['reproduces_shipped']}) | "
              f"intended {row['in']['intended_mean']:.6f} ({row['in']['reproduces_intended']})")

    # ---- the two populations of the d3_c1 gate number -------------------------------------
    trt_cells = docs["d3_c1"]["cells"]
    trt_in = scored(trt_cells)
    both = sorted(set(ctl_in) & set(trt_in))
    dead = sorted(set(ctl_in) - set(trt_in))
    new = sorted(set(trt_in) - set(ctl_in))
    ctl_on_common = np.array([ctl_in[k] for k in both])
    trt_on_common = np.array([trt_in[k] for k in both])
    d = trt_on_common - ctl_on_common
    sem = d.std(ddof=1) / np.sqrt(len(d))
    clips = sorted({k[0] for k in both})
    by_clip = {c: np.array([trt_in[k] - ctl_in[k] for k in both if k[0] == c]) for c in clips}
    rng = np.random.default_rng(0)
    boots = np.array([np.concatenate([by_clip[c] for c in rng.choice(clips, len(clips), True)]).mean()
                      for _ in range(20000)])

    m_i, car_i, num_i, den_i, _ = intend(trt_cells, "in")
    m_s, car_s, den_s = shipped(trt_cells, "in")
    ctl_m, ctl_car, ctl_num, ctl_den, _ = intend(ctl_cells, "in")
    dead_sum = sum(ctl_in[k] for k in dead)
    new_sum = sum(trt_in[k] for k in new)
    stored_c1 = docs["d3_c1"]["aggregates"]["score_in"]["mean_cf"]

    # ---- corrected table for every treatment ------------------------------------------------
    c5_i, c5_car, c5_num, c5_den, _ = intend(docs["d3_c5"]["cells"], "in")
    c5_cells = docs["d3_c5"]["cells"]
    c5_in = scored(c5_cells)
    c5_both = sorted(set(ctl_in) & set(c5_in))
    c5_new = sorted(set(c5_in) - set(ctl_in))
    c5_dead = sorted(set(ctl_in) - set(c5_in))
    c5_d = np.array([c5_in[k] - ctl_in[k] for k in c5_both])
    c1c2_i, *_ = intend(docs["d3_c1c2"]["cells"], "in")
    c1c2_shipped = shipped(docs["d3_c1c2"]["cells"], "in")[0]
    c1c2_cells = {(c["clip"], str(c["n_points"])): c for c in docs["d3_c1c2"]["cells"]}
    diff_cells = [(k, c["baked_in"], c1c2_cells[k]["baked_in"]) for k, c in
                  {(c["clip"], str(c["n_points"])): c for c in trt_cells}.items()
                  if c["baked_in"] is not None and c1c2_cells[k]["baked_in"] is not None
                  and abs(c["baked_in"] - c1c2_cells[k]["baked_in"]) > 0]
    n_diff_ctl_scored = sum(1 for k, _, _ in diff_cells if k in ctl_in)
    max_abs_cell_diff = max((abs(y - x) for _, x, y in diff_cells), default=0.0)

    payload = {
        "milestone": "E0",
        "control": CONTROL,
        "control_mean_cf": ctl_m,
        "control_numerator": ctl_num,
        "control_denominator": ctl_den,
        "stored_d3_c1_mean_cf": stored_c1,
        "shipped_reading_mean_cf": m_s,
        "intended_reading_mean_cf": m_i,
        "stored_minus_intended": stored_c1 - m_i,
        "artifacts": {n: table[n]["in"] for n in names},
        "d3_c1": {"n_common": len(both), "n_dead": len(dead), "n_new": len(new),
                  "control_mean_on_common": float(ctl_on_common.mean()),
                  "treatment_mean_on_common": float(trt_on_common.mean()),
                  "paired_delta": float(d.mean()), "paired_sd": float(d.std(ddof=1)),
                  "paired_sem": float(sem),
                  "cluster_boot_ci95": [float(np.percentile(boots, 2.5)),
                                        float(np.percentile(boots, 97.5))],
                  "cluster_boot_p_lt0": float((boots < 0).mean())},
        "d3_c1c2": {"intended_mean_cf": c1c2_i,
                    "shipped_mean_cf": c1c2_shipped,
                    "n_cells_differing": len(diff_cells),
                    "n_cells_differing_control_scored": n_diff_ctl_scored,
                    "max_abs_cell_diff": max_abs_cell_diff,
                    "shipped_diff_vs_d3_c1": c1c2_shipped - m_s},
        "d3_c5": {"stored_mean_cf": docs["d3_c5"]["aggregates"]["score_in"]["mean_cf"],
                  "shipped_mean_cf": shipped(c5_cells, "in")[0],
                  "intended_mean_cf": c5_i, "intended_numerator": c5_num,
                  "intended_denominator": c5_den, "intended_carried": c5_car,
                  "n_common": len(c5_both), "n_new": len(c5_new), "n_dead": len(c5_dead),
                  "paired_delta_on_common": float(c5_d.mean()),
                  "paired_sem_on_common": float(c5_d.std(ddof=1) / np.sqrt(len(c5_d))),
                  "delta_vs_control_intended": c5_i - ctl_m},
    }
    (PRE / "E0_corrected_aggregates.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")

    # ---------------------------------------------------------------- markdown trace --------
    L = []
    a = L.append
    a("# E0 — `mean_cf` reconciliation (arithmetic trace)")
    a("")
    a("Read-only audit of `out/prebake/ab/*.json` + `out/prebake/ab/*.csv` (348 train cells = 58 clips × 6).")
    a("Reproducer: `out/prebake/e0_reconcile.py`, `out/prebake/e0_probe.py`, `out/prebake/e0_report.py`.")
    a("")
    a("## 0. Verdict")
    a("")
    a("**The aggregate is wrong; the cells are right.** `16.056233` reproduces to the last digit, but only")
    a("under an argument inversion in `out/prebake_ab.py::mean_cf`. The documented carry-forward"
      " (treatment value where scored, control value where the treatment lost the cell) gives")
    a(f"**{m_i:.6f}** on the same 348 cells. Every artifact with `n_carried > 0` is affected:")
    a("`d3_c1`, `d3_c1c2`, `d3_c5`. Every artifact with `n_carried == 0` (where `baked == base` cell for")
    a("cell) is immune — which is exactly why the `--expect-baseline` no-op lock never caught it.")
    a("")
    a("## 1. The defect, in full")
    a("")
    a("`out/prebake_ab.py:72-81`:")
    a("")
    a("```python")
    a("def mean_cf(baked: list, base: list):")
    a("    for b, v in zip(baked, base):      # b <- baked,  v <- base   (names inverted)")
    a("        if v is not None:  vals.append(v)      # appends the BASE value")
    a("        elif b is not None: vals.append(b)     # carries the BAKED value")
    a("```")
    a("")
    a("The intended reading — the one the plan's §4.3 gate means — is \"treatment value where the treatment")
    a("scored, control value carried where the treatment lost the cell\". With the call as shipped")
    a("(`summarize()` passes `(baked, base)`), the gate number prefers the *control* value on every cell the")
    a("control scored, and uses the treatment value only on cells the control never scored. `mean_scored`")
    a("and `median_cf` in the same `summarize()` use the correct direction")
    a("(`vec = [v if v is not None else b for b, v in zip(base, baked)]`), so the stored")
    a("`mean_scored`/`median_cf` are right and only `mean_cf` is inverted — corroboration that this is an")
    a("argument-order bug, not an intended definition.")
    a("")
    a("## 2. Control reproduces exactly (the mapping cells → aggregate is sound)")
    a("")
    a(f"- `a3_only` scored cells: **288**; numerator `{ctl_num:.6f}`.")
    a(f"- `{ctl_num:.6f} / 288 = {ctl_m:.6f}` — stored `{docs['a3_only']['aggregates']['score_in']['mean_cf']:.6f}`,"
      f" Δ {ctl_m - docs['a3_only']['aggregates']['score_in']['mean_cf']:+.2e}, carried 0 = stored 0.")
    a("- `baked == base` on all 348 cells here, so both readings coincide: the control cannot detect the bug.")
    a("")
    a("## 3. Treatment: the stored number, decomposed")
    a("")
    a(f"Stored: `mean_cf` = `{stored_c1:.6f}`, `n_carried` = 4, `n_scored` = 289.")
    a("")
    a("Shipped (inverted) reading — denominator 292 = 288 control-scored + 4 treatment-only cells:")
    a("")
    a(f"- control values on the 288 cells it scored: `{ctl_num:.6f}`")
    a(f"- the 4 cells the control never scored (the *new* cells), treatment values: `{new_sum:.6f}`")
    a(f"- numerator `{ctl_num + new_sum:.6f}`, denominator `288 + 4 = {den_s}`")
    a(f"- mean = `{ctl_num + new_sum:.6f} / {den_s} = {(ctl_num + new_sum) / den_s:.9f}`"
      f" → **{stored_c1:.6f}** ✔ stored value explained to 6 dp")
    a("")
    a("So `16.056233` is *not* a measure of what C1 did to the clips: it is the control mean with four")
    a(f"new high-error cells (mean `{new_sum / len(new):.6f}`) averaged in. It is invariant to every treatment")
    a("value on the 288 control-scored cells — C1 could have driven all 288 to zero and this number would")
    a("not move a digit. What it reports is cells entering and leaving the population, not the edit.")
    a("")
    a("Intended reading — denominator 292 = 289 treatment-scored + 3 dead cells carried at control value:")
    a("")
    dead_terms = " + ".join(f"{ctl_in[k]:.6f}" for k in dead)
    a(f"- treatment-scored: 289 cells, numerator `{num_i - dead_sum:.6f}`")
    a(f"- dead cells ({len(dead)}), carried at their control value: {dead_terms} = `{dead_sum:.6f}`"
      " (`191551_camera1/n4`, `191808_camera1/n8`, `192557_camera0/n4`, all `status=no_crossing`)")
    a(f"- numerator `{num_i:.6f}`, denominator `289 + 3 = {den_i}`")
    a(f"- mean = `{num_i:.6f} / {den_i} = {m_i:.9f}` → **{m_i:.6f}**")
    a("")
    a(f"Corrected delta vs control: `{m_i:.6f} − {ctl_m:.6f} = {m_i - ctl_m:+.6f}`")
    a(f"(stored claim was `{stored_c1:.6f} − {ctl_m:.6f} = {stored_c1 - ctl_m:+.6f}`).")
    a("")
    a("## 4. Neither number is gate-legal — the cell set is not fixed")
    a("")
    a(f"`scored in control` 288, `scored in treatment` 289, `scored in both` {len(both)};")
    a(f"**dead** {len(dead)}, **new** {len(new)}. Both means in §3 average over populations that differ from")
    a("the control's, and PLAN-physics-v2 §4.3 says cell death is a failure, never re-entered at baseline.")
    a("The only like-for-like comparison is the intersection:")
    a("")
    a(f"- control on the {len(both)} common cells: `{ctl_on_common.sum():.6f} / {len(both)} = {ctl_on_common.mean():.6f}`")
    a(f"- treatment on the same {len(both)}: `{trt_on_common.sum():.6f} / {len(both)} = {trt_on_common.mean():.6f}`")
    a(f"- paired Δ = `{d.sum():.6f} / {len(d)} = {d.mean():+.6f}`, sd {d.std(ddof=1):.6f}, "
      f"sem {sem:.6f}, CI95 [{d.mean() - 1.96 * sem:+.3f}, {d.mean() + 1.96 * sem:+.3f}]")
    i_worst = int(np.argmin(d))
    loo = np.delete(d, i_worst)
    a(f"- {int((d < 0).sum())} cells improve, {int((d > 0).sum())} regress, {int((d == 0).sum())}"
      f" unchanged ({int((d < 0).sum()) + int((d > 0).sum()) + int((d == 0).sum())} = {len(d)});"
      f" range {d.min():+.3f} to {d.max():+.3f}")
    a(f"- the single worst cell `{both[i_worst][0]}/n{both[i_worst][1]}` is {d[i_worst]:+.6f}, "
      f"{abs(d[i_worst]) / abs(d.sum()):.2f}× the entire sum: drop it and the mean Δ becomes "
      f"{loo.sum():+.6f} / {len(loo)} = {loo.mean():+.6f} — the sign of the mean is one cell's")
    a(f"- clip-clustered bootstrap (20000 draws over {len(clips)} clips): CI95 "
      f"[{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}], "
      f"P(Δ<0) = {(boots < 0).mean():.3f}")
    a("")
    a("C1 is indistinguishable from a no-op at this n; it is not \"wrong-way\" and it is not a pass.")
    a("")
    a("## 5. Blast radius — the other two treatments")
    a("")
    a("| artifact | stored `mean_cf` | shipped reading | intended reading | stored − intended |")
    a("|---|---|---|---|---|")
    for n in names:
        r = table[n]["in"]
        a(f"| `{n}` | {r['stored_mean_cf']:.6f} | {r['shipped_mean']:.6f}"
          f"{' ✔' if r['reproduces_shipped'] else ''} | {r['intended_mean']:.6f} | "
          f"{r['stored_mean_cf'] - r['intended_mean']:+.6f} |")
    a("")
    a(f"- `d3_c1c2` stores the *identical* `{stored_c1:.6f}` although {len(diff_cells)} of its cells differ"
      f" from `d3_c1` by up to {max_abs_cell_diff:.6f} in. Under the inverted reading the two numbers are"
      f" bit-identical (Δ = {abs(m_s - c1c2_shipped):.2e}) because every one of those {len(diff_cells)}"
      f" cells ({n_diff_ctl_scored}/{len(diff_cells)}) is a control-scored cell, whose treatment value the"
      f" inverted function discards. The cells' true effect shows only in the intended mean:"
      f" `{m_i:.6f}` vs `{c1c2_i:.6f}`, Δ {c1c2_i - m_i:+.6f}.")
    c5_stored = docs["d3_c5"]["aggregates"]["score_in"]["mean_cf"]
    a(f"- `d3_c5` (C5) is the serious one: stored `{c5_stored:.6f}` = `{c5_stored - ctl_m:+.6f}` vs control,"
      f" which is STATE.md's \"**−0.224120, PASS**\". Intended reading is `{c5_i:.6f}` ="
      f" `{c5_i - ctl_m:+.6f}` — **the sign flips**. Its {len(c5_new)} new cells (mean"
      f" `{sum(c5_in[k] for k in c5_new) / len(c5_new):.6f}`) are what the inverted number was buying;")
    a(f"  on the {len(c5_both)} cells scored in both, the paired Δ is "
      f"`{c5_d.mean():+.6f}` ± {c5_d.std(ddof=1) / np.sqrt(len(c5_d)):.6f} sem, and it killed"
      f" {len(c5_dead)} cells (`no_crossing`) against {len(c5_new)} new — so C5 is a loss on every"
      " axis that E0 can measure.")
    a("  **C5's \"−0.224120, PASS\" is withdrawn: read correctly it is +0.305102, a loss.**")
    a("")
    a("## 6. Fix")
    a("")
    a("The call site is wrong, not the body. `summarize()` (line 85) calls `mean_cf(baked, base)` while the")
    a("body treats its **second** positional as the preferred column. One line, in `out/prebake_ab.py`")
    a("(outside this fire's write allowance — proposed, not applied):")
    a("")
    a("```diff")
    a(" def summarize(baked: list, base: list) -> dict:")
    a("-    m, carried = mean_cf(baked, base)")
    a("+    m, carried = mean_cf(base, baked)")
    a("```")
    a("")
    a("After it, `mean_cf`'s first parameter really is the base column, which is what its body assumes and")
    a("what its own sibling line (`vec = [v if v is not None else b for b, v in zip(base, baked)]`) already")
    a("does. Renaming the signature to `mean_cf(base, baked)` afterwards is hygiene, **not** a fix: renaming")
    a("the parameters while leaving the call site unchanged reproduces the bug exactly.")
    a("")
    a("Verification of the fix is cheap and must gate any future A/B: re-run `a3_only` (mean_cf must stay")
    a("15.950722, it is the fixed point of both readings) and then `d3_c1`, whose mean_cf must come out")
    a(f"**{m_i:.6f}**, not {stored_c1:.6f}. Corrected values for the three affected artifacts are in")
    a("`out/prebake/E0_corrected_aggregates.json`; no stored artifact was rewritten and `mean_cf` in the")
    a("ab JSONs still carries the old numbers.")
    a("")
    a("**Gate consequence for §4.3:** `mean_cf` cannot be read as a gate until this line is fixed AND the")
    a("denominator is pinned to a stable cell set. E1 is a read-only geometry milestone and does not")
    a("depend on it; E3's A/B gate does.")
    a("")
    (PRE / "E0_arithmetic.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\nwrote", PRE / "E0_arithmetic.md", "and", PRE / "E0_corrected_aggregates.json")
    print("d3_c1 intended %.9f vs stored %.6f" % (m_i, stored_c1))
    print("d3_c5 stored %.6f vs control %.6f (stored %+.6f) | intended %.6f (%+.6f)"
          % (c5_stored, ctl_m, c5_stored - ctl_m, c5_i, c5_i - ctl_m))


if __name__ == "__main__":
    main()
