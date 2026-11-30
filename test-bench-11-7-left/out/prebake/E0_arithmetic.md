# E0 — `mean_cf` reconciliation (arithmetic trace)

Read-only audit of `out/prebake/ab/*.json` + `out/prebake/ab/*.csv` (348 train cells = 58 clips × 6).
Reproducer: `out/prebake/e0_reconcile.py`, `out/prebake/e0_probe.py`, `out/prebake/e0_report.py`.

## 0. Verdict

**The aggregate is wrong; the cells are right.** `16.056233` reproduces to the last digit, but only
under an argument inversion in `out/prebake_ab.py::mean_cf`. The documented carry-forward (treatment value where scored, control value where the treatment lost the cell) gives
**15.986995** on the same 348 cells. Every artifact with `n_carried > 0` is affected:
`d3_c1`, `d3_c1c2`, `d3_c5`. Every artifact with `n_carried == 0` (where `baked == base` cell for
cell) is immune — which is exactly why the `--expect-baseline` no-op lock never caught it.

## 1. The defect, in full

`out/prebake_ab.py:72-81`:

```python
def mean_cf(baked: list, base: list):
    for b, v in zip(baked, base):      # b <- baked,  v <- base   (names inverted)
        if v is not None:  vals.append(v)      # appends the BASE value
        elif b is not None: vals.append(b)     # carries the BAKED value
```

The intended reading — the one the plan's §4.3 gate means — is "treatment value where the treatment
scored, control value carried where the treatment lost the cell". With the call as shipped
(`summarize()` passes `(baked, base)`), the gate number prefers the *control* value on every cell the
control scored, and uses the treatment value only on cells the control never scored. `mean_scored`
and `median_cf` in the same `summarize()` use the correct direction
(`vec = [v if v is not None else b for b, v in zip(base, baked)]`), so the stored
`mean_scored`/`median_cf` are right and only `mean_cf` is inverted — corroboration that this is an
argument-order bug, not an intended definition.

## 2. Control reproduces exactly (the mapping cells → aggregate is sound)

- `a3_only` scored cells: **288**; numerator `4593.807838`.
- `4593.807838 / 288 = 15.950722` — stored `15.950722`, Δ -3.39e-07, carried 0 = stored 0.
- `baked == base` on all 348 cells here, so both readings coincide: the control cannot detect the bug.

## 3. Treatment: the stored number, decomposed

Stored: `mean_cf` = `16.056233`, `n_carried` = 4, `n_scored` = 289.

Shipped (inverted) reading — denominator 292 = 288 control-scored + 4 treatment-only cells:

- control values on the 288 cells it scored: `4593.807838`
- the 4 cells the control never scored (the *new* cells), treatment values: `94.612180`
- numerator `4688.420018`, denominator `288 + 4 = 292`
- mean = `4688.420018 / 292 = 16.056232939` → **16.056233** ✔ stored value explained to 6 dp

So `16.056233` is *not* a measure of what C1 did to the clips: it is the control mean with four
new high-error cells (mean `23.653045`) averaged in. It is invariant to every treatment
value on the 288 control-scored cells — C1 could have driven all 288 to zero and this number would
not move a digit. What it reports is cells entering and leaving the population, not the edit.

Intended reading — denominator 292 = 289 treatment-scored + 3 dead cells carried at control value:

- treatment-scored: 289 cells, numerator `4602.344440`
- dead cells (3), carried at their control value: 30.473817 + 19.720254 + 15.664070 = `65.858141` (`191551_camera1/n4`, `191808_camera1/n8`, `192557_camera0/n4`, all `status=no_crossing`)
- numerator `4668.202581`, denominator `289 + 3 = 292`
- mean = `4668.202581 / 292 = 15.986995140` → **15.986995**

Corrected delta vs control: `15.986995 − 15.950722 = +0.036273`
(stored claim was `16.056233 − 15.950722 = +0.105511`).

## 4. Neither number is gate-legal — the cell set is not fixed

`scored in control` 288, `scored in treatment` 289, `scored in both` 285;
**dead** 3, **new** 4. Both means in §3 average over populations that differ from
the control's, and PLAN-physics-v2 §4.3 says cell death is a failure, never re-entered at baseline.
The only like-for-like comparison is the intersection:

- control on the 285 common cells: `4527.949698 / 285 = 15.887543`
- treatment on the same 285: `4507.732260 / 285 = 15.816604`
- paired Δ = `-20.217437 / 285 = -0.070938`, sd 2.833004, sem 0.167813, CI95 [-0.400, +0.258]
- 69 cells improve, 56 regress, 160 unchanged (285 = 285); range -38.123 to +10.376
- the single worst cell `195725_camera1/n4` is -38.122940, 1.89× the entire sum: drop it and the mean Δ becomes +17.905502 / 284 = +0.063048 — the sign of the mean is one cell's
- clip-clustered bootstrap (20000 draws over 58 clips): CI95 [-0.508, +0.292], P(Δ<0) = 0.611

C1 is indistinguishable from a no-op at this n; it is not "wrong-way" and it is not a pass.

## 5. Blast radius — the other two treatments

| artifact | stored `mean_cf` | shipped reading | intended reading | stored − intended |
|---|---|---|---|---|
| `a3_only` | 15.950722 | 15.950722 ✔ | 15.950722 | +0.000000 |
| `d3_ctl_a3_b5` | 15.950722 | 15.950722 ✔ | 15.950722 | +0.000000 |
| `off` | 15.420568 | 15.420568 ✔ | 15.420568 | -0.000000 |
| `d3_c1` | 16.056233 | 16.056233 ✔ | 15.986995 | +0.069238 |
| `d3_c1c2` | 16.056233 | 16.056233 ✔ | 16.016485 | +0.039748 |
| `d3_c5` | 15.726602 | 15.726602 ✔ | 16.255823 | -0.529221 |

- `d3_c1c2` stores the *identical* `16.056233` although 18 of its cells differ from `d3_c1` by up to 6.133468 in. Under the inverted reading the two numbers are bit-identical (Δ = 0.00e+00) because every one of those 18 cells (18/18) is a control-scored cell, whose treatment value the inverted function discards. The cells' true effect shows only in the intended mean: `15.986995` vs `16.016485`, Δ +0.029489.
- `d3_c5` (C5) is the serious one: stored `15.726602` = `-0.224120` vs control, which is STATE.md's "**−0.224120, PASS**". Intended reading is `16.255823` = `+0.305102` — **the sign flips**. Its 9 new cells (mean `8.554766`) are what the inverted number was buying;
  on the 271 cells scored in both, the paired Δ is `+0.579995` ± 0.241636 sem, and it killed 17 cells (`no_crossing`) against 9 new — so C5 is a loss on every axis that E0 can measure.
  **C5's "−0.224120, PASS" is withdrawn: read correctly it is +0.305102, a loss.**

## 6. Fix

The call site is wrong, not the body. `summarize()` (line 85) calls `mean_cf(baked, base)` while the
body treats its **second** positional as the preferred column. One line, in `out/prebake_ab.py`
(outside this fire's write allowance — proposed, not applied):

```diff
 def summarize(baked: list, base: list) -> dict:
-    m, carried = mean_cf(baked, base)
+    m, carried = mean_cf(base, baked)
```

After it, `mean_cf`'s first parameter really is the base column, which is what its body assumes and
what its own sibling line (`vec = [v if v is not None else b for b, v in zip(base, baked)]`) already
does. Renaming the signature to `mean_cf(base, baked)` afterwards is hygiene, **not** a fix: renaming
the parameters while leaving the call site unchanged reproduces the bug exactly.

Verification of the fix is cheap and must gate any future A/B: re-run `a3_only` (mean_cf must stay
15.950722, it is the fixed point of both readings) and then `d3_c1`, whose mean_cf must come out
**15.986995**, not 16.056233. Corrected values for the three affected artifacts are in
`out/prebake/E0_corrected_aggregates.json`; no stored artifact was rewritten and `mean_cf` in the
ab JSONs still carries the old numbers.

**Gate consequence for §4.3:** `mean_cf` cannot be read as a gate until this line is fixed AND the
denominator is pinned to a stable cell set. E1 is a read-only geometry milestone and does not
depend on it; E3's A/B gate does.

