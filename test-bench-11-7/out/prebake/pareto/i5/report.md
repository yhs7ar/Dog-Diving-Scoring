# I5 / I15(a) — the five never-swept selectors, swept

*One fire, cached records only, no detect, no video. Corpus is a byte-identical copy of
`analyzed-clips/` for the 83 clips in `out/prebake/ab/e5_ctl.csv`
(`setup_corpus.py` → `corpus_manifest.json`: 249/249 files sha256-identical, `all_byte_identical: true`).*

Originals untouched this fire: `find analyzed-clips src configs planes out/prebake/ab -newermt "2026-11-25 18:20"`
returns nothing (the pre-existing dirty `analyzed-clips/` entries in `git status` carry 2026-11-23 mtimes).

## What was run

| script | reads | writes |
|---|---|---|
| `setup_corpus.py` | `analyzed-clips/<clip>/{detections,manifest,ground_truth}.json` × 83 | `corpus/` (249 files, sha256-verified) |
| `sweep.py` | `corpus/`, `src/test_bench/scoring/arc_2d.py::_select` | `results/sweep.json` (5 976 cells), `configs/*.json` (12 configs) |
| `fix_topkp.py` | `results/sweep.json` | 996 `top_kp_conf_n` cells recomputed through the literal `_select` path; `results/verify.json` |
| `analyze.py` | `results/sweep.json`, `out/prebake/ab/e5_ctl.csv` | `metrics.json` |

Grid: 6 selectors × 6 windows (`n_points` 4, 6, 8, 12, 20, `all`) × 83 clips, on two methods —
`traj_1_2` (the adopted route; the control's own method) and `arc_2d` (the literal instruction).

**Control reproduced exactly.** `analyze.py` cross-checked my `traj_1_2 · last_n` cells against
`out/prebake/ab/e5_ctl.csv:base_in`: 378/378 scored cells match to within 0.0 in
(`max_abs_diff 0.0`, 0 status mismatches; the other 120 rows are unscored in both). Control mean
M1 = **15.421 in** over 378 stable cells — the same number `E5_gate.md:13` quotes.

**The fast path is measured, not asserted.** `_flight_run`/`_ransac_inliers` depend on the points
only and `_select` applies the `n_points` cap as `sel[-cap:]` at the end, so one uncapped
`_select` + a tail slice reproduces the cell exactly. `verify.json` re-ran the literal
`run_suite` path on 3 clips × 12 selector/method combinations: **216 cells, max |diff| = 0.000e+00,
0 mismatches.** The exception was found and fixed by that same check: `top_kp_conf_n` takes the
top-k *by confidence* before the cap, so its window changes *which* points survive — those 996
cells were recomputed through `_select(pts, "top_kp_conf_n", n)` directly (the first attempt showed
8 mismatches up to 61.3 in, which is why they were redone).

## §4.2 — paired mean over stable cells, vs the `last_n` control (method `traj_1_2`)

| selector | stable cells | control → arm (in) | Δ | sd | CI95 analytic | clip bootstrap | P(Δ<0) |
|---|---|---|---|---|---|---|---|
| `all` | 378 | 15.421 → 15.421 | **+0.000** | 0.000 | [0.000, 0.000] | [0.000, 0.000] | — |
| `top_kp_conf_n` | 352 | 15.196 → 17.362 | **+2.166** | 16.319 | [+0.461, +3.871] | [+0.287, +4.425] | 0.007 |
| `flight_run_only` | 369 | 15.616 → 15.316 | **−0.301** | 3.089 | [−0.616, +0.015] | [−0.859, 0.000] | 0.951 |
| `flight_run_drop` | 378 | 15.421 → 15.127 | **−0.293** | 3.052 | [−0.601, +0.014] | [−0.823, 0.000] | 0.951 |
| `ransac_inliers` | 362 | 15.803 → 15.558 | **−0.246** | 5.187 | [−0.780, +0.289] | [−0.925, +0.329] | 0.780 |

Reference band, R5 (`E5_gate.md:13`): Δ −0.078 ± 0.320, bootstrap [−1.029, +1.111].

- **`all` is not a selector.** It equals `last_n` in **498/498 cells** (Δ = 0.000, exactly): with a
  numeric `n_points` the cap is applied after sorting-by-frame, so "all points, keep the last k" *is*
  `last_n`. The memo's "six selectors" are **five behaviours**; `all` only differs from `last_n` at
  `n_points="all"`, where both return everything.
- **`top_kp_conf_n` is the one selector outside R5's band — on the harmful side.** +2.17 in with a
  CI that excludes 0 on both the analytic and the bootstrap side; 26 cells die (`no_crossing` 23,
  `no_fit` 3), 60 new cells appear, and it costs `190401_camera0` its score (§4.4).
- **Every flight/ransac selector lands inside R5's band on the §4.2 mean.** None of them is a mean win:
  −0.29 ± 0.16 is the largest, and the analytic upper bound touches 0.

## §4.3 — cell death

| selector | dead cells | statuses | new cells | clips affected |
|---|---|---|---|---|
| `all` | 0 | — | 0 | — |
| `top_kp_conf_n` | 26 | `no_crossing` 23, `no_fit` 3 | 60 | 22 clips, ≤3 cells each |
| `flight_run_only` | 9 | `few_points` 6, `no_fit` 3 | 7 | `190401_camera0` (3), `190453_camera0` (6) |
| `flight_run_drop` | **0** | — | 10 | — |
| `ransac_inliers` | 16 | `no_crossing` 16 | 21 | `195014_camera0` (6), `194059_camera0` (4), `190401_camera0` (3), `195818_camera0` (2), `195919_camera0` (1) |

`flight_run_drop` is the only non-trivial selector with **zero** cell deaths — its fallback
(`_flight_run` returns all points when no run is fittable) is what buys that.

## §4.4 — score retention (clips whose control best-of-6 ≤ 5 in that lose their score)

| selector | lost | clips unscored | best-of-6 mean (M2) | clips ≤ 6 in |
|---|---|---|---|---|
| `last_n` (control) | 0 | 4 | 15.14 | 33/83 |
| `all` | 0 | 4 | 15.14 | 33/83 |
| `top_kp_conf_n` | **1** (`190401_camera0`) | 7 | 11.12 | 32/83 |
| `flight_run_only` | **1** (`190401_camera0`) | 6 | 14.67 | 33/83 |
| `flight_run_drop` | **0** | 4 | **14.43** | **34/83** |
| `ransac_inliers` | **1** (`195014_camera0`) | 4 | 17.16 | 29/83 |

`flight_run_drop` is the only selector that passes §4.4, passes §4.3, and moves the answer-key
metric the right way: **best-of-6 mean 15.14 → 14.43 in, clips ≤6 in 33 → 34**, with
**3 clips improving by >0.5 in and 0 worsening by >0.5** (79 paired clips): `195818_camera1`
47.67 → 7.91, `192235_camera0` 14.52 → 0.16, `192025_camera0` 1.59 → 0.29. Every other clip is
byte-identical. `ransac_inliers` is the opposite: worse on best-of-6 (17.16) and 6 fewer clips ≤6 in.
`top_kp_conf_n`'s best-of-6 mean of 11.12 is a selection artefact (it scatters cells across windows,
so best-of-6 cherry-picks) and comes with 7 unscored clips — it is not a good number.

## must-not-remove on the 96 pre-launch accepted rows

E5's run-up rule reproduced from the corpus (`sweep.py`, same rule as `e5_study.py:79-87`: launch =
first accepted row >8 px above the median y of the first five accepted rows; must-not-remove =
accepted rows before it): **96 rows over 20 clips** — the same 96 `E5_gate.md:8` cites.

- **Rows removed from the record: 0/96 for every selector.** Selection cannot delete a row; the
  corpus `detections.json` files are sha256-identical to `analyzed-clips/` (`corpus_manifest.json`).
  §4.1 risk is zero by construction, as the memo claims.
- Rows kept inside the *fit window* (the mechanism, not a removal): `flight_run_drop` retains
  0/96 at n=4, 0/96 at n=6, 7/96 at n=8, 24/96 at n=12, 69/96 at n=20, 89/96 at `all`;
  `ransac_inliers` 88/96 at `all`; `top_kp_conf_n` and `all`/`last_n` 96/96. The flight selectors
  drop pre-launch rows from the *fit* by design — that is the lever, and the record keeps them.

## Secondary — the same sweep on `arc_2d` (the literal instruction)

`arc_2d` pins the mirrored `traj_centerline_1.1` route and the terminal-point entry, so its absolute
error is the known mirrored-route number, not a scoring result: control mean **229.298 in** (vs 15.421
for `traj_1_2`). Its *selector deltas* carry the same sign as the primary sweep and are worth one line:
`flight_run_drop` **−9.315** [−17.556, −1.074] (0 cells died, bootstrap excludes 0),
`flight_run_only` **−2.609** [−4.837, −0.381], `ransac_inliers` +1.985 [−8.185, +12.156],
`top_kp_conf_n` **+352.7** [+2.7, +702.7]. So the flight-run family helps on a *broken route* too,
while `top_kp_conf_n` hurts on both — the ranking is route-independent even though the magnitudes are not.

## Verdict

**PARTIAL PASS — the axis is not closed, but only one selector is worth defaulting.**

- Gates: `flight_run_drop` **passes §4.3 (0 dead cells), §4.4 (0 lost), must-not-remove (0/96
  record-level)**, and **fails §4.2 as a mean win** (Δ −0.293, CI [−0.601, +0.014] touches 0).
- `top_kp_conf_n` is **killed**: +2.17 in on the mean, CI excludes 0, 1 clip loses its score, 7 unscored.
- `all` is deleted as a distinct selector: identical to `last_n` in 498/498 cells.
- `ransac_inliers` **fails §4.4 and §4.3** and is worse on best-of-6 (17.16 vs 15.14) — not a default.
- `flight_run_only` **fails §4.4** (loses `190401_camera0`, 9 dead cells); `flight_run_drop` dominates
  it on every gate, so `flight_run_only` is redundant.

The §4.2 mean is bounded by R5's band for every selector except the harmful one, so **selection is not
an accuracy lever on the mean** — but `flight_run_drop` is a *safe coverage win* on the answer-key
metric (best-of-6 15.14 → 14.43, ≤6 in 33 → 34, zero regressions), which is the same shape the memo
predicted ("free protection"). Recommended default: **`flight_run_drop` with `n_points="all"`**, since
that is the only rung where the run is not truncated (retains 89/96 run-up rows) and where the 3-clip
gain appears.

## Next step

No further bake for I5. Next fire (step 0): all three no-detect items are then DONE, so write
`out/prebake/pareto/COLAB-REDETECT.md` for X5/I15(c) and I15(d) and stop.
