# X4 — does the manual deselection change any score?

Run A `out\prebake\pareto\x4\corpus_a\results\2026-11-25T22-49-35.json` · run B `out\prebake\pareto\x4\corpus_b\results\2026-11-25T22-49-20.json` (both produced by `src/cli_run.py run-suite` this fire, scripts `out/prebake/pareto/x4/setup_corpus.py` + `analyze_x4.py`).

Corpora: 28 clips × 6 windows (`traj_1_2`, selection `last_n`, n_points 4/6/8/12/20/all), 175 rows flipped in A, B byte-identical copy of `analyzed-clips/<clip>/{detections,manifest,ground_truth}.json`.

Faithfulness: corpus B vs the standing reference run — 0 cell mismatch(es) of 168.

## Gate

| measure | value |
|---|---|
| clips paired (both variants scored) | 22 / 28 |
| median Δ (A − B) error vs gt_in | **0.23 in** |
| mean Δ | **4.46 in** |
| range of Δ | -71.87 … 99.42 in |
| clips \|Δ\| < 0.5 in | **5** |
| clips \|Δ\| ≥ 0.5 in | 17 |
| clips \|Δ\| > 2 in | **13** |
| clips worse with the rows re-admitted | 11 |
| clips better with the rows re-admitted | 7 |

Suite-wide mean error vs gt_in: B 16.457 in → A 27.707 in; pixel error B 19.93 px → A 45.16 px.

**Verdict: FAIL — manual deselection is load-bearing.** 6 or more clips move >2 in when the operator's removals are undone, so the manual workload changes the number; I15 is worth building.

Score loss (B scored, A unscored) — with the rows re-admitted every cell goes `ok` → `no_crossing`, so no entry is detected at all:

- `192056_camera1`: best 46.42 in (B) → no scorable cell in A
- `192148_camera1`: best 11.92 in (B) → no scorable cell in A
- `194148_camera1`: best 12.89 in (B) → no scorable cell in A
- `194647_camera1`: best 15.70 in (B) → no scorable cell in A

- `190832_camera1` gains a scorable cell in A only: best 86.14 in

Direction is not one-way: 11 of the 22 paired clips get worse with the rows re-admitted and 7 get better, so some operator removals were themselves harmful. The gate counts movement, not improvement.

Control integrity: corpus B is byte-identical to `analyzed-clips/` for all 84 files (0 sha mismatches); variant A changes exactly 175 rows, all of them only in `deselected`/`accepted` (0 rows changed beyond the flip).

## Per-clip best-of-6

| clip | B best (in) | A best (in) | Δ (in) | ok cells B→A |
|---|---|---|---|---|
| 192240_camera0 | 6.40 | 105.83 | 99.42 | 6→2 |
| 192056_camera0 | 9.89 | 75.11 | 65.22 | 4→4 |
| 192101_camera0 | 1.33 | 43.11 | 41.78 | 5→1 |
| 191952_camera0 | 1.55 | 32.28 | 30.73 | 5→5 |
| 192807_camera1 | 11.20 | 29.72 | 18.52 | 5→2 |
| 192557_camera0 | 15.66 | 20.76 | 5.09 | 6→6 |
| 195014_camera0 | 2.09 | 6.54 | 4.45 | 6→5 |
| 193413_camera0 | 7.16 | 10.77 | 3.61 | 6→6 |
| 194725_camera0 | 1.60 | 2.52 | 0.92 | 6→4 |
| 192148_camera0 | 0.01 | 0.54 | 0.53 | 4→5 |
| 191116_camera0 | 8.21 | 8.67 | 0.46 | 5→5 |
| 190321_camera0 | 33.88 | 33.88 | 0.00 | 1→1 |
| 191312_camera0 | 0.81 | 0.81 | 0.00 | 5→3 |
| 192503_camera0 | 0.58 | 0.58 | 0.00 | 6→6 |
| 194934_camera0 | 0.46 | 0.46 | 0.00 | 5→4 |
| 192503_camera1 | 7.76 | 7.13 | -0.63 | 1→6 |
| 190453_camera1 | 17.58 | 16.75 | -0.84 | 6→5 |
| 194059_camera0 | 5.99 | 3.08 | -2.91 | 6→1 |
| 195725_camera0 | 27.72 | 12.87 | -14.86 | 5→5 |
| 195501_camera0 | 22.79 | 7.53 | -15.26 | 6→6 |
| 192953_camera0 | 81.66 | 15.49 | -66.17 | 6→5 |
| 190832_camera0 | 97.52 | 25.65 | -71.87 | 1→2 |
| 190832_camera1 | — | 86.14 | — | 0→1 |
| 192056_camera1 | 46.42 | — | — | 4→0 |
| 192148_camera1 | 11.92 | — | — | 5→0 |
| 194148_camera1 | 12.89 | — | — | 6→0 |
| 194647_camera1 | 15.70 | — | — | 3→0 |
| 200306_camera0 | — | — | — | 0→0 |

## Status changes

- `190453_camera1`: ok cells 6 → 5, best 17.58 → 16.75 in
- `190832_camera0`: ok cells 1 → 2, best 97.52 → 25.65 in
- `190832_camera1`: ok cells 0 → 1, best — → 86.14 in
- `191312_camera0`: ok cells 5 → 3, best 0.81 → 0.81 in
- `192056_camera1`: ok cells 4 → 0, best 46.42 → — in
- `192101_camera0`: ok cells 5 → 1, best 1.33 → 43.11 in
- `192148_camera0`: ok cells 4 → 5, best 0.01 → 0.54 in
- `192148_camera1`: ok cells 5 → 0, best 11.92 → — in
- `192240_camera0`: ok cells 6 → 2, best 6.40 → 105.83 in
- `192503_camera1`: ok cells 1 → 6, best 7.76 → 7.13 in
- `192807_camera1`: ok cells 5 → 2, best 11.20 → 29.72 in
- `192953_camera0`: ok cells 6 → 5, best 81.66 → 15.49 in
- `194059_camera0`: ok cells 6 → 1, best 5.99 → 3.08 in
- `194148_camera1`: ok cells 6 → 0, best 12.89 → — in
- `194647_camera1`: ok cells 3 → 0, best 15.70 → — in
- `194725_camera0`: ok cells 6 → 4, best 1.60 → 2.52 in
- `194934_camera0`: ok cells 5 → 4, best 0.46 → 0.46 in
- `195014_camera0`: ok cells 6 → 5, best 2.09 → 6.54 in

- newly scored in A (no scorable window in B): 190832_camera1
- newly unscored in A: 192056_camera1, 192148_camera1, 194148_camera1, 194647_camera1
- unscored in both: 200306_camera0

## Independent verification (parent session, 2026-11-25 17:55)

Re-derived from the two results JSONs by a separate process, not by this fire's script:

- paired 22, median Δ **+0.23**, mean Δ **+4.46**, min −71.87, max +99.42 — matches line for line;
- clips \|Δ\| > 2 in **13**, \|Δ\| < 0.5 in **5**, worse **11**, better **7** — matches;
- the same four clips lose their score and `190832_camera1` is the same single gain;
- control: `corpus_b/*/detections.json` vs `analyzed-clips/` **0 sha mismatches / 28**;
  `corpus_a` differs in **exactly 175 rows across 28 clips**, none beyond the
  `deselected`/`accepted` flip;
- control vs the published baseline `out/prebake/ab/e5_ctl.csv`: **0 mismatches / 168 cells**.

Verdict stands: manual deselection is load-bearing.

**One defect to fix before this metrics block is quoted anywhere:** `metrics.json`
reports `overall_a.judge_error_in` = 16.632733511475756, bit-identical to
`overall_b.judge_error_in`, while `score_error_in` moves 16.457 → 27.707 and
`accuracy_pct` moves 91.23 → 83.56. An A-side judge error cannot be unchanged when the
distances changed, so that field was carried rather than recomputed for variant A.
It does not touch the gate (which reads `score_error_in` / `gt_in`), but it must not be
cited. The other A-side overall fields did recompute.
