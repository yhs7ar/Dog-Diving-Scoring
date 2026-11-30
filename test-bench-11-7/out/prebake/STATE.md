# PREBAKE STATE — autoresume anchor for the 15-minute plan runner

Machine-readable position for `PROMPT-execute-autodeselection.md`. A scheduled run reads this
first, does the next step, and rewrites "Current position" before it exits. Human notes live in
`ROADMAP-v2.progress.md`; this file is the runner's own bookmark.

## Current position

**OPERATOR DECISION RECEIVED 2026-11-25T16:15Z — (a) close (C) as authored as NIL, (b) authorize a
new keep-gate C5: the anchor pair is the *first surviving accepted detection* → the *operator's
ground-truth landing pixel*. C5 is built, tested and MEASURED on train: `mean_cf` **15.726602** vs
control 15.950722 (**−0.224120, PASS = strictly down**, better than C1's +0.105511), `kept_new`
**38** vs the 45 recall bar (**FAIL**), median 9.889783 vs 9.752940 (**+0.136843 — worse**),
`anomaly` 0, `lost_score_with_base_best_le_5` 0. C5 ships **OFF**; D4 still has no positive config,
and its median clause would fail on this evidence even if recall had cleared.**

- **D3b (C5) — what changed:** `deselection/features.py` gains `ClipContext.gt_point`,
  `_anchor_line()` and feature columns `d_anchor_px` / `dt_anchor` / `anchor_dx_px` (F9b);
  `deselection/rules.py` gains `RULE_SENTENCES["C5"]`, `DEFAULT_C["C5"] {d_px 20, min_dx_px 12}`,
  `c5()` in `C_RULES` and the `c_decision` order; `deselection/apply.py` gains `_gt_point()`
  (reads `ground_truth.json`, **nulls ⇒ no anchor**, never 0,0) threaded into both `build_context`
  calls and `NEW_ROW_RULES`; new `out/prebake/configs/d3_c5.json` (`A3+B5+C5`, `new_evidence=raw`);
  two tests (`test_c5_keeps_only_on_the_anchor_pair_and_its_x_guard`,
  `test_anchor_line_interpolates_first_point_to_ground_truth`) — **23 passed**. Artifacts:
  `out/prebake/ab/d3_c5.json` / `.csv`. Anchor = first *surviving* accepted point (same guard C1
  uses), so a rejected row cannot become an anchor; straight-line interpolation between the two
  anchors in frame time, frames outside `[first, GT]` abstain.
- **D3b gate (declared before measuring, mirroring D3):** mean_cf strictly down — **PASS
  (−0.224120)**; kept_new ≥45 — **FAIL (38)**; `anomaly` — **PASS (0)**; no cell whose baseline
  best ≤5 in loses its score — **PASS (0)**; holdout — untouched. Rejections: B5 451, C4 155 of
  644 candidates. Median moved the wrong way (+0.136843), which is the D4-median clause's problem
  even if recall is waived. **Revert:** drop `"C5"` from the config's `rules` (rule is inert when
  not named) or `--rules "A3,B5"`; nothing outside `out/prebake/ab/` was written.
- **D3c (exit corridor) — MEASURED NEGATIVE as the operator specified it (trajectory intersects
  the region), nothing implemented.** Corridor **x 750–850, y 100–300** camera0 native px
  (58 clips share setup `camera0_11-7`). `out/exit_region_arc.py` evaluates each clip's scored
  parabola (`fit.coeffs`, n=4 run, flip-aware) over the corridor's x-range:
  **arc intersects — 17 clips, mean|err| 18.137 in; arc misses — 9 clips, mean|err| 12.349 in**
  (within 5 in: 29.4% vs 66.7%). The three worst camera0 clips **pass** the test with 0 px
  clearance (`190832` 97.52 in, `192953` 81.66 in) while the corpus' best (`190401` 0.11 in) also
  passes — the test cannot separate them. Widening x1 to 870 changes no clip's verdict.
  Point form (arc's y at x=800 inside [100,300]): 14 clips mean|err| 14.204 vs 12 clips 18.385 —
  same wrong direction. Cause: a parabola is unbounded and the box is 100×200 px, so a steep arc
  sweeps through it (17/26) regardless of whether the flight was real. The corridor's *detections*
  (rejected on principle by the operator) were the version with signal: 4.664 vs 23.068 in.
  Revert: nothing to revert — probe scripts only, no rule, no config, no write to any clip.
- **Next milestone:** **D3 — MEASURED, GATE FAILED** on its first clause (train `mean_cf` strictly
  down). The (C) keep-gate is built, wired, tested and measured on the 58-clip train split; it
  **adds 55 kept points and makes the score worse**. Nothing in `analyzed-clips/` was written;
  every run was on copies under `out/prebake/ab/<config_id>/work/`.
- **D3 numbers (train 58 clips, 348 cells, `traj_1_2`/`last_n`, 6 n_points):**

  | config | mean_cf | median_cf | max_cf | n_scored | kept_new | clips |
  |---|---|---|---|---|---|---|
  | control `A3+B5`, no new evidence | 15.950722 | 9.752940 | 81.655906 | 288 | 0 | 0 (0 files changed) |
  | `C1` (20 px, bracket gap ≤8, bracket dx ≥12 px) | **16.056233** | 9.884629 | 81.655906 | 289 | **55** | 27 of 58 |
  | `C1+C2` (C2 at 5 px) | 16.056233 | **10.681283** | 81.655906 | 288 | 61 | 28 |

  Gate clauses: **mean strictly down — FAIL (+0.105511)**; kept-new ≥45 — **PASS (55)**;
  `anomaly` guard — **PASS (0 fires)**; C2 adoption (≥10 extra keeps *and* positive) — **NOT
  ADOPTED (only +6 keeps, mean unchanged, median worse)**; five M5 camera1 wins — only
  `200306_camera1` is in this split and it is **unchanged** (17.967 at every n); `193413_camera1`
  is **holdout**, so it is untouched by design and by contract.
- **Why it is symmetric junk, not a threshold:** of the 122 cells the kept clips move, 66 improve
  (mean −2.024 in) and 56 regress (mean +2.025 in). Candidates that pass C1 are as often splash or
  pool edge as dog — the same failure the M5 box-conf re-detect measured (+8.2 in), now at 20 px
  instead of a raw conf floor. Rejections: B5 451, C4 138 of 644 candidates.
- **3 cells lost their score** (`191551_camera1` n=4 30.474; `191808_camera1` n=8 19.720;
  `192557_camera0` n=4 15.664 — all `no_crossing`) and 4 gained one; none had a baseline best
  ≤5 in, so §7.1's automatic-fail clause does not fire. The harness reports their `rule` as
  `none` because no *old* row was rejected — the emptying cause is the new rows moving the final
  fit, not a rule; recorded as such rather than papered over.
- **Revert (already demonstrated):** `new_evidence = None` ⇒ union collapses to old rows ⇒
  `A3+B5` re-scored **sha-identical** (0 of 58 `detections.json` changed, mean_cf 15.950722). No
  restore of `analyzed-clips/` is needed; the (C) code stays behind the default-off
  `new_evidence` flag.
- **Contract checks this increment:** 116/116 `detections.json` sha unchanged; `out/deselected_audit.csv`
  sha unchanged (`65845c3ff0f0e8a8…`); feature dump reproduces 1,999 rows (1,227 + 772) with the
  new `bracket_dx_px` column; `pytest src/tests/test_bench_deselection.py` 21 passed, including
  three new (C)/fill-precedence tests and the no-clip-id scan.
- **OPEN HUMAN DECISION — do not proceed past this without it:** (C) as written is a **measured
  negative on train**, so D4 (83-suite + holdout) has no positive configuration to carry. The
  choices are (a) close (C) like M5/M6 and record the plan's payload as nil — A3 is
  scoring-inert, B1's gate failed, B5.new touches only rows that are not attached, so the whole
  plan's remaining measurable effect is zero — or (b) authorize a *different* C1 sentence (the
  measured failure says proximity-to-the-old-flight cannot separate splash from dog; a
  run/coherence-based candidate test would be a new hypothesis with its own gate). The runner
  will not pick, and will not retune 20 px or quietly move a rule from C2 into C1.
- **D4 is unreachable on the plan's own gate regardless of the choice:** with (B) off and (C) closed,
  the only surviving config is the no-op `A3+B5`, whose `mean_cf` is exactly the baseline
  **15.420568**, and D4's threshold is **≤ 15.41** — it fails by **+0.010568** before any rule
  fires. So neither (a) nor (b) can pass D4 as written; (a) closes the plan as nil (documented
  negative, module ships off) and (b) is a new hypothesis whose gate would have to be its own.
- **Detail:** see "Plan of record" below.

## Plan of record (do not redesign)

Spec: `PLAN-autodeselection.md` §6 (milestones) + §8 (tests) + §9 (files).
Runner rules: `PROMPT-execute-autodeselection.md`.

| milestone | state | gate |
|---|---|---|
| D0 freeze/backup/clone | **DONE 2026-11-25T03:47Z** | passed: copies reproduce baseline exactly |
| D1 features + A study | **DONE 2026-11-25T04:39Z** | passed: 1,999 rows ✔, audit CSV sha unchanged ✔, `detections.json` sha unchanged ✔ (116 dirs), A3 only rule ≥99% precision (1.0000, 19 manual fires); A1 0.8007 / A2 0.6781 / A4 1 fire ⇒ dropped as measured-rejected |
| D2 B rules (train 58) | **FAILED 2026-11-25T05:02Z** | accepted removed 66/765 = 8.63% (gate ≤2%), phase recall 52/97 = 53.61% (gate ≥60%), B1 camera0-only ⇒ (B) off; train `mean_cf` not measured (no harness yet) |
| D3 C keep-gate (train) | **FAILED 2026-11-25T05:55Z** | gate "train `mean_cf` strictly down": **+0.105511** (16.056233 vs control 15.950722) ⇒ FAIL; kept-new 55 ≥ 45 PASS; `anomaly` 0 fires PASS; **C2 not adopted** (+6 keeps < 10, mean unchanged, median 9.885 → 10.681) |
| D4 full A+B+C (suite + holdout once) | blocked on the (C) decision; no-op config cannot pass (needs ≥0.010568 gain) | `mean_cf` ≤15.41, median ≤9.879, max ≤107.3, acc ≥90.83%, px ≤18.95; no ≤5 in clip loses its score; 17 no-raw clips byte-identical |
| D5 pipeline integration (flag default OFF) | not started | flag off ⇒ byte-identical on 83; flag on ⇒ reproduces D4; restore round-trips pass |
| D6 second clean-copy run + docs | not started | §4 holds again; shipping default-on is **asked**, never assumed |

## D0 facts (verified, reuse — do not re-derive)

- Run id `2026-11-25T03-47-16Z`; copies at `out/prebake/copies/2026-11-25T03-47-16Z/` (83 clips ×
  5 files = 415 files, sha recorded in `_sha256.json`); driver `out/prebake_d0.py`;
  run summary `out/prebake/runs/2026-11-25T03-47-16Z.json`.
- Copy re-score `traj_1_2 / last_n` × 6 n_points: **498 cells, 378 scored, 120 unscored**,
  mean **15.420568**, median **9.8795**, max **97.5231**, acc **90.827%**, px **18.949**;
  cell-for-cell identical to `analyzed-clips/results/2026-11-24T22-16-06.json`
  (restricted sha `2dd907066c0448d7e1ba…`).
- **Full 6-config suite on copies = 13.1 s.** Budget every A/B accordingly.
- `analyzed-clips/` holds **117 dirs, 116 with `detections.json`** (the 117th has none) — the D1
  gate's "117 dirs" is measured as 116 files, all sha-unchanged on 2026-11-25. Suite scope for
  features = the 83 clip dirs under `out/prebake/copies/<run_id>/` (that set gives exactly
  1,227 old rows + 772 raw-only = 1,999); the other 33 dirs carry 168 extra old rows.
- Backup: `G:\...\Izzy\manual-work-backups\2026-11-24_22-45-15` (116 clips / 348 files).
- Baseline reference also verified: 1,227 detected / 1,052 accepted / 175 manual deselections;
  raw re-detect (66 clips, `G:\...\redetect_staging\out\*.raw.json`) = 1,493 rows, 721/721 old
  rows identical, 772 raw-only, 69/69 manual deselections reappear; audit causes
  131/48/30/21/11, cameras 211 c0 / 30 c1; holdout split `out/holdout_split.json` (58 train / 21).

## Run log (append one line per scheduled run)

- 2026-11-25T03:47Z — D0 executed by hand: backup OK, 83 clips copied, baseline reproduced exactly.
- 2026-11-25T04:2xZ — D1 step 1 (features): wrote `deselection/{__init__,geometry,runs,features}.py`
  + `out/prebake_features.py` + `out/prebake_d1_gate.py`; `out/audit_deselection.py` now imports
  `runs.py`. Measured: **1,999 rows = 1,227 old + 772 raw-only over 83 clips** (matches gate);
  83/83 plane docs resolved, 71/83 reference fits, 66 clips with raw; audit CSV sha
  `65845c3ff0f0e8a8…` **unchanged** (causes 131/48/30/21/11, 211 c0 / 30 c1 reproduced);
  all 116 `detections.json` sha **unchanged** (pre-run snapshot `out/prebake/_det_sha_before.json`);
  geometry round-trip worst **0.000 px** (limit 0.5). F9 reproduces the plan's independent C1
  measurement: raw-only bracketed **93/772**, kept at 20 px **78** (84% within 20 px), manual
  deselections bracketed 11/175 with **1** wrongly kept. Artifacts: `out/prebake/features/*.csv`
  (83 clip CSVs + index). Feature dump wall clock 0.4 s (19 s cold).
  **D1 gate not yet complete:** A1–A4 precision on accepted rows still to measure.
- 2026-11-25T04:39Z — D1 step 2 (A study) **DONE → gate PASS**. Added `run_x_span_ft` (world-X
  span of the run, F7; A3 is stated in feet, pixel spans are camera-dependent) and re-ran the
  dump: **1,999 rows unchanged** (1,227 + 772), 83/83 planes, 71/83 refs, audit sha
  `65845c3ff0f0e8a8…` unchanged, 116/116 `detections.json` sha unchanged, geometry round-trip
  0.000 px, C1 cross-check still 93 bracketed / 78 kept / 1 wrong keep. Wrote
  `deselection/rules.py` (A1–A4, `shipping_ids()`), `out/prebake_signature.py`, and
  `src/tests/test_bench_deselection.py` (9 passed). A-rule precision on the 1,052 accepted rows
  (175 manual / 772 raw-only in the same table, `out/prebake/signature.json`):
  **A3 1.0000** (0 accepted, 19 manual on both cameras, 6 raw-only) → **ships**;
  **A1 0.8007** (116 accepted on 52 clips; 110 of them project x_ft < −2 ft, i.e. homography
  blow-ups, not a dock signature) → dropped; **A2 0.6781** (47 accepted, 37 with `edge_px` < 0,
  keypoint just outside the frame) → dropped; **A4 1 fire total** → dropped.
  LOCO precision ranges: A1 0.8818–0.9029, A2 0.9521–0.9649, A3 1.0000–1.0000. Union of A rules
  touches 80/175 manual deselections. Caveat recorded: A3's 19 manual fires come from 2 clips
  (`190832_camera0`, `194647_camera1`) — its recall estimate is effectively n=2 clips, and D2
  must show its contribution; the separation itself is not a missing-data artifact (989/1,052
  accepted rows carry `run_x_span_ft`, and 0 of them meet the condition at run_n ≥ 1).
  Artifacts: `out/prebake_manual_signature.csv` (175 rows), `out/prebake/signature.json`,
  `out/prebake/signature.md`.
- 2026-11-25T05:02Z — D2 **FAILED**. Built `deselection/reference.py` (ref0/ref1/ref2, three-fit
  budget, absence on <6 points or x-span < 10 px), `rules.B1–B4` + `rules.collapse_candidates`
  (B5.new, candidate-side), added `run_radius_px` (F7) to the dump, `out/prebake_b_study.py`.
  Dump re-verified: **1,999 rows unchanged** (1,227 + 772), 83/83 planes, 71/83 refs, audit CSV
  sha `65845c3ff0f0e8a8…` unchanged, all **116/116** `detections.json` sha unchanged.
  Train (58 clips, 765 accepted, 126 manual, 97 phase): **accepted removed 66/765 = 8.63%**
  (gate ≤2%) — **manual phase recall 52/97 = 53.61%** (gate ≥60%). Per rule: B1 66 acc / 52 phase
  (118 fires, **all camera0**), B2 0 acc / 0 phase (2 firing rows are near_path/noise), B3 0/0,
  B4 abstain only. B5.new on train: 644 candidates → 172 blobs → 24 collapsed, 451 rows rejected,
  **0 accepted touched**; all 83: 772 → 239 blobs → 31 collapsed, 504 rejected (plan anchor
  518/41 measured with a different blob rule — reported, not matched).
  Cause split on train: legit_stationary 52/68, legit_motion 0/29, near_path 3/14, noise 1/15.
  Diagnosis (read-only): every B1 accepted hit is `phase=in`, `region=water`, `motion=stationary`
  — in-water hold points the technician keeps about as often as removes, so the stationary-run
  radius cannot separate the class. `SHIPPING_B` = B1–B4 off, B5 on; **nothing baked**, no
  `analyzed-clips/` write, `analyzed-clips` untouched. 18 tests pass
  (`src/tests/test_bench_deselection.py`, +9 for B/reference).
  Artifacts: `out/prebake/b_study.json` (train), `out/prebake/b_study_all.json` (83 clips).
- 2026-11-25T05:2xZ — D3 **increment 0: A/B harness built and validated** (no rule written, no
  bake outside `out/prebake/`). New `deselection/apply.py` (`PrebakeConfig`, `decide_row`,
  `prebake_clip` pure, `write_prebake` with the precedence assertions, `restore_clip`,
  `prebake_suite`/`bake_suite`), new `out/prebake_ab.py` (bake → score → carry-forward aggregates
  §7.1, integrity gates, `out/prebake/ab/<config_id>.{json,csv}`, configs under
  `out/prebake/configs/`). **No-op lock:** config `off` on all 83 clips reproduces D0 exactly —
  498 cells, 378 scored, `mean_cf` **15.420568**, median **9.879474**, max **97.523142**,
  px **18.948514**, 120 unscored, **0** changed files (byte-identical). Write path exercised with
  B1 on one clip: 61 rejections + `auto` blocks, human rows deep-equal, no `deselected` key added,
  restore round-trips to base sha. **A3 is scoring-inert:** 19 fires over 83 clips, all 19 on
  `deselected:true` rows (0 accepted, 0 already-false), 0 fires on the 58 train clips; `a3_only`
  on train = `mean_cf` 15.950722, 288 scored, 0 changed files, Δ 0.000000 vs baseline.
  Cost, measured: **32 s per 83-clip config, 25 s per 58-clip config** (bake + features + score;
  the plan's 13 s is score-only — budget accordingly).
  Artifacts: `out/prebake/ab/off.json`, `out/prebake/ab/a3_only.json`, `out/prebake/ab/a3_fires_by_clip.json`.
- 2026-11-25T06:15Z — D3 gate re-verified read-only, no new rule and no write: control `A3+B5`
  **15.950722 / 288 scored / median 9.752940**, `C1` **16.056233 / 289 / 9.884629 (+0.105511)**,
  `C1+C2` 16.056233 / 288 / 10.681283 — reproduces the recorded FAIL exactly; **116/116
  `detections.json` sha unchanged** vs the D1 snapshot. STATE marked **BLOCKED** pending the (C)
  decision (close as nil vs a different C1 sentence). Artifacts: `out/prebake/ab/d3_*.json`.
- 2026-11-25T07:55Z — **BLOCKED, documentation-only increment** (no operator decision found in the
  repo). Closed the one documentation gap a FAIL creates: **D2's measured negative was never in
  `ROADMAP-v2.progress.md`** (only in this file) — appended the D2 FAILED entry there in the D3/M5
  form, numbers **re-verified** against `out/prebake/b_study.json` / `b_study_all.json`, not
  copied: accepted removed **66/765 = 8.63%** (gate ≤2%), manual phase recall **52/97 = 53.61%**
  (gate ≥60%), B1 118 fires **all camera0**, B2/B3 0 accepted, B4 abstain-only, B5.new 644 → 172
  clusters → 24 collapsed / 451 rejected / 0 accepted touched (all 83: 772 → 239 → 31 / 504 / 0).
  No rule written, no threshold retuned, no `mean_cf` run, no `analyzed-clips/` write. Re-verified
  before exit: **116/116 `detections.json` sha unchanged**, `out/deselected_audit.csv` sha
  `65845c3f…` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed**. Still
  **BLOCKED** on the (C) decision (a) close as nil / (b) a different C1 sentence with its own gate.
- 2026-11-25T08:57Z — **BLOCKED, documentation-only increment.** No operator decision in the repo
  (grep for authorize/decision/nil: only the three prebake docs, nothing new). Re-verified the
  contract read-only: **116/116 `detections.json` sha unchanged** vs `_det_sha_before.json`,
  `out/deselected_audit.csv` sha `65845c3ff0f0e8a8` unchanged, `pytest
  src/tests/test_bench_deselection.py` **21 passed**. Added one measured implication to Current
  position: D4's gate `mean_cf ≤ 15.41` is **unreachable by the no-op config itself** (baseline
  15.420568, +0.010568), so no (C) outcome can pass D4 as written. No rule written, no threshold
  retuned, no `mean_cf` run, no `analyzed-clips/` write.
- 2026-11-25T09:14Z — **BLOCKED, state-file correction only.** Still no operator decision in the repo
  (newest `.md` is `ROADMAP-v2.progress.md` at 02:52 local, pre-D3). Fixed the one contradiction left
  in this bookmark: the plan-of-record table still said **D3 "not started"** while Current position
  said D3 FAILED — row corrected to **FAILED 2026-11-25T05:55Z** with its gate numbers (+0.105511
  mean, kept-new 55, C2 not adopted), and the D4 row annotated "no-op config cannot pass (needs
  ≥0.010568 gain)". Contract re-verified read-only: **116/116 `detections.json` sha unchanged** vs
  `_det_sha_before.json`, `out/deselected_audit.csv` sha `65845c3ff0f0e8a8` unchanged, `pytest
  src/tests/test_bench_deselection.py` **21 passed**. No rule written, no threshold retuned, no
  `mean_cf` run, no `analyzed-clips/` write. Awaiting the (C) decision.
- 2026-11-25T09:47Z — **BLOCKED, verification-only increment.** No operator decision in the repo (newest doc still `ROADMAP-v2.progress.md` 02:52 local, pre-D3). Contract re-verified read-only: **116/116 `detections.json` sha unchanged** vs `_det_sha_before.json`, `out/deselected_audit.csv` sha `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed**. No rule written, no threshold retuned, no `mean_cf` run, no `analyzed-clips/` write. Same question outstanding: (a) close (C) as nil or (b) authorize a different C1 sentence.
- 2026-11-25T10:03Z — **BLOCKED, verification-only (5th consecutive identical run since 07:55Z).** No operator decision in the repo: no `.md` newer than `ROADMAP-v2.progress.md` (02:52 local), only STATE.md/that file even mention nil/authorize, and both hits pre-date the block. Contract re-verified read-only and unchanged: **116/116 `detections.json` sha match** `_det_sha_before.json` (0 mismatch), `out/deselected_audit.csv` sha `65845c3ff0f0e8a8`, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.55 s). Nothing written outside this file. **Nothing further can be advanced at this position** — D4's gate is unreachable by the no-op config (+0.010568), so both (a) and (b) route through the operator. Subsequent 15-min runs will re-verify the contract only and will not restate the numbers unless something changes.
- 2026-11-25T10:19Z — **BLOCKED, verification-only (6th consecutive since 07:55Z).** No operator decision
  in the repo (newest `.md` still `ROADMAP-v2.progress.md` 02:52 local, pre-D3; no file newer than the
  last run). Contract re-verified read-only: **116/116 `detections.json` sha match**
  `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv` sha `65845c3ff0f0e8a8`,
  `pytest src/tests/test_bench_deselection.py` **21 passed** (8.43 s). Confirmed the D3 FAILED entry is
  already in `ROADMAP-v2.progress.md` (§D3, line 256) — no documentation gap left to close, so this run
  wrote nothing but this line. **Nothing further can be advanced** — both remaining options
  ((a) close (C) as nil, (b) a different C1 sentence with its own gate) are the operator's.
- 2026-11-25T10:35Z — **BLOCKED, verification-only (7th consecutive since 07:55Z).** No operator
  decision: newest `.md` is still `ROADMAP-v2.progress.md` (02:52 local, pre-D3) and **no repo file
  at all** is newer than this bookmark. Contract re-verified read-only: **116/116 `detections.json`
  sha match** `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv` sha
  `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.26 s).
  Nothing written outside this file. Same outstanding question: (a) close (C) as nil or (b)
  authorize a different C1 sentence with its own gate.
- 2026-11-25T10:51Z — **BLOCKED, verification-only (8th consecutive since 07:55Z).** No operator
  decision: **no repo file at all** (any `.md`/`.json`/`.py`, excl. `.git`/`.venv`/copies) has an
  mtime after 10:35Z; newest doc is still `ROADMAP-v2.progress.md` 02:52 local (pre-D3), and the
  only decision-language hits are STATE.md and that file, both pre-dating the block. Contract
  re-verified read-only: **116/116 `detections.json` sha match** `_det_sha_before.json`
  (0 mismatch, 0 missing), `out/deselected_audit.csv` sha `65845c3ff0f0e8a8` unchanged,
  `pytest src/tests/test_bench_deselection.py` **21 passed** (8.63 s). Nothing written outside
  this file; no rule, no threshold, no `mean_cf` run, no `analyzed-clips/` write. Subsequent runs
  will stay silent unless a decision lands or a contract check changes.
- 2026-11-25T11:55Z — **BLOCKED, verification-only (9th consecutive since 07:55Z).** No repo file
  newer than 10:45Z; no operator decision. Contract re-verified read-only: **116/116
  `detections.json` sha match** `_det_sha_before.json`, `out/deselected_audit.csv` sha
  `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.71 s).
  Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a
  different C1 sentence with its own gate.
- 2026-11-25T12:27Z — **BLOCKED, verification-only (10th consecutive since 07:55Z).** No repo file
  (`.md`/`.json`/`.py`) newer than 10:40 local; no operator decision. Contract re-verified
  read-only: **116/116 `detections.json` sha match** `_det_sha_before.json` (0 bad, 0 missing),
  `out/deselected_audit.csv` sha `65845c3ff0f0e8a8` unchanged, `pytest
  src/tests/test_bench_deselection.py` **21 passed** (8.52 s). Nothing written outside this file.
  No rule, no threshold, no `mean_cf` run, no `analyzed-clips/` write. Runs stay silent until the
  (C) decision lands or a contract check changes.
- 2026-11-25T13:31Z — **BLOCKED, verification-only (11th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`, excl. copies/analyzed-clips) newer than 10:40 local; no operator
  decision. Contract re-verified read-only: **116/116 `detections.json` sha match**
  `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv` sha `65845c3ff0f0e8a8`,
  `pytest src/tests/test_bench_deselection.py` **21 passed** (8.53 s). Nothing written outside this
  file. Question unchanged: (a) close (C) as nil or (b) authorize a different C1 sentence.
- 2026-11-25T13:48Z — **BLOCKED, verification-only (12th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`, excl. copies/analyzed-clips) newer than 10:45 local; no operator decision.
  Contract re-verified read-only: **116/116 `detections.json` sha match** `_det_sha_before.json`
  (0 bad, 0 missing), `out/deselected_audit.csv` sha `65845c3ff0f0e8a8` unchanged, `pytest
  src/tests/test_bench_deselection.py` **21 passed** (8.13 s). Nothing written outside this file;
  no rule, no threshold, no `mean_cf` run, no `analyzed-clips/` write. Question unchanged:
  (a) close (C) as nil or (b) authorize a different C1 sentence.
- 2026-11-25T14:04Z — **BLOCKED, verification-only (13th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`, excl. copies/analyzed-clips) newer than 08:48 local (= this bookmark's
  own last write); no operator decision. Contract re-verified read-only: **116/116 `detections.json`
  sha match** `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv` sha
  `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.55 s).
  Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a
  different C1 sentence.
- 2026-11-25T14:20Z — **BLOCKED, verification-only (14th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`, excl. copies/analyzed-clips) newer than 09:04 local (= this bookmark's
  own last write); no operator decision. Contract re-verified read-only: **116/116 `detections.json`
  sha match** `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv` sha
  `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.49 s).
  Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a
  different C1 sentence.
- 2026-11-25T14:36Z — **BLOCKED, verification-only (15th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`/`.csv`, excl. copies/analyzed-clips) newer than 09:04 local (= this
  bookmark's own last two writes); no operator decision. Contract re-verified read-only: **116/116
  `detections.json` sha match** `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv`
  sha `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.27 s).
  Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a
  different C1 sentence.
- 2026-11-25T14:52Z — **BLOCKED, verification-only (16th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`/`.csv`, excl. copies/analyzed-clips) newer than 09:36 local (= this
  bookmark's own last write); no operator decision. Contract re-verified read-only: **116/116
  `detections.json` sha match** `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv`
  sha `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.27 s).
  Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a
  different C1 sentence.
- 2026-11-25T15:08Z — **BLOCKED, verification-only (17th consecutive since 07:55Z), silent.** No repo
  file (`.md`/`.json`/`.py`/`.csv`, excl. copies/analyzed-clips) newer than 09:52 local (= this
  bookmark's own last write); no operator decision. Contract re-verified read-only: **116/116
  `detections.json` sha match** `_det_sha_before.json` (0 bad, 0 missing), `out/deselected_audit.csv`
  sha `65845c3ff0f0e8a8` unchanged, `pytest src/tests/test_bench_deselection.py` **21 passed** (8.12 s).
  Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a
  different C1 sentence.
- 2026-11-25T15:24Z — **BLOCKED, verification-only (18th consecutive since 07:55Z), silent.** No repo file (.md/.json/.py/.csv, excl. copies/analyzed-clips) newer than this bookmark (15:08Z); no operator decision. Contract re-verified read-only: **116/116 detections.json sha match** _det_sha_before.json (0 bad, 0 missing), out/deselected_audit.csv sha 65845c3ff0f0e8a8 unchanged, pytest src/tests/test_bench_deselection.py **21 passed** (8.50 s). Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a different C1 sentence.
- 2026-11-25T15:40Z — **BLOCKED, verification-only (19th consecutive since 07:55Z), silent.** No repo file (.md/.json/.py/.csv, excl. copies/analyzed-clips) newer than this bookmark (15:25Z); no operator decision. Contract re-verified read-only: **116/116 detections.json sha match** _det_sha_before.json (0 bad, 0 missing), out/deselected_audit.csv sha 65845c3ff0f0e8a8 unchanged, pytest src/tests/test_bench_deselection.py **21 passed** (8.43 s). Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a different C1 sentence.
- 2026-11-25T16:20Z — **DECISION APPLIED, one increment: D3b (C5) built + measured on train.**
  Operator said: (a) close (C) as authored as nil, (b) extend the proximity rule to the trajectory
  from the first accepted detection to the operator's ground-truth landing. Files: features.py
  (gt_point, _anchor_line, F9b), rules.py (C5 + DEFAULT_C + C_RULES), apply.py (_gt_point, threading,
  NEW_ROW_RULES), configs/d3_c5.json, 2 tests. Numbers (train 58 clips / 348 cells): mean_cf
  15.726602 vs control 15.950722 (**−0.224120, PASS**), kept_new **38 (FAIL vs 45)**, median
  9.889783 vs 9.752940 (**+0.136843**), anomalies 0, lost≤5-in 0, rejections B5 451 / C4 155 of
  644 candidates, 22 clips changed. pytest **23 passed**. `analyzed-clips/` untouched (116/116 sha
  match). C5 ships OFF. Gate: **FAILED on the recall clause only.** Next: operator decides whether
  38 keeps at −0.224 in is worth carrying to D4 (whose median clause also fails here) or whether
  (C) is closed entirely.
- 2026-11-25T16:13Z — **BLOCKED, verification-only (21st consecutive since 07:55Z), silent.** No repo file (.md/.json/.py/.csv, excl. copies/analyzed-clips) newer than this bookmark (15:57Z); no operator decision. Contract re-verified read-only: **116/116 detections.json sha match** _det_sha_before.json (0 bad, 0 missing), out/deselected_audit.csv sha 65845c3ff0f0e8a8 unchanged, pytest src/tests/test_bench_deselection.py **21 passed** (8.40 s). Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a different C1 sentence.
- 2026-11-25T15:56Z — **BLOCKED, verification-only (20th consecutive since 07:55Z), silent.** No repo file (.md/.json/.py/.csv, excl. copies/analyzed-clips) newer than this bookmark (15:41Z); no operator decision. Contract re-verified read-only: **116/116 detections.json sha match** _det_sha_before.json (0 bad, 0 missing), out/deselected_audit.csv sha 65845c3ff0f0e8a8 unchanged, pytest src/tests/test_bench_deselection.py **21 passed** (14.21 s). Nothing written outside this file. Question unchanged: (a) close (C) as nil or (b) authorize a different C1 sentence.
