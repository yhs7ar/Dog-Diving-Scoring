# BRAINSTORM — levers, ranked by measured headroom

Written 2026-11-25. **Desk-only fire**: nothing was run, no detector, no bake, no
rule, no threshold, no `src/**` file, no `configs/**` file, and no
`analyzed-clips/**` file was written. Every number below is either (a) re-derived
from an artefact already on disk, with the artefact named, or (b) quoted from a
document named with a page/line. Writes are confined to this folder and are
listed in §7.

## Sources actually read this fire

| Source | What was taken from it |
|---|---|
| `out/prebake/NEXT-AGENT-BRIEF.md` | the task, the hard rules, the three metric definitions |
| `out/prebake/ab/e5_ctl.csv` (498 rows) | the 6×83 cell universe: `clip, n_points, base_in, base_px, status` |
| `out/prebake/copies/2026-11-25T03-47-16Z/results/2026-11-25T03-47-50.json` | per cell `distance_in`, `gt.gt_in`, `gt.judge_in`, `fit.coeffs`, `pixel_error_px`; per clip `plane_setup_id`, `model_sha` |
| `analyzed-clips/<clip>/detections.json` (83 scoring clips) | per frame `nose/tailset/box_conf/accepted/deselected` |
| `out/prebake/features/*.csv` (83 files, 1,999 rows) | `source` column, accepted/deselected counts |
| `planes/camera0_2026-11-20_01-44-19.pool.json`, `planes/camera1_2026-11-20_01-48-37.pool.json` | `homography`, `extent`, `marks`, `width_prior_ft` |
| `src/test_bench/scoring/arc_2d.py` (L45–114) | `_select`, `_cap`, `SELECTIONS`, `MIN_POINTS=3` |
| `src/test_bench/scoring/arc_2d_centerline.py` (L10, L55–72, L132–161) | the crossing construction: `Y_c = (y_min+y_max)/2`, `_centerline_ft` |
| `src/test_bench/scoring/traj_centerline_1_1.py` (L1–32) | delegates to `arc_2d_centerline`; states the assumption's rationale |
| `src/test_bench/scoring/contract.py` (L34–35) | `STATUSES = ("ok","no_calibration","few_points","no_fit","no_crossing","error")` |
| `out/prebake/E1_projection.md` (L51–64, L99–113) | lens + pose table |
| `out/prebake/E2_model.md` (L4–8, L37–43, L153–157) | row counts, model residual lift |
| `out/prebake/E5_gate.md` (all 26 lines) | R5's measured Δ, removal precision/recall |
| `Downloads/Dog Diving Weekly Meeting Notes.pdf` (`_brain_pdf.txt`, 27 pp.) | client asks — cited by **PDF page** |

Deliberately **not** re-litigated: R1–R5, A3, B5, E4b's threshold table. Their
numbers are quoted where an idea would double-count them.

---

# 0. Reproduction of the numbers the brief asks me to confirm

All from `ab/e5_ctl.csv` plus the results JSON, recomputed here:

| Claim | Recomputed | Verdict |
|---|---|---|
| 498 cells (83 clips × 6 windows) | 498; per window n = 83 each | ✓ |
| status split | `ok` 378, `no_crossing` 112, `no_fit` 8 | ✓ (112 = 31+28+19+13+11+10) |
| mean cell error vs GT | **15.420568 in** (n = 378) | ✓ exact |
| per-window ok / mean | 4→48 / 19.3038; 6→53 / 14.1949; 8→62 / 13.7711; 12→70 / 14.9698; 20→73 / 14.9889; all→72 / 16.0302 | ✓ all six exact |
| pipeline row counts | `detections.json`: 1,052 accepted + 175 deselected = 1,227 detected | ✓ matches brief's 1,052 |
| `features/*.csv` | 1,999 rows = 1,227 `source='old'` + 772 `source='raw'`; accepted 1,824 | explains E2's 1,824 (its "accepted" includes the 772 raw rows) |

Two things the brief's framing does not carry, both verified:

1. **`_cap` makes the top three rungs degenerate.** `arc_2d.py:95,108` cap
   `n_points` to the points available, and 70/83 clips have <20 accepted points
   (median 11, min 4, max 71). Consequence: **53/83 clips return byte-identical
   `base_in` at windows 12, 20 and all.** The "monotone in window size" curve is
   saturation, not a tuning knob (§4, dead table).
2. **`provenance[clip].model_sha` is `null` for all 83 clips.** These numbers
   cannot be reproduced from their own record; only `plane_setup_id` is pinned.

---

# 1. New measurements this fire (desk-only, reproducible)

| # | Quantity | Value | Where it comes from |
|---|---|---|---|
| N1 | clip-level best-of-6 error vs GT | mean **15.135**, median **9.063** in (n=79 with any score) | results JSON, min over the 6 runs per clip |
| N2 | clips within the client's targets, best-of-6, vs GT | **28/83 ≤ 3 in**, **33/83 ≤ 6 in** | same |
| N3 | clips within the client's targets, best-of-6 **chosen on the judge** | **10/83 ≤ 3 in**, **20/83 ≤ 6 in** (if the window is chosen on GT instead and then judged: 5/83 and 16/83) | `gt.judge_in` |
| N4 | per-jump best-of-cells (12 cells per double-camera jump) | vs GT mean **9.30** / median **2.04** in, 28/43 ≤ 6 in; vs judge mean **14.80** / median **9.61**, 17/43 ≤ 6 in | results JSON |
| N5 | **`gt_in` vs `judge_in`** | \|·\| median **11.85 in**, mean 14.38; **74/83 clips disagree by > 3 in, 65/83 by > 6 in**; signed gt−judge **−12.93 in** | `gt.gt_in`, `gt.judge_in` |
| N6 | judge vs gt, per camera affine | cam0: judge = 1.0221·gt + 8.04, R² 0.978, mean\|resid\| 7.66 (raw 13.37); cam1: 1.1313·gt − 8.99, R² 0.976, 8.21 (raw 15.71) | results JSON, 83 clips |
| N7 | per-camera accuracy, window `all` | cam0: mean \|d−gt\| **10.59 in**, signed **−1.42**, **21/38 ≤ 6 in**; cam1: **22.11 in**, signed **+18.09**, **2/34 ≤ 6 in** | results JSON |
| N8 | camera1 scale correction | ÷1.1313 → \|d−gt\| 22.11 → **15.21 in**, ≤6 in 2/34 → **11/34**; oracle best single scale 1.090 (14.26 in) | same, pure scalar |
| N9 | **sensitivity to the assumed landing Y** | median \|∂d/∂Y\| **4.52 in/ft**; 27/72 cells where **1 ft** of Y error alone > 6 in; spread over Y±3 ft: p50 **27.14**, mean 32.27, p90 64.94 in | `_brain_centerline.json` (my crossing reproduces stored `distance_in` to ≤1 in on 72/72, max abs diff 3.4e-13) |
| N10 | ΔY needed to match the judge | median **3.06 ft**, mean 10.75; **66/72 inside the pool half-width (10.5 ft)** | same |
| N11 | point supply inside the flight | 492/1,544 slot (31.9 %) between a clip's first and last accepted point carry no accepted point; full in-span recovery 1,052 → 1,544 (1.47×) moves 18 clips past the 12-point rung and 7 past 20 | `detections.json` |
| N12 | does supply predict accuracy? | corr(accepted count, \|d−gt\|) = **−0.08**; corr(in-span gap, \|d−gt\|) = **0.00** | same |
| N13 | two-view | 38/45 jumps have both cameras; at n=8 only 23 pairs both score (11 jumps single-view) and 16 at n=4; **naive average 10.89 in vs cam0 8.43 / cam1 19.09**; cross-view disagreement p50 **22.62 in**, p90 40.60 | results JSON |
| N14 | pixel error → score error | slope **0.521 in/px**, intercept 5.56 in, corr **0.699**, resid sd 11.72, n=378; a **8 px** gate keeps 108/378 (29 %) at mean 8.46 in and **61.1 % within 6 in** vs 33.1 % baseline | `base_px` |
| N15 | the four zero-score clips | 190832_camera1 4 pts / 9-frame span; 194259_camera1 5 / 5; 193524_camera0 12 / 29 (17 gap); 200306_camera0 8 / 81 (69 gap) | `detections.json` + `e5_ctl.csv` |
| N16 | window-policy table (policy-free) | ok cells 48/53/62/70/73/72 and clips ≤6 in 16/19/21/22/24/23 for n = 4/6/8/12/20/all | `e5_ctl.csv` |
| N17 | **how many points a flight can even yield** | accepted rows span p50 **13 frames = 0.43 s** at 30 fps; p50 **11** accepted rows in them; per clip **18.6** in-span slots vs 12.7 accepted (1,544 vs 1,052 over 83 clips) ⇒ the n=20 rung is **physically unreachable** for most clips at 30 fps | `detections.json`, `manifest.json` |
| N18 | **capture resolution discarded** | analysed media is **960×600 @ 30 fps, 150 frames** (`manifest.meta`), while every plane document is **1920×1080** (`planes/*.json:image_size`) — 4× of the sensor's pixels never reach the detector; at 1920 E1's 28-px horizon margin doubles to 56 px against the ~30-px buffer the client calls safe (p17) | manifests vs plane docs |
| N19 | **manual-deselection load** | **28/83 clips (33.7 %)** carry at least one operator deselection; 175 rows total, median 3 per affected clip, mean 6.25, max 27 | `detections.json` `deselected` |
| N20 | **false-positive taxonomy** | 241 audit labels (`out/deselected_audit.csv`, 175 of them current): `legit_stationary` 131 (54.4 %), `legit_motion` 48 (19.9 %), `detector_noise` 30 (12.4 %), `legit_near_path` 21 (8.7 %), `null_detection` 11 (4.6 %). By phase: **pre_flight 119 (49.4 %)**, post_flight 58 (24.1 %), no_flight_run 53 (22.0 %), **in_flight 11 (4.6 %)**. By region: dock 147 (61.0 %), water 83. By motion: **stationary 182 (75.5 %)** | audit CSV |
| N21 | geometric screens do **not** separate the classes | "behind the dock edge (world x<0)" covers only **37/175 (21.1 %)** of deselections and would remove **118/1,052 (11.2 %)** of accepted rows; "outside the pool rectangle" covers 140/175 but also 1,141/1,227 of *all* rows — exactly E1's 95.4 % warning, so world geometry cannot be the filter | `features/*.csv` |
| N22 | instantaneous image speed does not either | deselected rows move p50 **2.62 px/frame**, accepted **16.96**; a static cut at 1.0 px/frame catches 41/175 (23.4 %) while removing 31/1,052 accepted — precision ≤ **0.60** at every threshold tried (0.01 … 1.0) | same |
| N23 | **tracking is configured but its IDs do not survive** | `detect.py:23–24` calls `model.track(..., tracker="bytetrack.yaml", persist=True)` and the record schema carries `track_id` (`detect.py:9`), yet `track_id` is `null` on **1,395/1,395** stored rows; the module's own diagnostic measures coverage at **5/41 = 12 %** on the clip it cites and therefore reports the dominant-track filter instead of applying it (`detect.py:371–381`). The identity signal is missing from the *data*, not from the code. |
| N24 | the extra low-threshold rows are dock clutter | 772 `source='raw'` rows: **749/772 (97.0 %) out of pool**, 431/772 (55.8 %) behind the dock edge (median **+13.31 ft**), position p50 23.2 ft from centre vs 38.9 for the carried set — this is *why* E4b's 24.485 in happened, and it is the same population as N20 |
| N25 | **the supply ceiling is one point per frame, by construction** | `DetectConfig.max_det = 1` (`detect.py:148`): at most one detection per frame, ever, and `detect.py:379–381` states that the track filter can therefore only *discard* the dog's own rows. Point supply is linear in the **frame count**, not in what is visible on screen. Detector input is `imgsz = 1280` (`config.py:282`) against a **960×600** source — the model already upsamples, so the *file* is the binding limit, not `imgsz`. `conf=0.12`, `kp_conf=0.30`, `tracker="bytetrack.yaml"` |
| N26 | **cross-view agreement is the best triage signal measured** | over the 38 double-camera jumps, per frame the dog is seen by both cameras 5.2 %, camera0 only 8.1 %, camera1 only 1.4 %, neither 85.4 %. **140/175 = 80.0 % of all operator deselections fall in single-view frames, which are 541/5,700 = 9.5 % of frame-slots.** Discrimination on double-camera jumps: single-view rows are deselected at 140/541 = **25.9 %**, both-view rows at 8/588 = **1.4 %** (18× relative risk) | `detections.json`, both cameras |

## The three metrics, kept apart

| | definition | n | vs GT | vs judge |
|---|---|---|---|---|
| **M1** cell-weighted (the brief's number) | mean over all `ok` cells, windows and cameras mixed | 378 | 15.421 mean / 9.88 median; 125/378 ≤ 6 in | 19.99 mean / 17.69 median; 70/378 ≤ 6 in |
| **M2** clip-weighted | per clip, best over its 6 windows (answer-key selected ⇒ **upper bound**) | 79 | 15.135 mean / 9.063 median; 33/83 ≤ 6 in | 19.52 mean; 20/83 ≤ 6 in |
| **M3** per-jump | per jump, best over its ≤12 cells (answer-key ⇒ **upper bound**) | 43 | 9.30 mean / 2.04 median; 28/43 ≤ 6 in | 14.80 mean / 9.61 median; 17/43 ≤ 6 in |

M1 is what the campaign has been optimising; M3 is what an operator would show.
None of the three is labelled anywhere in the repo. **The spread between them
(15.42 → 9.30 in) is larger than most of the levers below**, which is why I11
is ranked where it is.

---

# 2. Ranked ideas

Weights are integers 1–5, summed to /25; no false precision, ties kept.
C1 client-ask (PDF page) · C2 headroom on the metric that decides pass/fail ·
C3 cheapness · C4 passability through PLAN §4.1–§4.5 · C5 non-redundancy with
A3/B5/R1–R5. I label each idea by a **named lever** and by the §4 gate it has to
survive, rather than by a letter axis, because I could not resolve which letter
the plan assigns to each; the names are unambiguous.

The follow-up brief named two bottlenecks — **not enough detected points to draw a
trajectory** and **a false-positive rate that forces manual deselection**. Only the
second became a live idea (**I15**); the trajectory-resolution lever (native
1920×1080 / 60 fps) was **dropped from this memo on 2026-11-25**. Its measurements
survive as facts in §1 (N17, N18, N25) because they bound what any supply work can
achieve, and the ceiling fact stands on its own: with `max_det = 1` points are
linear in frames, and a 0.43-s flight offers 13 slots at 30 fps.

The intersection of the two bottlenecks is the finding that matters: *the cheap
point-supply lever and the false-positive problem are the same population of rows*
(97.0 % of the extra low-threshold rows are out of pool, N24), so supply cannot be
raised by loosening detection thresholds without worsening the deselection load
I15 is trying to remove.

| rank | id | lever | C1 | C2 | C3 | C4 | C5 | total |
|---|---|---|---|---|---|---|---|---|
| 1 | I3 | evaluation validity | 5 | 5 | 3 | 5 | 5 | **23** |
| 2 | I13 | error accounting | 5 | 2 | 5 | 5 | 5 | **22** |
| 3 | I15 | **auto-deselection (FP)** | 5 | 4 | 4 | 4 | 4 | **21** |
| 3 | I2 | per-camera calibration | 4 | 5 | 3 | 4 | 5 | **21** |
| 5 | I1 | crossing geometry (landing Y) | 5 | 5 | 1 | 4 | 5 | **20** |
| 5 | I6 | confidence / cone | 5 | 3 | 4 | 4 | 4 | **20** |
| 5 | I4 | window policy | 3 | 3 | 5 | 4 | 5 | **20** |
| 8 | I9 | fail-closed exceptions | 4 | 2 | 5 | 4 | 4 | **19** |
| 8 | I11 | metric definition | 3 | 2 | 5 | 4 | 5 | **19** |
| 10 | I5 | selection modes | 3 | 3 | 4 | 4 | 4 | **18** |
| 11 | I7 | two-view | 5 | 2 | 3 | 3 | 4 | **17** |
| 11 | I12 | re-shoot w/ ruler hashes | 4 | 3 | 2 | 4 | 4 | **17** |
| 13 | I10 | output calibration on judges | 2 | 2 | 4 | 4 | 3 | **15** |
| 14 | I8 | point-supply recovery | 3 | 1 | 3 | 3 | 3 | **13** |

Read the ranking with this caveat: **the two "validity" ideas outrank the
accuracy ideas not because they lift the score, but because the 3-in target
cannot currently be certified at all** (N5). I2/I1 are the accuracy levers that
can start immediately. If the intent is strictly "move the number", read
I2 → I1 → I4/I6 and treat I3/I13/I11 as the accounting that makes their results
believable.

---

### Pareto order for the two follow-up levers (80/20)

Impact and effort are not in the same unit, so they are not multiplied into a
score — the table is ordered by measured impact per unit of effort, with both
columns stated in their own units. **Impact here is operator time and coverage, not
inches** (corr(points, error) = −0.08, N12; nothing in this bottleneck moves the
distance error).

| # | lever | effort (concrete) | measured impact | verdict |
|---|---|---|---|---|
| **1** | **X4 — re-admit the 175 deselected rows and re-score** | one bake over ≤ 28 clips, no `src` change | **DONE 2026-11-25:** load-bearing — 13/22 clips move >2 in, suite mean 16.46 → 27.71 in, 4 clips lose their score, 1 gains an 86-in one | **answered; I15 authorised** |
| **2** | **I15(b) — single-view review flag** (measured, N26) | a flag column computed from the two detections tables; no new data, no model | **80.0 % of manual rows in 9.5 % of frames** (N26); 18× relative risk | **near-zero effort, day-one value** |
| **3** | **I5 / I15(a) — default to a `flight_run` selector and sweep the rest** | config only, existing cache, 5 selectors × 6 windows | the fit stops consuming pre-flight false positives regardless of the deselection rules; **zero §4.1 risk** because selection cannot delete a row | **free protection** |
| 4 | X5, then I15(c) — tracker coverage | re-detect 5 clips, then tracker-parameter work | gates the identity path; workload number only | cheap probe, expensive fix — **needs a Colab re-detect session** |
| 5 | I15(d) — 2–3 candidates per frame | record-schema change + `CACHE_VERSION` bump + full re-detect + re-bake | the only path that fixes **both** hurdles at once (lost row + wrong entity winning the slot) | highest ceiling, real cost — **needs a Colab re-detect session** |
| 6 | I15(e) — two-class detector | labels + training + re-detect | correctness at the root | highest effort, last |

**Sequencing decision (2026-11-25):** rows **1–3 need no detector at all** and run
first under the automated runner (`out/prebake/pareto/`, one item per fire). Rows
**4–5 cannot start from the current caches** — every `out/live_jump_*/tracks.json`
entry is `detector: predict_v1` with `tracking_available: false` and
`track_coverage: 0.0`, and `max_det=1` is baked into them — so they are deferred to
a **Google Colab re-detect session with the user present**, with the runbook left at
`out/prebake/pareto/COLAB-REDETECT.md`.

**Where 80 % of the value sits:** rows **1–3**, i.e. *one bake plus a flag column plus
a config edit*. They settle whether the deselection workload is real, make the
remaining work 4× cheaper to review, and stop the fit consuming the false positives
without any removal rule. Everything from row 4 down buys capability, not triage —
and nothing left in this table touches trajectory *supply*: that lever (I14) was
dropped, and its bounds are recorded in §1 and §6 so the next proposal has a bar to
clear.

**Ratio kills to keep in mind:** cross-view agreement as a *removal* rule is dead
(precision 140/541 = 25.9 %, N26) — it is a flag, not a filter. And no ordering above
should be run before X4, because a perfect deselection pipeline that changes no score
is 100 % waste.

## I3 — Make the reference honest: judge-anchored and multi-click GT · 23/25

*Lever: evaluation validity. Gate: §4.2 (re-baselines it).*

- **What changes:** `test_bench/ground_truth.py` already stores both references —
  `gt_in` (plane homography of one clicked point) and `judge_in` with
  `judge_present`. The evaluator (`test_bench/metrics.py`, `accuracy.py`) scores
  against `gt_in` only, while the operator's question is "did we match the
  judge". Report both; replace the single click with a median of ≥3 clicks per
  clip.
- **Evidence:** N5 — |gt−judge| median **11.85 in**, and **65/83 clips differ by
  more than the 6-in acceptable bar**. Signed gt−judge = **−12.93 in** (i.e. the
  reference sits systematically *short*). N3 vs N2: against its own reference the
  pipeline is 33/83 ≤ 6 in; against the judge it is 20/83.
- **Predicted effect:** no accuracy gain. It moves the reported error by ~13 in
  and makes the client's stated criterion (p8: *"the percentage of jumps falling
  within the 3-inch and 6-inch targets"*) meaningful. Anyone quoting a 3-in
  result off a single-point GT is quoting the reference's noise.
- **Cost:** LOW to report both; MEDIUM for 3-click GT (needs frames — blocked
  here, see §6).
- **Kill:** re-solve the plane homography at its implied focal (I2) and re-check
  N5. If |gt−judge| collapses under 3 in, the reference was fine and this dies.
- **Measure:** §4.2 re-baselined on the judge, then on 3-click GT; report both.

## I13 — Publish the node-level error budget · 22/25

*Lever: error accounting. Gate: §4.2 (unchanged), §4.3.*

- **What changes:** a table that splits the reported error by node, in the repo,
  cited by every future gate doc. Nothing computational.
- **Evidence:** the client's own rubric names it — p26, Milestone 2 Meets
  Expectations: *"The score error accounts for the accumulated error of each node
  in the data pipeline including: calibration, localization, contact timing,
  depth, and resolution."* Today's desk-only split:

  | node | measured contribution | source |
  |---|---|---|
  | calibration (camera bias) | cam1 **+18.09 in** signed, cam0 −1.42 in | N7 |
  | reference (gt vs judge) | **−12.93 in** signed, \|·\| median 11.85 | N5 |
  | crossing geometry (Y assumption) | **4.52 in per ft** of landing-Y error | N9 |
  | resolution (pixel → inch) | **0.521 in/px** (corr 0.699) | N14 |
  | fit window (choice) | clip spread p50 2.85, p90 12.53, max 67.14 in | N16 |
  | contact timing | **not measured on this host** (no frames) | §6 |

- **Predicted effect:** none on accuracy; it is the line that turns "15.4 in"
  into an accounted sum instead of a number with six candidate causes.
- **Cost:** LOW. **Kill:** n/a — it is a deliverable, not a hypothesis.

## I15 — Cut the manual-deselection load from the supply side · 21/25

*Lever: auto-deselection (false positives). Gate: §4.1 (precision on removals),
§4.2, §4.5.*

- **What changes:** three things, none of them a new geometric test. (i) Rows get a
  usable identity, so non-dog entities can be dropped by *continuity* instead of by
  *position*. (ii) The fit stops consuming non-flight rows at all — the
  `flight_run` selectors already exist in `arc_2d._select` — so deselection becomes
  a reporting decision rather than a precondition for a usable fit. (iii) The
  per-frame record stops being limited to one candidate, so the wrong entity no
  longer has to be *deleted*; it only has to lose a selection.
- **Evidence — size of the load:** N19. **28/83 clips (33.7 %)** carry at least
  one hand edit; 175 rows, median 3 per affected clip, max 27.
- **Evidence — what the false positives actually are:** N20. **75.5 % stationary,
  61.0 % on the dock, 49.4 % pre-flight, and only 4.6 % in flight.** The mass sits
  *before the launch*, where nothing the trajectory does depends on it.
- **Evidence — the two obvious filters both fail, measured:**
  * geometric (N21): "behind the dock edge" recalls **21.1 %** at the cost of
    **11.2 %** of accepted rows; "outside the pool" recalls 80.0 % but fires on
    **93.0 %** of every row — the direct consequence of E1's 95.4 %;
  * instantaneous image speed (N22): precision ≤ **0.60** at every threshold in
    0.01…1.0 px/frame; best real point is 41/175 recalled for 31 accepted rows
    lost. A stationary dog beside a moving dog has the same instantaneous speed
    as neither.
- **Evidence — what is already proven to work:** the *temporal-run* family. R5
  recalls **54/175 = 30.9 %** of the operator's class with **0/96** false removals
  on run-up rows and 16/25 geometric precision (`E5_gate.md:4,7,8`). Run-family:
  works. Geometry/speed families: do not.
- **Evidence — the identity signal is in the code but not in the data:** N23.
  ByteTrack is already configured and `track_id` is already in the record schema,
  yet it is `null` on **1,395/1,395** stored rows, because the module's own
  diagnostic measures coverage at **5/41 = 12 %** and declines to apply the
  dominant-track filter. Understand *why*: `conf=0.12` is feeding ByteTrack box
  scores the module itself documents as miscalibrated (0.12–0.30 on frames where
  the keypoint reads 0.98, `detect.py:33–37`). The tracker is associating on a
  signal the rest of the pipeline explicitly refuses to trust — so the 131
  `legit_stationary` rows have no usable identity, not no tracker.
- **Evidence — the two bottlenecks may share one root cause (N25):**
  `max_det = 1`. With a single box per frame the detector must *choose* between
  dog and trainer, so part of the "false-positive" load is not a spurious extra row
  at all — it is the wrong entity winning the only slot, and the dog's row is then
  *missing*. That is simultaneously a cleanliness failure and a supply loss, and no
  removal filter can recover a row that was never emitted.
- **Paths, in Pareto order (see the table in §2):**
  - **(a) Fit-side, zero §4.1 risk:** make a `flight_run` selector the default and
    sweep the rest — this *is* I5, pointed at the FP problem. Selection cannot
    delete a row from the epoch, so it carries none of the removal risk; the rules
    carry all of it.
  - **(b) Single-view review flag — measured, the cheapest real win:** N26. On the
    38 double-camera jumps, **80.0 % of the operator's deselections sit in the 9.5 %
    of frames where only one camera sees the dog** (18× relative risk: 25.9 % of
    single-view rows are deselected vs 1.4 % of both-view rows). Implement as a
    *flag*, never as a removal rule — as a filter its precision is only 25.9 %, so
    it would delete ~4 accepted rows per true positive. Effect: the review queue
    names the frames that matter and skips ~90 % of them, with no new data, no
    model, no frames.
  - **(c) Make the tracker's IDs usable — not "add a tracker":** it is already on
    (`tracker="bytetrack.yaml"`, `persist=True`). Three candidates, test in this
    order: (i) raise the *association* confidence while keeping kp-confidence as
    the acceptor — the tracker and the acceptor do not need the same threshold;
    (ii) feed ByteTrack the keypoint position instead of the miscalibrated box;
    (iii) re-run the association pass at higher resolution on the same frames.
    Targets the 131 stationary + 30 `detector_noise` rows. Predicted: manual clips
    **28 → ~10** if coverage reaches the **0.5** gate the code already demands
    (`detect.py:155`).
  - **(d) Break `max_det = 1` (N25):** persist 2–3 candidates per frame instead of
    one. This converts a *removal* problem into a *selection* problem, which is the
    only family (§I5) already shown not to damage accepted rows; it also repairs the
    supply loss when the trainer wins the single slot. Cost: a record-schema change
    in `detect.py` (the record is one row per frame today, `detect.py:9`) plus a
    cache-version bump (`CACHE_VERSION = 4`, `detect.py:130`). The single path that
    attacks both hurdles at once.
  - **(e) Two-class detector** (dog vs dock clutter/splash): correct at the root,
    highest effort — listed so it is not re-proposed as if it were cheap.
- **Cost:** (a) trivial · (b) LOW (a flag column) · (c) LOW–MEDIUM (config + one
  re-detect) · (d) MEDIUM (record schema + cache bump) · (e) HIGH.
- **Predicted effect on the metric:** (a) coverage and fit robustness; (b) operator
  time only — 80 % of the manual rows inside 9.5 % of the frames; (c) a workload
  number, not an inch number; (d) both, because the row lost to the trainer comes
  back *and* the wrong entity stops competing for the fit.
- **Kill:** (b) is already measured, so it survives only in the flag shape;
  (c) dies if coverage stays under 0.5 on a 5-clip re-detect (run **X5** first);
  (d) dies if a 2-candidate pass finds no second entity on ≥ 80 % of the 28
  affected clips — meaning the load really is spurious detections, not a lost
  choice.
- **Measure:** §4.1 precision on removals ≥ **0.90** (today's best is 0.640) with
  must-not-remove still **0/96**; §4.5 byte-identity on clips with no raw rows.
  Count only clips whose remaining hand edits reach **zero** — a rule that fires on
  rows the operator already deselected does not reduce the workload.
- **Measured, not open (X4, 2026-11-25):** the workload is **load-bearing**. Undoing
  the 175 operator removals moves clip-level error on **13 of 22** paired clips by
  >2 in (median +0.23, mean **+4.46**, range −71.9…+99.4) and the suite mean goes
  **16.46 → 27.71 in**; four clips (`192056/192148/194148/194647_camera1`) lose their
  score entirely because every cell turns `no_crossing`, while `190832_camera1` gains
  an 86.1-in one. So the operator is currently standing in for a missing rule — which
  is what I15(a)/I5 automates — and I15 is worth building. Full report:
  `out/prebake/pareto/x4/report.md`. Note the other direction too: **7 of 22 clips got
  better** with the rows back, so the removals are not uniformly right.

## I2 — Re-solve each camera's lens and homography to its own implied focal · 21/25

*Lever: per-camera calibration. Gate: §4.2, §4.4.*

- **What changes:** the plane documents' `lens.K` is `f = 960 px`
  (`focal_ratio` 1.0, **`source: "assumed"`**, zero distortion) for both cameras
  — `E1_projection.md:52`. Each homography's own decomposition implies
  **361.7 px** (camera0) and **446.3 px** (camera1); the orthonormality residual
  drops from 0.2916/0.0489 at f=960 to 0.0083/0.0080 at the implied f, and the
  re-decomposed camera height goes 0.90 → 2.14 ft (cam0) and 0.97 → 1.77 ft
  (cam1) (`E1_projection.md:53–58`). Re-solve `H` and `K` together, per camera,
  in `dog_diving/pool/` + `dog_diving/calibration.py`.
- **Evidence that this is the biggest accuracy lever:** N7/N8. Camera1 measures
  **+18.09 in long**; its judge-anchored slope is **1.1313** against camera0's
  1.0221 — a 13 % scale error is exactly the size of the bias. Dividing camera1's
  distances by 1.1313 takes \|d−gt\| **22.11 → 15.21 in** and clips within 6 in
  **2/34 → 11/34**; an oracle scan puts the best single scale at 1.090, so
  1.09–1.13 is the honest band, not a fitted-to-GT number.
- **Predicted effect:** M2 ≤ 6 in **33/83 → ~42/83 (+9)** if camera1 is repaired
  and camera0 holds; M2 mean 15.135 → ~12.5 in. Method: recompute N7/N8 after
  the re-solve.
- **Cost:** MEDIUM. The solve needs a length reference; the camera1 doc's only
  marks are 2 points (7 ft and 12 ft on the far rung) plus a 21 ft `width_prior_ft`
  — and p27 says none of the 11-7 footage shows the back ruler hashes. So the
  solve is *feasible* from the plane marks but its **scale** is only checkable
  against the judge sheet (I10) until I12.
- **Kill:** re-decompose camera1's `H` at f = 446.3; if the far-rung 5 ft spacing
  re-projects within 1 % of the judge-derived scale and \|d−gt\| does not fall by
  ≥2 in, the scale story is wrong.
- **Measure:** §4.2 paired over stable cells; §4.4 best-of-n ≤5 in retention.

## I1 — Measure the landing Y instead of assuming the pool centreline · 20/25

*Lever: crossing geometry. Gate: §4.2.*

- **What changes:** `arc_2d_centerline` computes `Y_c = (y_min + y_max)/2` from the plane's
  `extent` (`arc_2d_centerline.py:10,55–72`) and intersects the fitted image
  parabola with the pixel image of that **world Y = 10.5 ft** line
  (`:132–161`). The reported distance is therefore `x(Y = 10.5 ft)`. Y is never
  measured, and the parabola is an image-space curve, so a single view cannot
  supply Y. Either read Y from the ZED X point cloud at the contact frame, or add
  the second view and triangulate the entry point. The codebase's own stated
  rationale is that *"pool centerline is the physically meaningful landing and
  generalises across clips"* (`traj_centerline_1_1.py:11`) — this idea is the
  measurement that decides whether that sentence is true.
- **Evidence:** N9/N10. My crossing reproduces every stored `distance_in` to
  ≤1 in (72/72, max diff 3.4e-13), so the sensitivity is the pipeline's own
  arithmetic: **±3 ft of landing-Y error moves the reported distance by 27.1 in
  (p50)**, and on 27/72 cells **1 ft alone breaks the 6-in target**. The ΔY that
  would make each cell match the judge has median **3.06 ft** and sits **inside
  the pool half-width on 66/72 clips** — a physically ordinary off-centre landing
  fully accounts for the residual.
- **Predicted effect:** not quantifiable desk-only (it needs Y). The bound: a Y
  measured to ±0.5 ft contributes ~2.3 in median, i.e. it stops being the term
  that decides pass/fail.
- **Cost:** **HIGH** — depth channel or second view; also needs frames to
  evaluate a contact frame.
- **Kill:** hand-click 10 contact frames, project to the plane, and if **all 10**
  land within ±0.5 ft of 10.5 ft the assumption holds and the lever dies. If the
  median |ΔY| exceeds 2 ft, this is the top structural error source.
- **Measure:** §4.2 with the Y term removed from the fit; §4.3 must show no cell
  death.

## I6 — A residual-based confidence gate and the "cone" · 20/25

*Lever: confidence / reporting. Gate: §4.2 (labels only — no removals).*

- **What changes:** emit a per-jump confidence from the fit's own residual plus
  a spread estimate on the entry point; show it as the client asked. Code lives
  next to `dog_diving/trajectory.py` (`robust_parabola` already returns inlier
  masks) and `test_bench/scoring/traj_centerline_1_1.py`'s RMS.
- **Evidence:** the client asks for it twice — p8 lists **"Confidence"**,
  "Normal or exception case", "Splash/occlusion level", "Failure reason or need
  for manual correction" as required columns; p25 records *"MSE of line of best
  fit (trajectory)"* and *"maybe cone of trajectory based on error? like
  hurricanes"*. Measured: N14 — the pixel error carries real signal
  (corr **0.699**, 0.521 in/px) and an **8 px** cut lifts the within-6-in rate
  from 33.1 % to **61.1 %** while keeping 29 % of cells.
- **Predicted effect:** reporting only — it does not change M1/M2. It converts
  "we report a score" into "we report a score with a trust band", which is what
  the Week-3 deliverable format demands.
- **Cost:** LOW to cut on a percentile; MEDIUM to calibrate, because `base_px` is
  measured against GT and the deployable signal is the fit's own residual.
  Do **not** borrow E2's 96.3 px global RMS — that is a different quantity
  (coarse flight model, `E2_model.md:41`).
- **Kill:** compute fit-RMS vs click-error on 20 clips; **r < 0.4 kills it.**
- **Measure:** §4.2 must be *unchanged* by this idea, and the doc must say so, or
  it will be scored as a §4.1 precision win it did not earn.

## I4 — Choose the window by policy, not by the answer key · 20/25

*Lever: fit window. Gate: §4.2, §4.3.*

- **What changes:** pick a default `n_points` in `configs/` and stop reporting a
  six-way sweep as if it were a knob. The sweep is saturated: N16 + the `_cap`
  finding in §0.
- **Evidence:** 53/83 clips are *identical* at 12/20/all; the whole ladder above
  n=8 adds points for only 41 clips and 13 clips respectively. Policy-free
  trade-off: **n=8 minimises the cell mean (13.77 in)** but scores 62 cells;
  **n=20 maximises coverage (73 cells, 24/83 clips ≤6 in)** at 14.99 in.
- **Predicted effect:** choosing n=20 by policy: M1 mean 13.77 → 14.99 (+1.2 in
  worse), **ok cells 62 → 73 (+11)**, clips ≤6 in 21 → 24. Choosing n=8: the
  reverse. The *reported* metric decides which is right — which is why I11
  ranks beside it.
- **Cost:** **TRIVIAL** (one config value).
- **Kill:** if §4.2 shows the mean CI crossing 0 with no coverage change, drop.
- **Measure:** §4.2 paired over stable cells + §4.3 cell-death list (new cells
  reported, not counted in Δ).

## I9 — Route the four zero-score clips to fail-closed, not to a fit · 19/25

*Lever: fail-closed. Gate: §4.4, §4.5.*

- **What changes:** `contract.py:34–35` already carries the vocabulary
  (`STATUSES = ("ok","no_calibration","few_points","no_fit","no_crossing","error")`);
  make "too thin / too fragmented to cross" an operator-facing exception with a
  reason and a suggested action, instead of a silent `no_crossing` on all six
  windows.
- **Evidence:** N15 — all four clips that never score are thin or fragmented
  chains (4, 5, 8 and 12 accepted points across spans of 5 to 81 frames, with 69
  of 81 frames empty in 200306_camera0). They are **not** dogs that landed
  outside the corridor; there is simply no flight to fit.
- **Predicted effect:** no accuracy claim. 4/83 jumps (4.8 %) stop being silent
  failures. p8 requires exactly this column.
- **Cost:** LOW. **Kill:** n/a — a contract decision.
- **Measure:** §4.5 (no-raw clips byte-identical) must still hold.

## I11 — Fix the reported metric: policy value vs answer-key bound · 19/25

*Lever: evaluation validity. Gate: all — it defines what passes.*

- **What changes:** name and label the three metrics in every gate doc (table in
  §1). M2/M3 pick the best window using the answer key and are **upper bounds**;
  M1 mixes windows and cameras as if they were independent draws; an operator
  sees M3.
- **Evidence:** the same data yields 15.421 (M1), 15.135 (M2) and 9.30 in (M3) —
  a 6-in spread. Every gate doc to date reports one of them without saying which
  (E5_gate §4.2 uses a control mean 15.167218 over n=375 stable cells, a fourth
  construction again).
- **Predicted effect:** none on accuracy; it stops the campaign from tuning a
  number nobody quotes. Cost: TRIVIAL.
- **Kill:** n/a.

## I5 — Measure the five selection modes that have never been run · 18/25

*Lever: fit selection. Gate: §4.2, §4.3, §4.4.*

- **What changes:** nothing in code — `arc_2d.SELECTIONS` already implements six
  selectors (`all, last_n, top_kp_conf_n, flight_run_only, flight_run_drop,
  ransac_inliers`), and **the entire E1–E6 campaign used `last_n` only** (the
  results `config.methods` are six `last_n` rungs). Sweep the other five × the
  six windows.
- **Evidence:** `_flight_run` (L69–85) selects the run with the largest sustained
  downward image displacement and falls back to all points when no run is
  fittable — i.e. it targets the post-entry swim without a rule. E2 already
  bracketed the family's lift: model residual >20 px on **62.3 %** of deselected
  rows vs **25.9 %** of accepted (2.4× lift) but with ~470 accepted rows lost
  (`E2_model.md:153–157`). The closest measured cousin, R5, moved the mean by
  **−0.078 ± 0.320 in, P(Δ<0) 0.592** (`E5_gate.md:13`).
- **Predicted effect:** unknown — that is the point. Five code paths carry
  unmeasured hypotheses.
- **Cost:** LOW–MEDIUM (5 configs × 6 windows, no code).
- **Kill:** if all five land inside R5's CI band, close the selection axis
  permanently.

## I7 — Two views: choose, don't average · 17/25

*Lever: two-view. Gate: §4.2, §4.3.*

- **What changes:** at inference the two views disagree by ~23 in (N13), so use
  the view with the better fit residual, or the client's handoff idea; do not
  average.
- **Evidence:** p24 — *"WOULD BE FANTASTIC: Use multiple cameras (passing off from
  10ft camera to 25ft camera)"*, *"One camera might be more accurate, but for
  proof of concept switching between two would be more valuable"*. Measured:
  **averaging is worse than camera0 alone** (10.89 vs 8.43 in at n=8) precisely
  because camera1 is +18 in biased (N7). Coverage is the real prize: at n=8,
  11 jumps have only one scoring view; at n=4, 16 do.
- **Predicted effect:** coverage +11 to +16 jumps; accuracy improvement only
  after I2.
- **Cost:** MEDIUM. **Kill:** if post-I2 cross-view disagreement drops under 6 in
  median, averaging becomes defensible and this collapses into "average".

## I12 — Re-shoot the plane calibration with the ruler hashes visible · 17/25

*Lever: data precondition for I2. Gate: §4.2 after re-baseline.*

- **What changes:** one capture session with the far-rung ruler legible and a
  high-resolution still.
- **Evidence:** p27 — *"need to do higher resolution capture for pool plane
  calibration - (none of the 11-7 footage has visible hashes on the back pool
  ruler)"*. Today's camera1 plane is built from **2 marks** (7 ft, 12 ft) plus a
  21 ft width prior.
- **Predicted effect:** unblocks I2's scale solve and removes the judge sheet
  from the loop. Cost: one session (p24: Paws to Swim, Dec 6–7).

## I10 — Per-camera output calibration on judged jumps · 15/25

*Lever: output calibration. Gate: §4.2.*

- **What changes:** fit `distance_corrected = a·distance + b` per camera on a
  handful of judged jumps; apply at output.
- **Evidence (measured, and modest):** leave-one-clip-out on window `all`
  (n = 72): mean \|err\| **18.80 → 16.79 in** for offset-only, **17.20 in** for a
  full affine; ≤6 in **16 → 17** (offset) / **20** (affine). Verdict: worth ~2 in
  and ~4 clips, and still 5× the 3-in bar.
- **Cost:** LOW–MEDIUM (~15 judged jumps per camera for a stable slope).
- **Kill:** once I2 lands, the affine has little left to absorb — keep only as a
  belt-and-braces final trim.

## I8 — Recover the gaps inside the flight, not the low-confidence tail · 13/25

*Lever: point supply. Gate: §4.2, §4.3, §4.4.*

- **What changes:** detector tuning only (conf / imgsz / `max_det`) aimed at the
  **31.9 % of in-span frame slots that carry no accepted point** (N11) — not at
  the low-confidence tail.
- **Evidence:** full in-span recovery is 1,052 → 1,544 points (1.47×), which
  would push 18 clips past the 12-point rung and 7 past 20 — and the top rungs are
  where coverage is best (N16). **But supply does not predict accuracy**:
  corr(accepted count, \|d−gt\|) = −0.08, corr(in-span gap, \|d−gt\|) = 0.00
  (N12). The *other* supply route is already dead — see the dead table.
- **Predicted effect:** coverage only (+7 clips to the top rung); M1/M2 accuracy
  flat. Cost: MEDIUM.

---

# 3. Dead / thin (measured, do not re-open)

| Idea | Why it dies | Number |
|---|---|---|
| Average the two cameras | worse than the better camera alone, because camera1 is biased long | 10.89 in vs 8.43 (cam0) vs 19.09 (cam1) at n=8; cam1 signed **+18.09** (N13/N7) |
| Add the low-threshold detections (`features/*.csv` `source='raw'`, +772 rows) | already paid for and worse | E4b: **24.485 in** mean over 223 cells |
| "More accepted points ⇒ better score" | supply is orthogonal to accuracy | corr −0.08 (n=83), in-span gap corr 0.00 (N12) |
| "Tune n_points to 8, it's the optimum" | 13.77 in is the best cell mean but it costs 11 cells of coverage and is **identical** to 12/20/all on 53/83 clips — saturation, not a knob | N16 + `_cap` |
| Per-camera affine output calibration as *the* fix | LOOCV leaves 17.20 in | 20/72 ≤ 6 in (I10) |
| "The centreline is safe — dock dogs jump straight" | a ±3 ft landing-Y band costs more than the whole error budget | p50 **27.14 in** spread; 27/72 cells at 1 ft > 6 in (N9) |
| Re-open the keep-gate via model residual (R1m) | E2 measured the lift and the cost; the contract already declined it | 2.4× lift, ~470 accepted rows lost (`E2_model.md:153–157`) |
| Re-litigate R5's decoy handling | measured, CI includes 0, and precision is a geometric proxy because frames are absent | −0.078 ± 0.320 in, P(Δ<0) 0.592; precision 16/25; recall 54/175 (`E5_gate.md:4,7,13`) |
| World-geometry screen (behind dock / outside pool) as an auto-deselector | 21.1 % recall bought with 11.2 % of the accepted rows; the out-of-pool variant fires on 93 % of *everything* | N21 |
| Static image-speed screen (remove if speed < t) | precision ≤ 0.60 at every t in 0.01…1.0 px/frame; best operating point 41/175 recalled for 31 accepted rows lost | N22 |
| Cross-view disagreement as an auto-deselector | precision 140/541 = 25.9 % — it would delete 4 accepted rows per 1 true positive | N26 |
| Lower the detection threshold to buy trajectory points | 97.0 % of the extra rows are out of pool and 55.8 % are behind the dock edge; E4b already scored that path at 24.485 in | N24, E4b |

---

# 4. The falsification probes

**Not executed** — listed so the next fire can run them cheapest-first. X1–X3 decide
the top of the ranking (calibration, crossing geometry, confidence); X4–X5 decide
the two follow-up bottlenecks (deselection, trajectory supply).

**X1 — does the implied focal actually fix camera1?** (~1 h, no new footage)
Re-solve `H`/`K` for camera1 from its 2 marks + the 21 ft width prior at
**f = 446.3 px**, re-decompose, recompute window-`all` distances. *Gate:* far-rung
5 ft spacing re-projects within **1 %** and \|d−gt\| falls by **≥ 5 in on ≥ 20/34**
camera1 clips → I2 confirmed. Falls by **< 2 in** → I2 dead, and the +18 in bias
is something else (contact frame, not scale).

**X2 — is the centreline assumption safe?** (blocked here: needs frames)
10 contact frames, hand-click the waterline at the tail base, project to the
plane. *Gate:* all 10 within **±0.5 ft** of 10.5 ft → I1 dies. Median
\|ΔY\| **> 2 ft** → I1 is the top structural error and I7 (two-view) becomes the
delivery mechanism for it.

**X3 — does the fit residual carry the click error?** (~30 min, no new footage)
Recompute each cell's own fit RMS from the stored `coeffs` + selected points and
correlate with \|d−gt\|. *Gate:* **r ≥ 0.5** keeps I6; **r < 0.4** kills it.
Note this needs the exact point selection and the distortion model, i.e. a
bake-level re-run — deliberately out of scope for a desk-only fire.

### Probes for the two follow-up bottlenecks

**X4 — does the manual deselection change any score at all? CLOSED 2026-11-25 — yes.**
Full report `out/prebake/pareto/x4/report.md`; 22/28 clips paired, median Δ +0.23 in,
mean **+4.46 in**, **13 clips >2 in**, suite mean **16.46 → 27.71 in**, 4 clips lose
their score, 1 gains an 86.1-in one, 7 of 22 improve. Controls independently
re-verified: corpus B byte-identical to `analyzed-clips/` (0/28 sha), variant A
differs in exactly 175 rows with none beyond the flip, and B reproduces
`ab/e5_ctl.csv` cell-for-cell (0/168). Consequence: the manual workload is not waste,
and the operator is substituting for a rule — so I15(a)/I5 is the automation to build,
not a UI default.

**X5 — is there a track to be had?** (needs one re-detect of 5 clips)
Enable ByteTrack/BoTSORT in the detector and report `track_id` lengths.
*Gate:* median track ≥ **6** rows per clip → path (b) is viable; median < 4 → the
detector's continuity is too weak for identity to carry the filter, and the
deselection problem has to be attacked by selection (I5/X4) instead.

---

# 5. What this host could not measure

1. **No frames, no video.** `E5_gate.md:10` states the copies carry
   detections/manifest only. Consequences: no contact sheet, no splash/occlusion
   grading (p8 requires it), no multi-click GT (I3), no Y measurement (I1),
   no contact-timing error term (I13).
2. **No `model_sha`** in the results provenance (all 83 clips `null`) — the
   numbers above are not reproducible from their own record.
3. **The 772 `source='raw'` rows**: present in `features/*.csv`, absent from
   `detections.json`. Why the bake does not carry them is a bake-policy question
   that no artefact read today answers. Any point-supply claim (I8) is provisional
   until that is settled.
4. **Depth-channel error** (ZED X, ~0.8–1.0 m and rising with pixel height per
   p16–p17, safe buffer ~30 px) is quoted from the notes, not measured here.
5. **Per-clip track coverage.** `detect.py`'s diagnostic reports it per run
   (`DetectResult.track_coverage`), but it is not persisted in any artefact I could
   read, so the **5/41 = 12 %** figure quoted in N23 is the module's own docstring
   example, not a suite-wide measurement. X5 exists to fix that.

---

# 6. If only one thing were done next

Re-solve camera1's calibration (I2). It is the only lever with a **measured,
reproducible, single-scalar** effect on the client's own criterion
(33/83 → ~42/83 clips within 6 in), it is precondition to two other ideas
(I10, I7), and it explains a 18-in bias that currently dwarfs every rule the
campaign has spent five fires tuning. Second: re-baseline the reference (I3),
because until |gt−judge| falls below 3 in, no result at the 3-in target means
anything.

**If the two follow-up bottlenecks are the priority instead, the Pareto order is
X4 → I15(b) → I15(a)/I5 → X5 → I15(c) → I15(d), and not the other way round:**

- **X4 is done and it says build it.** 13/22 clips move >2 in when the removals are
  undone (suite mean 16.46 → 27.71 in, 4 clips lose their score), so the hand work is
  load-bearing — worth automating, and worth making robust, because the answer is
  *sensitive to which rows are in*, by up to 99 in on one clip.
- **I15(b) before anything that removes a row.** The single-view flag is measured
  (80 % of the manual rows in 9.5 % of the frames) and costs a column; the tracker
  and the multi-candidate record both cost a re-detect, and I15(d) additionally
  costs a schema change.
- **I5 is free.** The selectors that would protect the fit from the false positives
  already exist and have never been swept.
- **The supply ceiling is recorded, not chased.** I14 was dropped, but N17/N25 stay in
  the memo because they bound the claim anyone makes next: `max_det = 1` makes points
  linear in frames, a 0.43-s flight offers 13 slots at 30 fps, and doubling real point
  density moves the distance ~1 in median (8→20). Any future supply proposal has to
  beat those numbers, not restate the intuition.
- **Keep the caveat loud:** corr(accepted points, \|d−gt\|) = **−0.08** (N12).
  Neither hurdle, solved perfectly, is predicted to move the distance error. They
  buy coverage, stability and operator time — worth doing, but they are not the
  3-inch problem. The 3-inch problem is I2 / I1 / I3.

---

# 7. Artefacts written by this fire (all inside `out/prebake/`)

| file | what it is |
|---|---|
| `BRAINSTORM-levers.md` | this memo |
| `_brain_cells.json` | 498 flat cell records (clip, jump, camera, window, status, `dist`, `gt`, `judge`, `px`) flattened from the results JSON |
| `_brain_tally.json`, `_brain_span.json` | per-clip accepted counts, frame spans and in-span gaps from `detections.json` |
| `_brain_centerline.py`, `_brain_centerline.json` | the landing-Y sensitivity probe (reproduces stored `distance_in` to ≤1 in on 72/72 before perturbing) |
| `_brain_pdf.py`, `_brain_pdf.txt` | page-tagged text of the meeting-notes PDF, so every p-NNN citation above resolves |

Re-derive any number above with:
`test-bench/.venv/Scripts/python.exe -c "import json;d=json.load(open('out/prebake/_brain_cells.json'));..."`
