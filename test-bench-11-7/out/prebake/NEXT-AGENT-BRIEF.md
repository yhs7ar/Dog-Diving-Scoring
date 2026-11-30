# BRIEF — brainstorm levers to raise detections, auto-deselection and score (traj_centerline_1_1)

You are a fresh agent picking this up cold. Your single job this session is to **produce a
ranked, falsifiable set of ideas** for raising the automatic dock-diving score, and **not to
implement any of them**. Write the memo to `out/prebake/BRAINSTORM-levers.md`, deliver a short
summary to the operator, stop.

Workdir: `C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7`
Interpreter for anything you run: `..\test-bench\.venv\Scripts\python.exe` (py3.11 — pytest, cv2, torch, ultralytics).
This host is Windows; the shell is bash (git-bash) — POSIX paths work, native paths need `C:/...` form.

## Read first (in this order, all short)

1. `PLAN-physics-v2.md` — the plan that just closed; §1 label semantics, §3.1 standing assumption, §4 the six gates, §5 the milestone list.
2. `out/prebake/STATE-physics.md` — one line per fire, E0→E6 with every number.
3. `out/prebake/E1_projection.md`, `E2_model.md`, `E3_gate.md`, `E4_gate.md`, `E4b_gate.md`, `E5_gate.md`, `E6_integration.md` — the evidence. `E5_diff.md` for per-cell rows.
4. `src/test_bench/scoring/traj_centerline_1_1.py` (thin: delegates to `arc_2d_centerline`), `src/test_bench/scoring/arc_2d_centerline.py` (the actual entry/crossing logic, `n_points` selection at line ~135), `src/test_bench/scoring/contract.py` (one schema, statuses `ok|no_calibration|few_points|no_fit|no_crossing|error`).
5. `src/dog_diving/detect.py` — YOLO-pose fine-tune, `conf=0.12` box, `max_det=1`, tailset/nose keypoints, accept on **keypoint** conf > 0.3, CLAHE, cached tracks.
6. `out/prebake/ab/e5_ctl.csv` — the baseline cells you will be trying to improve: columns `clip,n_points,base_in,baked_in,delta_in,base_px,baked_px,status`.
7. `PLAN-autodeselection.md` — for context only; its mechanisms are **closed** (see "what is dead").
8. **`C:\Users\harri\Downloads\Dog Diving Weekly Meeting Notes.pdf`** — the team's own weekly
   notes, to be mined for ideas this brief did not think of. It is 12.6 MB, so it is probably
   slide images or a scan: try `read_file` on the path first; if the extracted text is empty or
   near-empty, OCR it (`pymupdf` page rasterise → text layer, or the `ocr-and-documents` skill)
   and say in the memo which route you took and how many pages yielded text. Treat its content
   as **operator/team intent, not evidence** — an idea from the notes enters the ranking on the
   same terms as any other (a sentence about the world plus the measurement that would kill it),
   and it may not be adopted on the notes' authority alone. Record the page number for each idea
   you lift, and do not invent notes text: if a page is illegible, say so.

## Where the score stands (all measured, reproduce with the CSVs)

- **Cells.** 498 = 83 clips × 6 fit windows, `n_points ∈ {4, 6, 8, 12, 20, all}`. Baseline (A3+B5 on the shipped detector): **378 ok (378/498 = 75.90 %)**, 112 `no_crossing` (22.49 %), 8 `no_fit` (1.61 %). Unscored cells: **120/498 = 24.10 %**.
- **Error.** mean 15.420568 in over those 378 cells — i.e. ~1.29 ft of mean absolute distance error per scored cell.
- **Clips.** 37 clips score all 6 windows, 42 score some, **4 score none at any window**: `190832_camera1`, `193524_camera0`, `194259_camera1`, `200306_camera0`.
- **The ok-rate is monotone in window size** — this is the most useful fact on the page:
  `4 → 48/83 (57.8 %)`, `6 → 53/83 (63.9 %)`, `8 → 62/83 (74.7 %)`, `12 → 70/83 (84.3 %)`, `20 → 73/83 (88.0 %)`, `all → 72/83 (86.7 %)`.
  Longer windows need more points and score better, so the binding constraint is **point supply** (detection yield / assembly), not the crossing geometry. Any idea that claims otherwise has to beat this gradient.
- **Rows.** 1999 raw detection rows on the 83 clips; 1052 accepted; **175** technician-deselected (the target class for any auto rule).
- **Jumps.** The 83 clips are **45 distinct jumps**: 38 shot by both cameras (76 clip-cells units), 7 single-camera (42 cells, 28 ok). Nothing in the pipeline has ever fused the two views of one jump.
- **Ground truth.** 116 `ground_truth.json` across 118 `analyzed-clips/*` dirs; 17 clips carry no raw video (precision on those can only ever be geometric).

## What is dead — do not re-propose, do not re-tune

| lever | measured result | why it is dead |
|---|---|---|
| `x_ft` / any feet-based threshold (A1, A3's world term, B2, R3's world form) | 1351/1824 = 74.07 % of accepted rows outside [-1, 18] ft; 1740/1824 = 95.4 % outside the pool rectangle width; 1045/1824 = 57.3 % above the plane's horizon | `x_ft` is a z=0 homography output; above the horizon it is the back-intersection and sign-flips (102 pairs). Not a body position. |
| R1 forward-only | precision 14/56 = 25.0 %; fired 6/96 = 6.25 % on the must-not-remove run-up; Δ −0.6698 ± 0.2935 carried by one clip (LOO −0.387) | fails §4.1 precision and §4.5; removal set is 20 % run-up rows |
| R2 downward-only | precision 10/31 = 32.3 %; Δ **+0.3546** ± 0.4403 (wrong sign) | as above |
| R1+R2 | zeroes every scored cell of `195309_camera0` (baseline best 0.481 in) | §4.4 |
| R3 trainer-as-static-object | fires **0/1227** rows in world form (0.5 ft bar vs 1.723 ft measured jitter of a genuinely static object); px form 10/89 = 11.24 % precision on one clip | inert |
| R4 one-body-per-frame | premise absent: **0/772** stacked candidate frames | nothing to collapse |
| lowering the detector threshold to `.03` with rules (E4b) | A `.12` 304 cells / 16.328; B `.03` unfiltered 223 / 24.485; C `.03`+rules 258 / 23.096; **C−B = −1.195 vs MDE 1.199**; 90 dead cells; R1 fired **0/772** added rows at every rung 5–250 px/frame | dead heat against its own MDE, 46 cells below A; refusal clause fired |
| R5 window-closes-at-entry | 25 removals / 1052 = 2.4 %, precision 16/25 = 0.640; Δ −0.078294 ± 0.320199 (P(Δ<0) = 0.592); 3 dead cells; §4.5 12/17 no-raw clips byte-identical | integrated, **default OFF**, awaiting the operator's default-on decision. Do not flip it. |
| `prebake_ab.summarize` | carry-forward inverted (`(baked, base)` zipped as `(b, v)`) | use the corrected reducer in `out/prebake`; the plan's own 16.056233 was wrong (correct 15.986995 on the same 348 cells) |

Also retired: the "74.1 % out of corridor" anchor as evidence *about detections* (it is a
projection artefact), and the plan's "644/1741 = 37.0 % reversing" (does not reproduce: 3.4 %
with the sign test).

## Hard rules you inherit

1. `analyzed-clips/`, `planes/`, `out/prebake/copies/` are **read-only**. Re-verify each fire with
   `out/prebake/e0_sha_check.py` and stop if any moves: 116/116 detections sha, `analyzed-clips`
   598 files `fd429864df07e215`, `planes` 8 `e5eb2198d6227b37`, `copies` 417 `0e78dd955b2890d9`.
2. Never read the answer key as an input feature — labels, `ground_truth.json` and the judge's
   number are for **scoring only**. Reading them at inference is leakage, not cleverness.
3. A threshold expressed in pixels is not a physics constant. Convert to the physical unit, or
   say plainly that the rule is only pixel-calibrated.
4. Every numeric claim in your memo shows its arithmetic inline (numerator / denominator),
   because the reader checks it, not the prose.
5. Calibrate a rule against scene geometry and the subject's physics, never against "must agree
   with the incumbent fit" or "must remove <2 % of accepted".
6. Writes this session: `out/prebake/**` only. No edits under `src/`. Default-on flips: never.

## Your brief

Produce **8–14 ideas**, ranked, each one a single sentence about the world plus the measurement
that would kill it. Cover these axes at minimum — invent more if the evidence supports them:

- **A. Point supply (highest prior, because ok-rate is monotone in window size).** Where do the
  missing points actually go: detector misses, `max_det=1` collisions with the trainer, keypoint
  conf < 0.3 on the tailset, tracking gaps, frames outside the analysed range? Per-clip, quantify
  the headroom for each before proposing a fix.
- **B. Assembly and fit policy.** The 6 windows are scored independently today. Is a *policy*
  (choose the window by fit RMS / point count / crossing stability, or fit-then-extrapolate)
  a better scorer than reporting best-of-n? Note that `n_points=all` is not the winner (72/83 vs
  20's 73/83) — the curve is not monotone at the top, which needs an explanation.
- **C. Entry/crossing failure modes.** 112 `no_crossing` and 8 `no_fit` = 120/498. Which are
  genuinely no-crossing (dog landed outside the fitted centreline's reach, plane wrong) and which
  are fit failures the window choice caused? A contact-sheet would answer this and **cannot be
  built on this host** (0 images under `copies/`, no video) — so propose what could.
- **D. Two views of one jump (completely untapped).** 38 of 45 jumps have camera0 + camera1 with
  independent calibrations. Cross-view agreement is a *free* deselection signal (no labels), and
  disagreement is the honest uncertainty on the score. Propose the fusion rule and the check that
  would show it is better than one view.
- **E. Auto-deselection beyond the image-space rule family.** The rule family is exhausted (see
  the dead table). What is left that is physical rather than heuristic: chain-level continuity,
  cross-view triangulation consistency, motion-model residuals in a time-parameterised fit
  (careful: a quadratic fitted as `y = f(x)` ignores *when* each point occurred — parameterise
  `x(t), y(t)`), the dock-edge crossing constraint.
- **F. Evaluation design.** The 83-clip suite has carried every arm of E3–E6, so it is no longer
  a holdout. Propose a split (by jump, not by clip, so both views of a jump stay together), a
  MDE for a 6-cell-per-clip paired design, and a way to judge precision without frames.
- **G. Data-quality traps to fix before any lever is measured.** e.g. planes resolve by file
  mtime (83/83 clips read `camera0_11-7`, which does not exist), so saving one new plane silently
  re-points 44 clips.
- **H. The team's own notes.** Mine `C:\Users\harri\Downloads\Dog Diving Weekly Meeting Notes.pdf`
  for ideas not in A–G and for anything the team believes matters that the numbers above
  contradict — a belief the data refutes is a finding worth a line. Each lifted idea gets its page
  number, its sentence, and the same falsification test as everything else. If the notes propose
  something already in the dead table, say so plainly with the measurement that killed it rather
  than silently dropping it.

For each idea give exactly: **(1)** the sentence it asserts; **(2)** the class it must not touch
(the run-up is always valid; only a trainer falsely detected as a tailset is "standing on the
dock"; post-entry swim counts as a break because only the descent into the pool matters);
**(3)** the measurement that would falsify it, in counts with denominators, not adjectives;
**(4)** the predicted effect on `378/498` and mean `15.420568 in`, with a range; **(5)** cost —
runs, wall-clock, and whether it needs frames/video this host does not have; **(6)** the artefact
it would leave behind.

Then a one-paragraph verdict: the single idea you would measure first, and why it beats the
others given the point-supply gradient.

## Output

`out/prebake/BRAINSTORM-levers.md` — the memo, in the order above, with a ranking table at the
top (rank, axis, expected Δcells, expected Δmean_in, cost, blocker). Then a chat summary of
~15 lines: the ranking, the first idea, and anything you could not decide with the data at hand.
Do not implement, do not create a plan file, do not touch `src/`.
