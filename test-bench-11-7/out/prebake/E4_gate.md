# E4 gate — R3 (trainer) and R4 (one body per frame), each A/B'd alone

Milestone: **E4** (`PLAN-physics-v2.md` §5). Date: 2026-11-25.
Artefacts: `out/prebake/E4_metrics.json` (study), `out/prebake/E4_ab.json` (paired reducer),
`out/prebake/E4_agreement.json` (production-path fire check), `out/prebake/E4_candidates.json`
and `out/prebake/E4_stationary_chains.json` (population probes).
Code: `src/test_bench/deselection/rules.py` (`r3`, `one_body_per_frame`, sentences),
`features.py` (chain duration / world span / behind / reaches-water, `CLIP_FPS`),
`apply.py` (`R3` old-row, `R4` candidate-side), `src/tests/test_bench_deselection.py` (43 pass).
Read-only trees re-verified before any work: 116/116 `detections.json` sha match; tree shas
`analyzed-clips fd429864df07e215`, `planes e5eb2198d6227b37`, `copies 0e78dd955b2890d9`.

Both knobs are **OFF** (`SHIPPING_R = {R1:False, R2:False, R3:False, R4:False}`). Nothing was
adopted. The bake was re-locked after the code edits: `e3_ctl --expect-baseline` → **changed
files 0**, mean 15.950722 (unchanged from before the edits; the `BASELINE-MISMATCH` label is the
pre-existing D0 constant drift 15.9507 vs 15.4206 recorded at E0, not an E4 delta).

## 1. Units and frame audit (before any threshold)

* **R3** is a *world* sentence (ft) about a **run** (M0's chain: frame gap ≤ 10, jump ≤ 40 px),
  read through the plane homography `px_to_world` — the same transform E1 convicted. E1's verdict
  is why the unit question is decisive here, and it is: the run's world span for a **genuinely
  static** object is **1.723 ft** (clip `192101_camera0`, frames 2–31, 10 detections, all
  deselected as stationary), against the plan's 0.5 ft bar — the bar sits **3.4× below** the
  projection jitter of the class it targets. A threshold under the measurement noise of its own
  target cannot fire, and it does not (below).
* **R4** is not a per-row quantity at all: it is a statement about *frames*. Its unit is the frame,
  its frame is the image, and its premise is that a frame can hold several detections.
* Durations come from `CLIP_FPS = 30.0`, measured (83/83 copies' `manifest.json`, `meta.fps`), not
  assumed.

## 2. Population (what the rules can even see)

`out/prebake/E4_candidates.json` and `E4_stationary_chains.json`, over the 83 validated clips:

| quantity | count | arithmetic |
|---|---|---|
| old rows | 1,227 | 1,052 accepted + 175 deselected (22 noise + 19 near-path + 45 motion + 89 stationary) |
| candidate (raw) rows | 772 | 66 clips carry a raw file; 17 do not |
| candidate **frames** | 772 | **0 frames carry ≥2 candidates** → 0/772 |
| old-table frames | 1 per frame, by schema | `apply._check_records` raises on a duplicate frame |
| stationary chains | 130 | run radius < 20 px **and** y-span < 20 px |
| chains ≥ 1 s long | **2** | `192101_camera0` f2–31 (10 rows, all stationary-labelled), `190401_camera0` f6–66 (61 rows, all accepted) |

## 3. Falsification first — what neither rule may remove

The class is measured **before** the target class, per the skill's §4.

| must-not-remove class | n | R3 world fired | R3 px fired | R4 fired |
|---|---|---|---|---|
| accepted rows that project behind the dock edge (the run-up, operator: "always valid") | 118 | 0/118 | 0/118 | n/a (candidate-side) |
| accepted rows inside the fit's span (the flight) | 996 | 0/996 | 0/996 | 0/772 candidate rows |
| the one long static chain that **is** a dog waiting on the dock (`190401_camera0` f6–66: span 0.185 ft, 2.033 s) | 61 | 0/61 | 0/61 | n/a |

So the plan's E4 clause — **zero flight rows removed by R3** — holds at 0/996, and the run-up
plateau count is **0** for both rules. Note which conjunct does the work: the waiting dog's chain
is static (0.185 ft) and long (2.03 s), yet it is *not* behind the dock edge, and that is why it
survives. Without that conjunct the rule would remove the operator's most protected class.

## 4. Target class and the firing table (all 1,227 rows, production path)

| class | n | R3 world | R3 px |
|---|---|---|---|
| accepted | 1,052 | 0 (0.0%) | 0 (0.0%) |
| des::legit_stationary (R3's target) | 89 | 0 (0.0%) | **10 (11.24%)** |
| des::legit_motion | 45 | 0 | 0 |
| des::legit_near_path | 19 | 0 | 0 |
| des::detector_noise | 22 | 0 | 0 |
| **precision bound** | — | 0/0 = undefined | **10/10 = 1.000** |
| recall on target | — | 0.0% | 10/89 = 11.24% (10/175 = 5.71% of all deselections) |

The 10 px-form fires are one chain: `192101_camera0`, frames 2–31, firing at frames
2, 9, 12, 13, 14, 15, 18, 23, 30, 31 (`E4_metrics.json → r3.px.fired_rows`), run radius 1.46 px
(x-span 2.9), duration 1.00 s, all members behind the dock edge, none inside the pool. They reproduce exactly through
`prebake_clip` (`E4_agreement.json`: 10 agreements, 0 written rejections) — the study and the bake
path agree, so the number is not a study artefact.

**The consequence that decides the milestone:** those 10 rows are *already deselected by the
operator*. R3 can only ever write on an **accepted** row, and it fires on 0 of 1,052. So R3's
removal count is 0 by construction, and no cell can move. Its value is automating his removals on
future clips, not shifting `mean_cf` on this corpus.

## 5. R4 — the premise has no instances

R4 asserts a frame can hold two dog positions. Measured: old table one row per frame (schema),
candidate set 772 rows over 772 distinct frames — **0/772 stacked frames**. In the R4 arm the
candidate accounting is candidates 644, B5 rejects 451, C4 rejects 193, **R4 rejects 0**, kept 0.
R4 cannot fire, so its arm is byte-identical to the raw control (`e4_ctl_raw`) — which is itself
byte-identical to `e3_ctl`, because every attached candidate was already rejected by B5/C4.

R4 as worded targets nothing that exists in the delivered data: B5's "blob problem" is a clump
across *different* frames (3 members, ≥4 frames, 12 px), not two detections in one frame.
An honest re-specification would have to say so in its sentence; that is E5's business, not a
silent retune here.

## 6. The A/B (corrected paired reducer, `E4_ab.json`)

Control `e3_ctl` = {A3, B5}, no new evidence; 58 train clips, 348 cells, 288 scored (60 unscored,
identical in every arm), 12 s per bake.

| arm | rules | control | removed | stable/dead/new | mean ctl → arm | paired Δ ± sem | boot CI95 | changed files | lost (base≤5 in) |
|---|---|---|---|---|---|---|---|---|---|
| `e4_r3w` | A3+B5+R3(world) | e3_ctl | 0 | 288 / 0 / 0 | 15.950722 → 15.950722 | 0.0 ± 0.0 | [0.0, 0.0] | 0 | 0 |
| `e4_r3` | A3+B5+R3(px) | e3_ctl | 0 | 288 / 0 / 0 | 15.950722 → 15.950722 | 0.0 ± 0.0 | [0.0, 0.0] | 0 | 0 |
| `e4_ctl_raw` | A3+B5 + candidates | e3_ctl | 0 | 288 / 0 / 0 | 15.950722 → 15.950722 | 0.0 ± 0.0 | [0.0, 0.0] | 0 | 0 |
| `e4_r4` | A3+B5+R4 + candidates | **e4_ctl_raw** | 0 | 288 / 0 / 0 | 15.950722 → 15.950722 | 0.0 ± 0.0 | [0.0, 0.0] | 0 | 0 |
| `e4_r4` | same, for reference | e3_ctl | 0 | 288 / 0 / 0 | 15.950722 → 15.950722 | 0.0 ± 0.0 | [0.0, 0.0] | 0 | 0 |

R4 is paired against `e4_ctl_raw` and not only `e3_ctl`: with the candidates present in one arm and
absent in the other, the `e3_ctl` pairing would credit R4 with the candidate evidence rather than
with the rule. Both pairings are reported above.

## 7. Gate verdicts

| gate | result |
|---|---|
| **§4.1** precision ≥ 99% on removals, mechanically on 30 rendered removals | **cannot certify.** There are 0 removals to sample (R3 writes on accepted rows: 0/1,052; R4: 0/772). The copies carry **417 JSON files and 0 images**, so no frame can be rendered on this host — the same constraint E3 recorded. The substitute is the label bound: R3(px) 10/10 = 1.000 on 10 rows, **one clip**; a 10-row, one-clip bound is not the plan's mechanical 30-sheet check. |
| **§4.2** removal rate | not binding (no removal rate is capped any more); measured rate 0/1,052 = 0.0%. |
| **§4.3** `mean_cf` strictly down on a stable cell set | **FAILS — arms are inert.** Δ = 0.0 exactly, 288 stable cells, 0 dead, 0 new, spread 0.0. Nothing was removed, so nothing could move. Stated plainly: this gate cannot be passed by a rule that reproduces removals the operator already made. |
| **§4.4** no clip with best-of-n baseline ≤ 5 in loses its score | **passes**: lost 0 in all four arms. |
| **§4.5** 17 no-raw clips byte-identical | **passes, strongly**: 0 changed files across all 58 train clips (11 of them no-raw; 17 no-raw across both splits), all four arms. |
| **§4.6** holdout scored once | not touched in E4. |
| **E4 clause** zero flight rows removed by R3 | **passes**: 0/996 in-span accepted rows (and 0/118 dock-side, 0/61 waiting-dog chain). |
| **E4 clause** run-up-plateau removals 0 for each rule | **passes**: R3 world 0, R3 px 0, R4 0. |

## 8. Plausibility blocks (skill template)

```
claim:      R3 cannot fire in the units its sentence states, because its 0.5 ft bar is below the
            homography's jitter on a static object (1.723 ft measured over 1 s).
quantity:   1.723 ft world span (largest axis) over 1.000 s; plane frame via px_to_world; n=10 rows
corridor:   bar 0.5 ft -> 0/1227 rows inside AND long AND behind AND dry (0.000); the one target
            chain is 3.45x over the bar
envelope:   n/a (no trajectory claim); p50/p95/p99 not applicable to a static run
must-not-remove: dock-side accepted 0/118, flight accepted 0/996, waiting-dog chain 0/61
aggregate:  removals 0/1052 accepted; cells 288 stable / 0 dead / 0 new; paired delta 0.0 +- 0.0
verdict:    cannot certify — world form inert by measurement; px form fires 10/10 (precision
            bound 1.000) on one clip but removes 0 accepted rows, so no score path exists
```

```
claim:      R4 (one body per frame) has no instances: no frame in either table holds two dog
            positions.
quantity:   0 stacked frames of 772 candidate frames; old table one row per frame by schema
corridor:   >=2 rows per frame -> 0/772 (0.000)
envelope:   n/a
must-not-remove: all 772 candidate rows (R4 rejected 0; B5 451, C4 193 rejected the rest)
aggregate:  removals 0; cells 288 stable / 0 dead / 0 new; paired delta 0.0 +- 0.0 vs e4_ctl_raw
verdict:    fails as stated — the premise does not occur in the delivered data; stays OFF
```

## 9. What E4 establishes

1. R3's plan sentence is unmeasurable in world feet on these 83 planes, and the measurement is
   arithmetic, not opinion: 1.723 ft of jitter against a 0.5 ft bar.
2. Read in image space, the same three conjuncts are precise (10/10) but cover 11% of one class
   on one clip and touch no accepted row — so R3's honest place is automation of the operator's
   own removals, and it cannot be judged by a score gate on this corpus.
3. R4 as worded has nothing to act on; B5's blob problem is cross-frame, and R4's sentence would
   have to say so before it could be measured.
4. Neither rule is adopted. Both stay declared and OFF for E4b, which uses the frozen rule set
   (A3, B5 and nothing from R).
