# E3 — R1 + R2 as knobs, both OFF, and the A/B that decides whether they may ship

`PLAN-physics-v2.md` §5 E3. Gate = §4.1–§4.4. Interpreter `../test-bench/.venv/Scripts/python.exe`
(py3.11). Reproducers: `out/prebake/e3_study.py` (per-class firing through the production rule
path), `out/prebake/e3_reducer.py` (the corrected paired reducer), `out/prebake_ab.py --config-id
e3_*` (the bakes). Artefacts: `E3_metrics.json`, `E3_ab.json`, this file.

Read-only trees re-verified this fire, before any write: 116/116 `detections.json` sha match;
`analyzed-clips` 598 files / tree sha `fd429864df07e215`; `planes` 8 / `e5eb2198d6227b37`;
`out/prebake/copies` 417 / `0e78dd955b2890d9` — all three identical to E2's recorded tree shas.
No write outside `out/prebake/**` and the three E3-permitted `src/` files + its test file.

## 0. What was added (the milestone's product)

* `src/test_bench/deselection/rules.py` — `R1`, `R2` sentences stored verbatim in
  `RULE_SENTENCES`; `DEFAULT_R = {"R1": {"t_px": 15.0, "window": 5, "form": "window"},
  "R2": {"t_y_px": 10.0}}`; `r1`/`r2`/`r_decisions`/`R_RULES`; `SHIPPING_R = {"R1": False,
  "R2": False}` with the E2 measurements in the docstring.
* `src/test_bench/deselection/features.py` — `_clip_kinematics` + `_apex_frame`: per-row step
  into the row (`v_x_px`, `v_y_px`), the clip's own median trend over accepted steps
  (`trend_px`), the window deviation the plan's sentence needs (`v_x_dev_px`), and the apex side
  (`apex_side`) from a **time-parameterised** `py(t)` quadratic (the skill's `y = f(x)` pitfall).
* `src/test_bench/deselection/apply.py` — `OLD_ROW_RULES` gains `R1, R2` (so a config can name
  them), `_knobs` reads `DEFAULT_R`, `decide_row` dispatches `R_RULES`.
* `src/tests/test_bench_deselection.py` — 6 new tests, 29 passed in 7.21 s
  (`R.RULES`-sentence completeness, R1 bar/side/abstain, R1 `form="step"`, R2 side/sign/bars,
  sentences verbatim, ship-off + config-may-enable, step features from consecutive rows).
* A/B arms: `out/prebake/configs/e3_{ctl,r1,r2,r1r2}.json`; the no-op lock holds —
  `e3_ctl` (A3+B5) reproduces the pre-existing control **exactly**: 288 scored / 348 cells,
  mean 15.950722, 0 files changed.

## 1. Units and coordinate audit

`trend_px` and the step velocities are **image-space px per frame** (`px`, frame index at
30 fps), direction derived **per clip** from the median over accepted steps — never a fixed +x.
Measured: 80/83 clips trend leftward, 3 at |trend| ≤ 0.06 px/frame (stationary, sign undefined,
so `_sign` returns 0 and both rules abstain). No world-plane quantity enters either rule: E1
showed `x_ft` cannot be certified as a body position, so R1/R2 are deliberately image-space and
their thresholds are **px-calibrated, not physics constants** — that is the honest label.

## 2. Must-not-remove, measured first (skill §4)

Population = the table the bake actually touches: the 83 D0 copies, old rows only,
**1227 rows = 1052 accepted + 175 deselected** (sums exactly). Note the reconciliation with E2:
E2's 1999 rows included **772 raw candidate rows** (`source=raw`, all `accepted:true`); the bake
with `new_evidence=null` never sees those, so E2's denominators are **not** reused below.

Run-up without a reference (the reference's `phase=pre` is empty on this table): the dock is a
py plateau, so launch = first accepted row more than 8 px above the median py of the clip's first
five accepted rows; every accepted row before it is run-up.

| class | n | R1w | R1s | R2 |
|---|---|---|---|---|
| **MUST-NOT-REMOVE::runup_plateau** | 96 | 6 = 6.25 % | 1 = 1.04 % | 3 = 3.12 % |
| accepted::ALL | 1052 | 42 = 3.99 % | 12 = 1.14 % | 21 = 2.00 % |
| accepted::in | 996 | 37 = 3.71 % | 11 | 21 |
| des::ALL | 175 | 14 = 8.00 % | 9 = 5.14 % | 10 = 5.71 % |
| des::phase=post (swim) | 36 | 6 = 16.67 % | 3 = 8.33 % | 4 = 11.11 % |
| des::cause=detector_noise | 22 | 3 = 13.64 % | 2 | 3 = 13.64 % |
| des::cause=legit_near_path | 19 | 3 = 15.79 % | 1 | 3 = 15.79 % |
| des::cause=legit_stationary | 89 | 7 = 7.87 % | 5 | 3 = 3.37 % |
| des::cause=legit_motion | 45 | 1 = 2.22 % | 1 | 1 = 2.22 % |

The rule fires on the class it must not remove at **6.25 %**, higher than on all accepted rows
(3.99 %) and only 1.28× below its target rate (8.00 %). That is the falsification, measured
before the target was looked at.

Consistency with the bake itself: for every clip with ≥1 fire, `r_decisions` and
`prebake_clip().decisions` produce the identical frame→rule map (checked in `E3_metrics.json`
`consistency_vs_bake`; the 3-clip sample contains a clip with 2 fires).

## 3. Gate

### §4.1 Precision ≥ 99 % on removals — **FAIL**

```
claim:      R1/R2 removals are physics breaks; measured precision must be ≥99%.
quantity:   R1w 14 breaks vs 42 accepted removals; R2 10 vs 21 (image px, copies table).
corridor:   px/frame step bar 15 (R1) / 10 (R2); rows 1227/1227 inside the 960x600 frame.
envelope:   |v_x| px/frame accepted rows (n=985) p50/p95/p99 = 15.35 / 39.30 / 166.41,
            into-deselected (n=159) 1.38 / 53.07 / 476.66; beyond 3x the accepted p95 (117.9):
            11/985 = 1.12% accepted vs 5/159 = 3.14% deselected. R1's 15 px bar sits at 0.98x the
            accepted p50 — it is a typical-speed bar, not an outlier bar, which is why it fires on
            legitimate rows.
must-not-remove: run-up plateau 96 rows -> R1w 6 (6.25%), R2 3 (3.12%) firing.
aggregate:  precision bound R1w = 14/(14+42) = 14/56 = 25.00%; R2 = 10/(10+21) = 10/31 = 32.26%.
verdict:    FAIL — 25.0% / 32.3% against a 99% bar; and of the 30 rows R1 actually removed in
            the A/B, 6 (20.0%) are run-up rows the operator says are always valid; R2 removed
            3/14 (21.4%) run-up rows. Union arm 7/38 = 18.4%.
```

The contact sheet the gate asks for was **not rendered**: `analyzed-clips/` and
`out/prebake/copies/` carry JSON only, and the source `.mp4`s live on the Jetson
(`/home/dogdiving/.../data/clips/`), reachable only by password ssh. It is not needed for this
verdict: the run-up count above is a direct contradiction of the operator's semantics, and no
pixel inspection can convert a 25 % precision into 99 % without reclassifying 55 of 56 removals.

### §4.2 Removal rate (any rate allowed) — informational

R1 30/765 = **3.92 %** of the train's accepted rows; R2 14/765 = 1.83 %;
R1+R2 38/765 = 4.97 % (765 = accepted rows in the 58 train copies).

### §4.3 `mean_cf` strictly down on a stable cell set — **FAIL (all three arms)**

Corrected paired reducer (`e3_reducer.py`; never `prebake_ab.summarize`): stable cell = scored in
both control and arm; dead = scored in control, unscored in arm (a failure, never carried);
paired Δ = mean(arm − control) over stable cells.

| arm | removed | cells changed | stable | dead | new | Δ ± sem (sd) | CI95 | clip-boot CI95 | P(Δ<0) |
|---|---|---|---|---|---|---|---|---|---|
| e3_r1 | 30 | 24 clips | 287 | **1** | 3 | −0.6698 ± 0.2935 (4.9715) | [−1.245, −0.095] | [−1.514, −0.033] | 0.983 |
| e3_r2 | 14 | 9 clips | 288 | 0 | 0 | +0.3546 ± 0.4403 (7.4729) | [−0.508, +1.218] | [−0.299, +1.385] | 0.217 |
| e3_r1r2 | 38 | 25 clips | 286 | **2** | 2 | −0.6350 ± 0.2944 (4.9786) | [−1.212, −0.058] | [−1.483, +0.006] | 0.974 |

Fails as stated: R1 and R1+R2 lose cells (191230_camera0 / n=6, control 0.2723 in →
`no_crossing`; R1+R2 also 195309_camera0 / n=20, control 0.4813 in); R2's mean goes **up**,
so "strictly down" is not satisfied.

And the −0.67 is not solid even before the cell death: removing a 0.2723-in cell and adding
three cells (195309_camera0/12 = 38.82 in, 195818_camera1/12 = 10.40, /8 = 10.68) means the
control mean over the 287 stable cells is 16.00535, not its own 15.950722 — the delta is taken
on a set that changed membership. **42.6 % of the whole −192.24 cell-sum comes from one clip**
(195818_camera1: 2 stable cells at −40.93 each = −81.86); leave that clip out and 285 cells give
(−192.24 + 81.86)/285 = **−0.387**, P(Δ<0) unmeasured at that point. A 2-cell artefact in one
clip is not evidence a rule works.

### §4.4 No clip with best-of-n baseline ≤ 5 in may lose its score — **FAIL for R1+R2**

R1: 0 lost. R2: 0 lost. R1+R2: **1** — 195309_camera0 (base best 0.481 in) has 0 scored cells
after the union's removals. R1 alone kept the clip but *gained* a cell there at 38.82 in.

### §4.5 The 17 no-raw clips stay byte-identical — holds

No arm reads the raw source (`new_evidence: null`); 0 rows added in every arm; the only diffs on
disk are `accepted:false` + an `auto` block on the 30/14/38 rejected rows, in 24/9/25 clips.

## 4. Verdict

**E3 gate FAILS; R1 and R2 stay OFF (`SHIPPING_R` both `False`) and the milestone is complete as
a measurement.** Both sentences are implemented, unit-tested, stored verbatim, default-off, and
configurable; the A/B was scored with a corrected paired reducer that recomputes every number
from the cells. The measured reason to keep them off is not a tuning problem: the rules fire on
the run-up they must never touch (6.25 % / 3.12 % of it), their removals remove run-up frames
(6/30 and 3/14), precision at the observed firing rates is 25.0 % / 32.3 % against a 99 % bar,
and the only arm that moves the mean down also kills cells and loses a ≤5-in clip.

Open, not re-asked: the one-line `prebake_ab.py::mean_cf` call-site swap (E0 §6) is still outside
this job's write allowance; the workaround (own reducer) is what produced the numbers above.
