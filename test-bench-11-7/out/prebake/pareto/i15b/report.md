# I15(b) — single-view review flag · measured 2026-11-25 18:07–18:10 EST (cron fire 2)

**Verdict: PASS (survives as a review flag; fails as a removal rule). N26 replicates
to the digit.**

All numbers below come from two scripts run in this fire, over cached data only —
no detector, no video decode, no writes outside `out/prebake/pareto/`:

- `out/prebake/pareto/i15b/scan.py` → `out/prebake/pareto/i15b/metrics.json`
  reads `out/prebake/ab/e5_ctl.csv` (clip column, deduped → 83 clips) and
  `analyzed-clips/<clip>/detections.json` (83 files, 12,450 records).
- `out/prebake/pareto/i15b/aggregate.py` → `out/prebake/pareto/i15b/aggregates.json`
  reads only `metrics.json`.

## Definitions

- **frame-slot** = one (jump, frame index) pair on a double-camera jump; 38 paired
  jumps × 150 frames = **5,700 slots**. All 38 pairs have equal frame counts
  (`frame_len_mismatch: []`).
- **view sees** = that camera's record at that frame index has `tailset != null`.
- **detection row** = a record with `tailset != null`. The remaining records are
  null placeholders (one per frame per camera, no point, never accepted); there are
  **12,450 records but 1,227 detection rows** in the suite, and **0** deselections
  sit on a null row (`nullrow_deselected: 0`).
- **flag** = frame-slot where exactly one of the two views sees the dog.

## The flag, as measured

| quantity | value | source |
|---|---|---|
| suite | 83 clips, 45 jumps, **38 paired / 7 single-camera** | metrics.json `jumps` |
| frame-slots seen by both cameras | **294 / 5,700 = 5.16 %** | `frame_slots` |
| camera0 only | **460 / 5,700 = 8.07 %** | `frame_slots.cam0_only` |
| camera1 only | **81 / 5,700 = 1.42 %** | `frame_slots.cam1_only` |
| neither | **4,865 / 5,700 = 85.35 %** | `frame_slots.neither` |
| **flagged (single-view) slots** | **541 / 5,700 = 9.49 %** | `frame_slots.single_view_frac_of_slots` |
| detection rows: single-view / both-view | 541 / 588 (1,129 in paired jumps; 98 more in the 7 single-camera jumps) | `detection_rows` |

### Recall on the operator's 175 rows

| subset | rows | share |
|---|---|---|
| all operator deselections in the suite | 175 | 100 % |
| inside double-camera jumps | 148 | 84.6 % |
| **found by the flag** | **140** | **80.0 % of all 175; 94.6 % of the 148** |
| in single-camera jumps — **the flag cannot cover these** | **27** | **15.4 %** |
| in paired jumps but in a both-view frame — also missed | 8 | 4.6 % |

The 27 uncoverable rows: `192953_camera0` **14**, `191952_camera0` **6**,
`191116_camera0` **4**, `195014_camera0` **3**. One clip (192953) alone is 8.0 % of
the whole manual workload, and no cross-view signal exists for it — those clips
need either the teammate's camera or a different rule.

### Precision of the flag

| class | detection rows | deselected | rate |
|---|---|---|---|
| single-view (flagged) | 541 | 140 | **25.88 %** |
| both-view (not flagged) | 588 | 8 | **1.36 %** |

- **As a removal rule: precision 25.9 % (140/541)** — it would drop **401 accepted
  rows** to remove 140 the operator also removed, i.e. **2.86 accepted rows lost per
  true positive**, and it misses 35 of the 175 outright. Confirms the memo's
  instruction: flag, never filter.
- Relative risk **19.0×** (0.25878 / 0.013605).
- Per affected clip the flag is *not* a workload reduction: the 24 paired affected
  clips hold **441 detection rows, 413 of which are flagged (93.6 %)** — density is
  the point, not skipping. Median **17 flagged slots** per affected clip (range 4–37).

### Frames reviewed vs all frames

| review strategy | units examined | deselections found | units per true positive |
|---|---|---|---|
| every frame-slot on paired jumps | 5,700 | 140 | 40.7 |
| **flagged slots only** | **541 (9.5 %)** | **140 (80.0 %)** | **3.86** |
| every detection row, suite-wide | 1,227 | 175 | 7.0 |

So a flag-driven review queue examines **9.5 %** of frame-slots per 80 % of the
operator's class; the 10.5× saving is real **only against all frames**, because 85 %
of slots are empty. Against detection rows the saving is 2× (541 vs 1,129 on paired
jumps), and on the 24 clips that actually carry edits it saves almost nothing in row
count — it saves by *ordering*, putting a 25.9 %-density set ahead of a 1.4 % one.

## N26 verification

`BRAINSTORM-levers.md:88`, checked line by line against `metrics.json`:

| N26 claim | memo value | measured this fire | status |
|---|---|---|---|
| both cameras see the dog | 5.2 % | 294/5,700 = 5.16 % | confirmed |
| camera0 only | 8.1 % | 460/5,700 = 8.07 % | confirmed |
| camera1 only | 1.4 % | 81/5,700 = 1.42 % | confirmed |
| neither | 85.4 % | 4,865/5,700 = 85.35 % | confirmed |
| deselections in single-view frames | **140/175 = 80.0 %** | 140/175 = 80.00 % | confirmed |
| single-view frames as share of slots | **541/5,700 = 9.5 %** | 541/5,700 = 9.49 % | confirmed |
| deselection rate, single-view rows | **25.9 %** (140/541) | 25.88 % | confirmed |
| deselection rate, both-view rows | **1.4 %** (8/588) | 1.36 % | confirmed |
| relative risk | **18×** | **19.0×** (unrounded 19.02) | **rounding discrepancy** — the memo rounded both rates before dividing (25.9/1.4 = 18.5); on unrounded rates it is 19.0× |
| "a filter would delete ~4 accepted rows per true positive" (`:293`) | ~4 | **2.86** (401/140) | **corrected downward**; the flag is less harmful as a filter than the memo says, but 2.86 ≥ 1 still disqualifies it |

Also not stated in the memo: **27/175 (15.4 %) of the workload sits in the 7
single-camera jumps**, where the flag is undefined — its ceiling on today's suite is
80 %, not ~100 %.

## What this does and does not give

- Gives: a per-frame boolean, computed from the two `detections.json` files, that
  orders a review queue so 80 % of the operator's edits appear in 9.5 % of the
  frames — no new data, no model, no video.
- Does not give: any inch of accuracy, any reduction in *all* edits (it cannot see
  15.4 % of them), or a safe automatic removal (25.9 % precision).
- Blocker to shipping it as a UI default: the record has no field for it, and
  `src/` is read-only in this campaign. Implementation is a one-line addition in
  whatever builds the review list: `flag = xor(tailset_cam0_nonnull, tailset_cam1_nonnull)`
  on a paired jump.

## Next step

Item 3 (I15(a)/I5 selector sweep) next fire. For I15(b): no further bake needed —
the flag is measured; the only open question is a UI decision, and 192953's 14 rows
(8 % of the workload, single-camera) are out of its reach by construction.
