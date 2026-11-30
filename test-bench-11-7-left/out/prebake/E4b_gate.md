# E4b — threshold pairing (`.03` + frozen A3+B5) on the 66 recall-eligible clips

Run 2026-11-25, artefact `out/prebake/E4b_metrics.json` (script `out/prebake/e4b_study.py`).
Read-only trees re-verified **before** the run: `analyzed-clips` 598 files sha `fd429864df07e215`,
`planes` 8 files `e5eb2198d6227b37`, `copies` 417 files `0e78dd955b2890d9` — unchanged;
`detections.json` 116/116 sha match. **No file outside `out/prebake/` was written.**

## Implementation of the three arms (stated, because the plan's wording needs one reading)

* **A** `.12` baseline — stored `detections.json` accepted rows, scored as-is.
* **B** `.03` unfiltered — every raw row with `tailset kp_conf > 0.30`, `box_conf > 0.03`, frame
  not technician-deselected (M5's own predicate), no rules pass. Cost-of-junk reference only (§3.1).
* **C** `.03` + frozen **A3** (old-row sentence, production feature path on the `.03` table) and
  **B5** (collapse, `radius 12 px / min_members 3 / min_frame_span 4`, applied to the rows the
  `.12` table does not carry — B5's target population, since as frozen it never touches an
  accepted old row). Nothing from the R family, no knob retuned.

Why C is implemented on the `.03` table and not through `new_evidence`: E4 measured the
attach-candidates path with A3+B5 only (`e4_ctl_raw`): 644 candidates, B5 collapsed 24, C4
rejected the rest, **0 added rows kept** and `detections.json` output byte-identical. That path
cannot express a low-threshold base, so it cannot measure the lever at all.

## Reproductions (the two locked numbers)

| arm | cell universe | n_scored | mean score_error_in | target |
|---|---|---|---|---|
| A `.12` | 66×6 = 396 | **304** | **16.328023** | 16.328 / 304 ✅ |
| B `.03` unfiltered | 396 | **223** | **24.484601** | 24.485 / 223 ✅ |
| C `.03`+A3+B5 | 396 | **258** | **23.096162** | gate 304 / 16.328 |

Arithmetic: A 304 scored of 396; B 223; C 258. Means are over each arm's scored cells.

## Gate clauses

| clause | result |
|---|---|
| `n_scored ≥ 304` | **FAIL — 258** (C recovers 40 cells B lacks, still 46 short of the 304) |
| mean `≤ 16.328` | **FAIL — 23.096** (+6.768 in) |
| window coverage up per camera | PASS vs A: median fit-window span camera0 11.5 → 27 frames, camera1 10.0 → 12.0. Not up vs B (camera0 31 → 27, camera1 12 → 12) |
| §4.1 precision on added-row removals | 505 removed, 498 outside the `.12` flight corridor → **98.61%** geometric bound (7 corner cases inside 5 px of the incumbent arc). Below 99%. §4.1's render-30-and-inspect evidence is **not executable on this host** (source videos are not local) — not certified |
| C beats B by more than the MDE | **FAIL, narrowly**: paired Δ = −1.194914 in (n=218 stable cells), sem 0.428077, MDE = 2.8×sem = **1.1986**; short by **0.005 in**. Bootstrap CI95 [−2.708, −0.203], p(Δ<0) 0.998 |
| §4.4 no ≤5-in clip loses its score | **FAIL — 38 of the 304 baseline cells** died, on 11 of the 20 clips whose baseline best-of-n ≤ 5 in; `191551_camera0` and `191638_camera0` lose every cell |
| §4.5 17 no-raw clips byte-identical | PASS — nothing written to `analyzed-clips/` (116/116 sha match after) |

C vs A on the 214 paired cells: **+5.593413 in** (sd 16.800271, sem 1.148443,
CI95 [3.343, 7.844]). Dead cells C vs A = 90, new = 44; dead vs B = 5
(e.g. `194059_camera0 n=8` died from a 2.92 in baseline cell), new vs B = 40.

Removal population: source 1,424 rows (B and C), of which 772 are rows A never carried.
C removed 505 = A3 **6** + B5 **499**; **0** of the 618 `.12`-accepted rows were removed.
So the frozen rules acted almost entirely through B5's blob collapse, and A3's 6 rows are the
same 6 raw rows `signature.json` already counted (`fires_raw` 6, `fires_accepted` 0).

## Refusal clause — the lever is dead

The clause asks whether the added rows are separable from flight rows by E2's R1 curve.
Measured on the added population itself (R1 primary form, per-clip trend sign, `step`):

| T (px/frame) | fires accepted | of | fires added | of |
|---|---|---|---|---|
| 5 | 6 | 618 | **0** | 772 |
| 10 | 3 | 618 | **0** | 772 |
| 15–60 | 2 | 618 | **0** | 772 |
| 120–250 | 0 | 618 | **0** | 772 |

No rung reaches anything like 60/60; the added rows do not fire the reversal feature at all
(0/772), while E2's 83-clip curve tops out at 2.1× lift for 94 burned accepted rows. No threshold
on this feature can select the added junk — the lever is **dead as measured**, not dead by
argument, and per the clause no rule was tuned per rung.

The 505 removed rows do buy something (B→C −1.195 in, +35 net cells), but the pair of numbers
that matters — 258 scored at 23.096 in vs 304 at 16.328 in — says the `.03` base never returns
to baseline quality, and §4.4's cell death is 38 baseline cells on ≤5-in clips.

## Verdict

**E4b FAILS.** `n_scored 258 < 304`; mean `23.096 > 16.328`; C−B `−1.195 < MDE 1.199`; §4.4
38 dead cells on ≤5-in clips; §4.1 precision 98.61% < 99% (geometric bound, render not
executable here). Refusal clause fires: threshold lowering stays rejected, M5's supersession is
moot, and the `.03` re-detect ships nothing. Next milestone per the plan's order is E5 (R5 own
config, per-clip diff — operator decides adoption).
