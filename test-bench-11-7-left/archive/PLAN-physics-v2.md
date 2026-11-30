# PLAN — physics-constrained deselection, v2

Supersedes `PLAN-autodeselection.md` §4–§6 for *rule content*; the record schema, hook points
and copy/rollback machinery in v1 §5 and §8 still stand.

## 0. Why v1 stopped

Three mechanisms (A/B/C), all three calibrated against the incumbent `accepted` set, so the
method could only re-derive the incumbent's mistakes:
- precision measured *on accepted* (≥99%), accepted-removal budget *≤2%* — yet 13 adjacent
  accepted pairs move >60 px/frame, 8 of them ≥119 px in one frame (1.5–2.5 ft in 1/30 s).
- the keep-gate (C) rewards agreement with the fit it is trying to repair; C5 additionally
  reads `ground_truth.json` (the scoring answer) at bake time — **C5 is discarded as leakage**.
- the D3 verdict came from `mean_cf` = 16.056233 against control 15.950722 (+0.1055) while the
  *scored* means were 15.925067 (C1) vs 15.950722 (control) and the paired per-cell Δ was
  −0.071 ± 0.168 (sem) on the 285 cells scored in both. **The aggregate does not reconstruct
  from its own cells; that must be fixed before any further verdict** (E0).
- 21 consecutive fires (07:55Z→16:13Z) produced no state change, 11 of them silent.

## 1. Label semantics — operator statement, 2026-11-25

Manual deselections are **physics breaks**, not phase errors:
1. the dog's path **reversing backwards** before moving forward again;
2. the **run-up is always valid** — never delete it;
3. the only "standing on the dock" case is **the trainer falsely detected as a tailset**;
4. **post-entry swim is a break too**: only the trajectory **descending into the pool** counts.

Consequences: recall is judged on this physical subset (noise + trainer + swim), not on the
full 97-row phase set; precision on removals is the primary gate.

## 2. Measured anchors (read-only, 2026-11-25)

| anchor | value |
|---|---|
| dominant image-x direction | 82/83 clips move right→left (fixed sign is wrong) |
| consecutive accepted pairs reversing >15 px against that direction | 644/1741 = 37.0% |
| accepted intra-flight speed | p50 17.0 / p95 41.8 / p99 70.0 px per frame |
| accepted pairs >60 px/frame | 13, in 10 clips (8 are single-frame ≥119 px) |
| manual deselections bracketed by accepted frames | 66/175 (64 before first, 45 after last) |
| accepted rows with `x_ft` outside a [-1, 18] ft corridor | 1351/1824 = 74.1% (median clip 86%) |
| pairs backtracking >0.2 ft in world x | 668/1741 = 38.4%, p10 −45.6 ft |
| labelled rows (M0 audit) | legit_stationary 131, legit_motion 48, noise 30, near_path 21, null 11 |

The `x_ft` rows are why every feet-based threshold in A1/A3/B2 is currently suspect.

## 3. Rules (image space unless stated)

- **R1 forward-only** — a detection whose x opposes the clip's own trend (median dx over a
  5-frame window) by more than `T=15 px` is a body moving backwards. Target: class 1.
- **R2 downward-only** — before the apex image y must not increase; after it must not
  decrease, more than `T_y=10 px`. Target: class 4 (post-entry swim).
- **R3 trainer** — static (world Δ < 0.5 ft over ≥1 s), behind the dock edge, and on no chain
  that reaches the water: a different object, not the dog. Target: class 3.
- **R4 one body per frame** — a frame contains one dog position; stacked duplicates collapse
  to the chain member nearest the model. Targets B5's blob problem.
- **R5 window closes at water entry** — the fit window ends at the frame where descent ends.
  Changes trajectory semantics: own config, own gate, operator decision before adoption.

Every rule stores its sentence verbatim in `auto.sentence` (v1 house style) and names the
physical class it targets.

## 3.1 Standing assumption (operator, 2026-11-25)

**Lowering the detection threshold is never a valid strategy on its own.** It is only valid
paired with automatic deselection. No arm may be scored with a lowered threshold and no rules
pass in the same arm; an unfiltered low-threshold arm exists solely as the "cost of junk"
reference and may never be the basis of a decision. (This supersedes M5's `box-conf REJECTED`
verdict, which was measured on an arm containing no rules pass.)

## 4. Gates

1. **Precision ≥99%** on removals, judged mechanically: the job renders 30 sampled removals
   onto their frames, inspects them, and keeps the contact sheet as evidence.
2. **Any removal rate allowed** — this supersedes the ≤2% accepted-removal budget.
3. **`mean_cf` strictly down**, computed on a *stable* cell set (E0 fixes the carry-forward
   arithmetic; cell-death is a failure, never re-entered at baseline).
4. No clip whose best-of-n baseline is ≤5 in may lose its score.
5. The 17 no-raw clips stay byte-identical.
6. Holdout scored **once**, never iterated.

## 5. Milestones

**Order: E0 → E1 → E2 → E3 → E4 → E4b → E5 → E6. Do not skip E4b.**

- **E0** — reconcile `mean_cf` with its cells (read-only): reproduce 16.056233 from the CSVs or
  declare the aggregate wrong and fix it. Gate: a written arithmetic trace. No rule work before.
- **E1** — resolve `x_ft`: audit all 83 plane docs/extents per camera against the corridor.
  Gate: verdict + the 74% explained. Output `out/prebake/E1_projection.md`.
- **E2** — robust image-space model (x(t), y(t) via RANSAC) + R1/R2 statistics over all 1,999
  rows. Gate: per-class table — deselections explained vs accepted rows fired on. No writes.
- **E3** — R1+R2 as knobs + unit tests + A/B. Gate: §4.1–4.4.
- **E4** — R3+R4 separately A/B'd. Gate: §4.1–4.4 and zero flight rows removed by R3.
- **E4b — threshold pairing (M5 re-opened, §3.1).** Same 66 recall-eligible clips, cell set fixed
  to the `.12` baseline's 304. Three arms, each scored with the *frozen* E3/E4 rule set unchanged:
  **A** `.12` baseline; **B** `.03` unfiltered (must reproduce mean 24.485, n 223 — the cost-of-junk
  reference only); **C** `.03` + rules. Gate: `n_scored ≥ 304`, mean `≤ 16.328`, window coverage up
  per camera, §4.1 precision on added-row removals, and C must beat B by more than the MDE.
  **Refusal clause:** if E2's separability curve shows the added rows are indistinguishable from
  flight rows (no feature reaches ~60/60), report the lever dead *with that measurement* and stop
  — do not tune rules per rung. Coverage is geometric (dock-edge crossing → descent end), so the
  17 no-GT clips are precision/coverage units; they carry no inch score. Cell death is a loss,
  never re-entered at baseline.
- **E5** — R5 own config; per-clip diff table. **STOP: operator decides adoption.**
- **E6** — integration behind a flag, default OFF. **STOP: default-on is asked, never assumed.**
  Revert of any milestone = `git checkout` of the touched files + the copies dir is untouched.

## 6. Job contract

1. Every fire writes `out/prebake/NEXT.json` = `{milestone, next_action, blocked_on}`.
2. The `monitor` prints `milestone|next_action|blocked_on`; identical output ⇒ the agent is not
   run at all. A no-op tick is therefore impossible by construction.
3. Blocked on a decision ⇒ deliver one message, then pause self
   (`cronjob action=list` → find `prebake-physics (15m)` → `action=pause`). Never re-ask.
4. A fire that leaves no measured artefact is a **failed run** and is reported as failed.
   "BLOCKED, verification-only" is not an acceptable outcome.
5. Show the arithmetic of every numeric claim inline (counts, numerator, denominator) — the
   model tier is Flash, so a wrong mean must be visible, not argued.
6. Writes limited to `out/prebake/**` plus, from E3 on, `src/test_bench/deselection/{rules,
   features,apply}.py`, `src/tests/test_bench_deselection.py`, and this plan's progress notes.
   `analyzed-clips/`, `planes/`, `copies/` are read-only; sha re-verified each fire.

## 7. Progress

Append one line per fire to `out/prebake/STATE-physics.md`: timestamp, milestone, artefact,
gate result, next_action. No prose essays.
