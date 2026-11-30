# NOSE PHYSICS PLAN — Iterative 15-Minute Assessment (`P0`, `M1`–`M10a`, `P2`, `P3`)

Self-contained runbook for `dockdogs-nose-physics-runner`. Each fire advances **exactly ONE step** from `out/prebake/pareto/nose_physics/NOSE-PHYSICS-STATE.json`.

## Frozen Baseline & Hard Invariants
- **Repo root:** `c:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7`
- **Python:** `..\test-bench\.venv\Scripts\python.exe`
- **Baseline (`configs/pipeline_v2.json`):** `traj_1_2` + `flight_run_drop` + `n_points=20` on 83 clips / 45 jumps (`38` paired, `7` single):
  - Single-clip: `74 / 83 ok`, mean `|d - gt| = 14.1426 in`, median `9.6918 in`, `25 <= 6 in`, `22 <= 5 in`, mean `|d - judge| = 17.6804 in`.
  - Two-view (`prefer_cam0`): `42 / 45 ok`, mean `|d - gt| = 8.898 in` (`gt0_ref`), median `5.337 in`.
- **Primary optimization metric:** `|d - gt|` (also log `|d - judge|` and `prefer_cam0` two-view metrics for completeness).
- **Read-only trees (NEVER modify):** `analyzed-clips/`, `planes/`, `out/prebake/copies/`, `out/live_jump_*/`.
- **Anti-leakage:** `ground_truth.json` is NEVER read at fit/selection/inference time. All learned parameters must be fit inside **jump-grouped 5-fold CV** (both cameras of a jump in the same fold).
- **Physics invariants:**
  1. Never apply `H⁻¹` to airborne keypoints (`57.3%` sit above the `py ≈ 300` horizon); compute angles/lengths in image space relative to projected pool-parallel vector $\hat{u}_{\text{pool}}$, normalized to jump direction (`82/83` right→left).
  2. Treat nose–tailset length $L(t)$ as a smooth deformable-body envelope (tuck/twist/turn), never a rigid constant.
  3. Model both **tailset-first** and **nose-first** water entry regimes.
- **Keep/Kill Pareto Gate (for every `M1`–`M10a` and `P2`):**
  - `KEEP` only if jump-grouped 5-fold CV strictly improves `|d - gt|` (paired common-cell $\Delta < 0$ with jump-cluster bootstrap support, or strict coverage gain with no error regression), **`0` lost `<= 5 in` clips**, **`0` new cell deaths** on valid baseline dives, and **`0.0 in` legacy `last_n` regression** vs `out/prebake/ab/e5_ctl.csv`.
  - Otherwise record `outcome: "KILLED"` + full metrics (numerator/denominator arithmetic, paired $\Delta$, CI95, `ok`, `<=5 in`, `<=6 in`, dead/new cells) in `NOSE-PHYSICS-STATE.json` and `out/prebake/pareto/nose_physics/<step>/report.md`, and leave `src/` unchanged.

## Step Queue (ONE step per fire)
1. **`P0_physics_audit`:** Read-only diagnostic over all 83 clips (`1,227` rows): compute $\hat{u}_{\text{pool}}$, $\theta(t)$, $\dot{\theta}(t)$, $L(t)$, $\dot{L}(t)$, tailset-first vs nose-first prevalence, correlations with `gt_in` / `d - gt`, and separation of `175` manual deselections vs `1,052` accepted rows. Write `p0/report.md` and `p0/metrics.json`.
2. **`M1_takeoff_angle_prior`:** Pool-parallel takeoff angle $\theta(t_0)$ + launch speed ballistic prior/regularizer on sparse/noisy fits.
3. **`M2_pitch_continuity_gate`:** Angular-momentum pitch continuity $|\Delta\theta/\Delta t|$ & reversed-heading ($\vec{b}\cdot\hat{u}_{\text{pool}} < 0$) frame filter/down-weight.
4. **`M3_length_continuity_envelope`:** Deformation-aware smooth $L(t)$ envelope & $\dot{L}(t)$ spike filter/down-weight.
5. **`M4_com_parabolic_fit`:** Center-of-Mass $\vec{p}_{\text{CoM}}(t) = (1-\alpha)\,\text{tailset}(t) + \alpha\,\text{nose}(t)$ parabola fit + entry-pose unprojection back to `tailset` ($\alpha$ CV-tuned).
6. **`M5_shared_curvature_fit`:** Shared-curvature ($a$) coupled `(tailset, nose)` quadratic fit to stabilize short/concave-up arcs.
7. **`M6_entry_style_cutoff`:** Dual-regime (tailset-first vs nose-first) deceleration + pitch-kink splash cutoff closing `flight_run_drop`.
8. **`M7_length_perspective_y`:** Apparent $L(t)/L(t_0)$ or $L_{\text{cam0}}/L_{\text{cam1}}$ perspective scale cue for lateral offset $\Delta Y$ in `cross_at_y`.
9. **`M8_physics_weighted_fit`:** Continuous physics-consistency weights (`tailset_conf`, `nose_conf`, $(\theta, L)$ smoothness) in `arc_2d_centerline._fit_weights`.
10. **`M9_pitch_parallax_cal`:** Low-DOF pitch-stratified entry-parallax trim inside jump-grouped 5-fold CV (`min_jumps >= 15`).
11. **`M10a_twoview_body_vector`:** Cached two-view body-vector consistency for `prefer_cam0` / `I1` triangulation conditioning & `I15b` triage.
12. **`M10b_redetect_candidates`:** Evaluate the Colab-synced `out/cand2/` (`83` clips, `max_det=2`), `out/track_v1/` (`5` clips, ByteTrack), and `out/nose_recover/` (`83` clips). Specifically test `M2`/`M3` body-vector physics (heading, pitch continuity, length continuity) as a **candidate selector** on multi-candidate `out/cand2/` frames—both against baseline `traj_1_2` and composed with **`M1` (`KEEP`)** / **`M5` (`KEEP`)** under 5-fold CV—and log `X5`, `I15(d)`, and `nose_only_recover=0` metrics.
13. **`P2_pareto_composition`:** Combine only `KEEP` methods from `M1`–`M10b` (if ≥2 kept; else mark `SKIPPED_NO_COMBO` with summary) under 5-fold CV.
14. **`P3_report_and_integration`:** Write final `NOSE-PHYSICS-REPORT.md`, wire `M1` (plus any other `KEEP` winners, including `M10b` if kept) behind an opt-in flag in `src/test_bench/scoring/` with unit tests + full `pytest src/tests/ -q` verification.

When all steps in `NOSE-PHYSICS-STATE.json` are `DONE`, emit `[SILENT]`.
