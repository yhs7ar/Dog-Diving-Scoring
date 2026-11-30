# ROADMAP-v2 — autonomous execution progress

This file is the single source of truth for the scheduled job that executes
`ROADMAP-v2.md`. Update it at the end of every run.

## Baseline (measured 2026-11-24)
- `traj_1_2` (unconstrained 1.0 fit + centerline entry + concave-up reject):
  **15.42 in** mean score error, 90.8% accuracy, 18.95 px — current best.
- Suite: 83 clips × 6 n_points (`last_n`), config `out/suite_traj_1_2.json`.
- Manual-work backup target:
  `G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy\manual-work-backups\`.

## Milestone status

| # | Milestone | Status |
|---|---|---|
| M0 | Deselection audit (`out/deselected_audit.csv` + count table) | done |
| M1 | Selection sweep (all 5 selections) | done — no default change (ransac/top_kp_conf rejected; flight_run_only flagged for M4) |
| M2 | Recency + confidence weighting (fit options) | done — swept, rejected adoption (no default change; `fit_weight` knob retained) |
| M3 | Residual-based rejection | done — rejected (RMS does not predict error; sparse-tail failures are low-RMS coherent dock-holds) |
| M4 | Flight-run selector | done — `flight_run_drop` added (opt-in, not default); passes holdout gate (−0.64 in holdout mean) |
| M5 | Lower kp_conf floor + camera floor (Colab re-detection) | done — **NO-OP + box-conf REJECTED**: `kp_conf` is post-hoc (never reaches the model) → floors 0.25/0.20/0.15 byte-identical (0 clips change); a Colab T4 box-conf re-detect (66 clips, one pass @0.03) recovers recall 9.9→21.6 pts/clip (2.2×) but adds spatial junk → **+8.2 in** mean (16.33→24.49). Both levers dead → **box-conf RE-OPENED 2026-11-25** as a paired arm (`PLAN-physics-v2.md` §E4b): the +8.2 in arm contained no rules pass. `kp_conf` stays dead. |
| M6 | Time-domain 2-D fit | done — rejected as default (worse on 83-clip suite); `traj_time_2d` kept as opt-in method |

## Run log
<!-- append one entry per scheduled run: date, milestone, measured numbers, decision -->

### 2026-11-24 — M0 Deselection audit (D1) — DONE (gate passed)
- **Deliverable:** `out/deselected_audit.csv` (241 deselected pts / 40 clips) + `out/audit_deselection.py`.
- **What changed:** nothing in scoring — added the audit script + CSV only.
- **What measured** (geometric classifier, no frame images inspected; run chaining = frame gap ≤10 AND ≤40 px jump; coherent = n≥3 AND time-domain track RMS ≤20 px):

  | cause | n | % |
  |---|---|---|
  | detector_noise (isolated + far from any track) | 30 | 12% |
  | null_detection (excluded frame, no keypoints) | 11 | 5% |
  | low_conf (tailset kp_conf < 0.5) | 0 | 0% |
  | legit_near_path (brief, within 40 px of the dog's path) | 21 | 9% |
  | legit_stationary (coherent, no motion — dock/water hold) | 131 | 54% |
  | legit_motion (coherent — run-up / jump / swim) | 48 | 20% |

  → **noise 41 (17%) vs legitimate 200 (83%)**. Phase: pre_flight 119 / in_flight 11 / post_flight 58 / no_flight_run 53. Camera: 211 camera0 / 30 camera1.
- **Key finding:** `tailset kp_conf` is NON-discriminating — noise median 0.948 (0.70–0.98) vs legit 0.95–0.97. Confidence gates (D2/M5) cannot separate noise from legit; the signal is geometric (coherence/track/proximity), so M3 (residual rejection) and M4 (flight-run selector) are the high-value work.
- **Drift note:** plan §1C wrote "28 clips / 175 pts"; current state is 40 clips / 241 pts (more deselection since). Fine causes (handler vs wrong-keypoint vs occlusion) need visual frame inspection — CSV carries geometric cause + phase + region + conf for a human to annotate.
- **What's left:** M1 selection sweep (T4).

### 2026-11-24 — M1 Selection sweep (T4) — DONE (gate passed, no default change)
- **Run:** `analyzed-clips/results/2026-11-24T18-30-10.json` — 83 clips × 5 selections × 6 n_points (`traj_1_2`), 1927 scored cells. Config `out/suite_selection_sweep.json`; analysis `out/selection_sweep_analysis.py`; holdout split persisted `out/holdout_split.json` (train 58 / holdout 21, stratified camera×tertile, seed 20261124 — reuse for M2+).
- **What changed:** nothing in scoring. Added the analysis script + persisted the holdout split.
- **What measured** — per-selection mean score_error_in (all n_points, 83 clips; baseline `last_n` = 15.42 reproduced exactly, sanity ✓):

  | selection | mean | median | max |
  |---|---|---|---|
  | `all` / `last_n` | 15.42 | 9.88 | 97.52 |
  | `flight_run_only` | **15.12** | 9.74 | 97.52 |
  | `ransac_inliers` | 15.96 | 10.91 | 169.41 |
  | `top_kp_conf_n` | 18.41 | 12.36 | 356.76 |

  Fixed n_points=8 per-tertile table (the shippable cell; tertiles by best `last_n` err: ≤2.34 / ≤16.13 / >16.13):

  | selection | T0 easy | T1 mid | T2 hard |
  |---|---|---|---|
  | `last_n` (=`all`) | **4.65** | 10.43 | 30.77 |
  | `flight_run_only` | 4.68 | **10.09** | 29.65 |
  | `ransac_inliers` | 6.12 | 10.58 | 29.67 |
  | `top_kp_conf_n` | 10.58 | 11.74 | **28.23** |

  Holdout (21 clips) fixed-config: `last_n`@8 10.60 → `flight_run_only`@8 **10.09**; §4 no-regress check = 0 clips regress from ≤2 in past 15 in.
- **Decision (reject all adoption; keep `last_n` default):**
  - `ransac_inliers` **REJECTED** — worse mean/median, max degrades 97→169 in. The plan's §T4 expectation (robust fit helps sparse clips) is **wrong**: RANSAC strips points the centerline crossing needs.
  - `top_kp_conf_n` **REJECTED** — worse at every fixed n_points, catastrophic 356-in max, +5.9 in on easy clips (only helps T2). Confirms M0: `kp_conf` is non-discriminating.
  - `all` **redundant** — output identical to `last_n` (`_select` caps `all` to the last-n points). Code smell, noted, not changed (out of M1 scope).
  - `flight_run_only` **flagged, not adopted** — consistent modest win (−0.3..−0.7 in; best overall, wins T1/T2) and passes all §4 criteria, but the M1 gate scopes adoption to ransac/all and the flight-run selector is M4's explicit job (D3 will replace longest-run with a motion heuristic). M4 starts from this measured baseline.
- **Perf note for future sweeps:** `ransac_inliers` (RANSAC `robust_parabola`) is ~1.28 s/clip × 6 configs = ~11 min of the 12-min suite; the 6 ransac cells recompute identical inliers. Not optimized (parent module, VERBATIM).
- **What's left:** M2 recency+confidence weighting.

### 2026-11-24 — M2 Recency + confidence weighting (T1/T2) — DONE (swept, rejected adoption)
- **Run:** `analyzed-clips/results/2026-11-24T18-57-48.json` — 83 clips × 8 weight schemes × 6 n_points (`traj_1_2`, `last_n`), 48 configs. Config `out/suite_m2_weights.json`; build `out/build_m2_config.py`; analysis `out/m2_weight_sweep_analysis.py` (reuses `out/holdout_split.json`).
- **What changed (plumbing, all opt-in; default is byte-identical):**
  - `dog_diving/trajectory.py` + `dog_diving/traj_centerline_1_1.py` — `fit_centerline(...)` gains a `weights=None` kwarg; when set it swaps the fork's `np.polyfit` for a weighted least-squares parabola (`_weighted_parabola`, `np.linalg.lstsq` on the sqrt-scaled design matrix) under the same gates + walk. `None` → the exact 1.0/1.1 path (baseline reproduced exactly).
  - `test_bench/scoring/arc_2d_centerline.py` — `_fit_weights(sel, scheme, param)` + `FIT_WEIGHT_SCHEMES`; reads `config["fit_weight"]`/`fit_weight_param`, records `fit_weight` in the result. Schemes: `recency_linear` (w=i+1), `recency_exp` (w=exp(λ(rank-(n-1)))), `recency_hard` (w=1 last k=n/2, eps else), `conf` (w=kp_conf), `conf_recency` (kp_conf·(i+1)); every weight floored at 1e-9.
  - `test_bench/suite.py` — `_errors_for` now passes every config key except `method` through to the method (so `fit_weight` rides along; `frame_size` still from the clip).
- **What measured** — overall mean/median/max score_error_in (83 clips × 6 n_points, matches the 15.42 baseline definition):

  | scheme | mean | median | max |
  |---|---|---|---|
  | uniform (baseline) | **15.42** | 9.88 | 97.52 |
  | recency_linear | 15.05 | 10.39 | 91.51 |
  | conf_recency | 15.06 | 10.39 | 91.80 |
  | recency_exp λ=2.0 | 15.33 | 10.39 | 152.94 |
  | conf | 15.42 | 9.98 | 102.73 |
  | recency_exp λ=1.0 | 16.12 | 10.56 | 98.94 |
  | recency_hard k=n/2 | 16.24 | 9.30 | 116.13 |
  | recency_exp λ=0.5 | 16.38 | 10.40 | 92.17 |

- **Decision (reject all adoption; keep `fit_weight` as an opt-in flag):** the only mean-improvers are `recency_linear` (−0.37) and `conf_recency` (−0.36), and both violate §4.3 rule 4 — they break the currently-good clip `195309_camera0` (baseline 0.48 in at n=20 → **15.43 in** recency_linear, 15.14 conf_recency). `conf` is a no-op (kp_conf non-discriminating — confirms M0/D1). `recency_hard` passes no-regress but is overall *worse* (16.24). `recency_exp` λ=2.0 is marginal (−0.09) but breaks `192503_camera0`. Net: recency weighting amplifies the last detection, which is clean on easy clips and gets dragged wrong; the mean win is not worth breaking a known-good clip, so the §4.3 gate rejects it.
- **What's left:** M3 residual rejection (T5) — generalise the concave-up gate to an RMS threshold, which targets the sparse-clip errors (97.5/81.7/66.4) without touching the fit's point weighting.

### 2026-11-24 — M3 Residual rejection (T5) — DONE (REJECTED: premise falsified by measurement)
- **Run:** `analyzed-clips/results/2026-11-24T19-21-18.json` — 83 clips × 6 thresholds (`resid_reject_px` off/5/10/15/20/25) × 6 n_points (`traj_1_2`, `last_n`), 36 configs. Config `out/suite_m3_resid.json`; analysis `out/m3_resid_sweep_analysis.py` (reuses `out/holdout_split.json`).
- **What changed:** `test_bench/scoring/traj_1_2.py` — the concave-up gate is generalised to a `reject_reasons` list; a new opt-in `config["resid_reject_px"]` knob (default `None` = off, byte-identical baseline) additionally refuses any fit whose `rms_px` exceeds the threshold, regardless of sign of `a`. `test_bench_scoring.py` gained `test_traj_1_2_residual_reject_opt_in` locking the default-off behaviour.
- **What measured** — mean/median/max score_error_in by threshold, train vs holdout (baseline `off` = 15.42 full-set, reproduced exactly):

  | th | train mean | train max | holdout mean | holdout max | cells rejected |
  |---|---|---|---|---|---|
  | off (baseline) | 15.95 | 81.66 | 13.72 | 97.52 | — |
  | 5 | 15.69 | 81.66 | 13.67 | 97.52 | 40 |
  | 10 | 15.50 | 81.66 | 13.72 | 97.52 | 3 |
  | 15 | 15.50 | 81.66 | 13.72 | 97.52 | 3 |
  | 20 / 25 | 15.95 | 81.66 | 13.72 | 97.52 | 0 |

  Full-set mean: off 15.42 → th=10 **15.07** (−0.35, best case); **max error is UNCHANGED (97.52) at every threshold.**
- **Why it fails (the T5 premise is wrong):** the sparse-tail failures are NOT high-RMS. Their residual RMS is 0.4–3.6 px (`190832_camera0` 97.5-in error has rms **2.7**; `192953_camera0` 81.7-in → rms **0.8**; `195725_camera1` 70.1-in → rms **0.4**). They are *coherent* points on the wrong location (dog standing on the dock), not "few noisy points fitting a nonsense parabola". Suite-wide `pearson(rms_px, score_error_in) = 0.048` — residual RMS carries no error signal. The gate rejects **0 sparse-tail cells at any threshold** (verified: 40/3/3/0 rejections at th 5/10/15/20, none on the sparse set).
- **§4.3 violations:** at th=5, 8 clips lose ALL scored configs, including the good `195309_camera0` (0.48 in) and `192807_camera0` (2.56 in) — the "no ≤2-in clip regresses" rule is broken. The th=10/15 mean win comes from dropping 3 non-sparse cells (including the already-bad `195818_camera1`), not from fixing the tail.
- **Decision: REJECT.** The gate cannot achieve the milestone gate ("sparse-clip errors cut") — it does not touch the failure mode. The `resid_reject_px` knob is kept default-off (documented, measured-rejected) for possible M4/M6 pairing, but is NOT shipped as a default.
- **What's left:** M4 flight-run selector (D3) — the real fix for the sparse-dock-hold failure mode, which is a *selection* problem (the wrong points are chosen), not a fit-quality problem.

### 2026-11-24 — M4 Flight-run selector (D3) — DONE (gate passed; `flight_run_drop` added, opt-in)
- **Run:** `analyzed-clips/results/2026-11-24T22-22-31.json` — 83 clips × 3 selections (`last_n`/`flight_run_only`/`flight_run_drop`) × 6 n_points (`traj_1_2`), 18 configs. Config `out/suite_m4_flight_run.json` (built by `out/make_m4_config.py`); analysis `out/m4_analyze.py` + `out/m4_holdout_analysis.py` (reuses `out/holdout_split.json`, train 58 / holdout 21); geometry probe `out/m4_flight_run_probe.py`.
- **What changed:** `test_bench/scoring/arc_2d.py` — a new `selection` value `flight_run_drop` (added to `SELECTIONS`; surfaces in the GUI Run-suite selection CheckGroup automatically, default-unchecked). It picks the temporal run with the **largest net downward (image-y) displacement** — the jump is the one sustained monotonic move toward the water — among runs with ≥ `MIN_POINTS` (3) points, and falls back to all points when no run is fittable on its own (so it never drops a clip `last_n` would score). `flight_run_only` (longest run) is unchanged, byte-identical. `test_bench_scoring.py` gained `test_flight_run_selectors_pick_the_descent` + `test_flight_run_heuristics_fall_back_to_all_points`.
- **Tested-but-rejected heuristics:** `flight_run_descent` (steepest slope) was **byte-identical to `drop` on all 83 clips** (0 differing cells) — removed as redundant. `flight_run_end` (nearest-end run ≥3 pts) **picks the post-landing hold in `192025_camera0`** (→ no_crossing) and is no better than drop anywhere — removed.
- **What measured** — full-set pooled mean/median/max score_error_in, and train/holdout (baseline `last_n` = 15.42 full / 13.72 holdout, reproduced exactly ✓):

  | selection | n_none | mean_in | med_in | max_in | acc% | hold_mean |
  |---|---|---|---|---|---|---|
  | last_n (baseline) | 120 | 15.42 | 9.88 | 97.52 | 90.8 | 13.72 |
  | flight_run_only | 122 | 15.12 | 9.74 | 97.52 | 90.9 | 13.27 |
  | **flight_run_drop** | **110** | **14.88** | 9.74 | 97.52 | **91.1** | **13.08** |

  Holdout deltas (drop vs last_n) by n_points: 4→+0.00, 6→−0.72, 8→−0.49, 12→−0.53, 20→−0.80, all→−0.73. The win is concentrated at n≥12/all, where the dock-hold contamination that `drop` excludes matters most. `drop` also **recovers 10 clips** `last_n` drops (`n_none` 110 vs 120) — e.g. `190401_camera0`@all: `last_n`/`flight_run_only` = no_crossing → `drop` = 7.11 in (61-point dock-hold + 10-point flight; longest-run rule picked the dock hold).
- **§4 acceptance criteria (all hold on holdout):** mean strictly down (13.72→13.08); median down (10.40→10.39) and max not worse (97.52→97.52); 0 clips ≤2 in regress past 15 in. ✓
- **Decision: ACCEPT `flight_run_drop` as a new opt-in selection; default stays `last_n`.** Modest win (−0.54 in full mean, −0.64 in holdout mean) because only 6/116 clips have >1 temporal run. The M4 gate clause "190832_camera0-class failures re-scored correctly" is **NOT achievable by selection**: `190832_camera0`'s real flight (frames 132–147) is *deselected* (accepted:false), so no accepted-point selector can reach it — the 97.52 max is unchanged and needs M5 re-detection or manual GT/deselection restoration.
- **What's left:** M5 (deferred — Colab re-detection, awaiting manual authorization). M6 (time-domain 2-D fit, numpy-only) is the next runnable milestone.

### 2026-11-24 — M6 Time-domain 2-D fit (T3) — DONE (REJECTED as default; `traj_time_2d` kept opt-in)
- **Run:** `analyzed-clips/results/2026-11-24T22-48-09.json` — 83 clips × 6 n_points (`traj_time_2d`, `last_n`), 6 configs. Config `out/suite_m6_traj_time_2d.json` (built by `out/build_m6_config.py` from the baseline config, method swapped); analysis `out/m6_time2d_analysis.py` (reuses `out/holdout_split.json`, train 58 / holdout 21).
- **What changed:** new scoring method `traj_time_2d` (`test_bench/scoring/traj_time_2d.py`) + `contract.METHODS` slot + registry registration. It fits the flight as two **quadratics in centred time** — `x(t)=cx2·tc²+cx1·tc+cx0`, `y(t)=cy2·tc²+cy1·tc+cy0` (plain `np.polyfit`, unweighted; the same `x(t),y(t)` form the 3-D route already uses) — then finds the entry as the parametric curve's crossing of the **image of the pool centerline** (substitute `x(tc),y(tc)` into the centerline line → quadratic in `tc` → largest-world-X in-pool root). This removes the `y(x)` multi-valued failure mode (18-07's non-monotonic x) by construction and yields the crossing *frame* for free. No concave-up gate ported (a time-domain fit has no single `a`). `test_app_gui.py` method-count assertions updated (5 implemented / 7 items / 6·3·5 cfgs); `test_bench_scoring.py` gained 6 tests (registration, determinism, centerline-landing, few_points, no_calibration, fit-metadata shape).
- **What measured** — full-set mean 27.84 in (vs 15.42 baseline), 83.6% acc (vs 90.8%), 40.40 px (vs 18.95). Train/holdout pooled (baseline `last_n` = 15.95 / 13.72, reproduced exactly ✓):

  | side | base_mean | base_med | base_max | t2d_mean | t2d_med | t2d_max | t2d_none |
  |---|---|---|---|---|---|---|---|
  | train | 15.95 | 9.75 | 81.66 | 26.96 | 17.29 | 249.51 | 37 |
  | holdout | 13.72 | 10.40 | 97.52 | 22.53 | 15.26 | 282.17 | 21 |

  Holdout mean by n_points (delta): 4→**−1.73** (the only win), 6→**+32.62**, 8→+6.85, 12→+4.29, 20→+5.44, all→+5.34. Status: 428 ok / 70 no_crossing.
- **Why it fails:** the unconstrained time quadratics extrapolate the crossing to a nonsense frame — the `y(x)` fit constrains x to the observed pixel span of the detections, but the time-domain fit has **no bound on `tc`**, so on short/near-collinear flights `cx2`/`cy2` curl and the "largest-world-X in-pool" crossing lands far past the real splash (e.g. `194259_camera1` 0.00→168.74, `193524_camera0` 0.00→123.17, `192025_camera0` 2.93→94.66). The `y(x)` multi-valued failure this method exists to fix (the M6 gate condition "M2–M5 leave it measurable") is **not present in the 83-clip corpus** — every clip's x is monotonic enough that `y(x)` fits fine, so the method only trades one fit for a worse extrapolation.
- **Decision: REJECT as default** (fails §4 criterion 1 — mean strictly UP — and criterion 2 — max worse by >10%). The `traj_time_2d` method stays registered as an **opt-in** method in the zoo (it is the correct tool for genuinely vertical jumps), documented as measured-rejected on this corpus; the default remains `traj_1_2` with `last_n`.
- **What's left:** nothing runnable. M0–M4 done, M6 done, M5 deferred (Colab re-detection, awaiting manual authorization). All milestones are complete or deferred.

### 2026-11-24 — M5 Lower kp_conf floor + camera floor (D2/D4) — DONE (REJECTED: measured no-op)

- **What changed:** nothing (no code change). Added `out/m5_kpconf_sweep.py` (re-acceptance sweep) + `out/m5_kpconf_sweep_results.json`. Manual work backed up first: 116 clips / 348 files → `G:\My Drive\...\manual-work-backups\2026-11-24_20-21-07`.
- **Why no re-inference is needed (the roadmap §6 premise is wrong):** `dog_diving.detect.apply_acceptance` sets `accepted = tailset[2] > kp_conf` **post-hoc** on records that already store their own keypoint confidence; `kp_conf` never reaches the YOLO model (only `conf` does — detect.py L657-661). A lowered `kp_conf` floor is therefore a re-flag of the SAVED `detections.json`, not a re-detect. The Colab re-inference budgeted for M5 is unnecessary.
- **What measured** (83-clip suite, `traj_1_2`, `last_n`, 6 n_points; re-apply floor, add points only — never remove an accepted or deselected row):

  | floor | mean_in | median_in | max_in | acc% | clips changed |
  |---|---|---|---|---|---|
  | 0.30 (baseline) | 15.421 | 9.879 | 97.523 | 90.83 | — |
  | 0.25 / 0.20 / 0.15 | 15.421 | 9.879 | 97.523 | 90.83 | **0** |

  Byte-identical suite output at every floor (`dmean = 0.0`, `identical suite output = True`). Holdout (n=21, fixed n=8) also identical: 10.60 / 8.574 / 33.868.
- **Why:** all 1,227 detected tailset rows in the suite already clear `kp_conf > 0.30` — **0 rows** are admitted by lowering 0.30→0.15. The only sub-0.30 non-deselected rows live in `191230_camera1` (34 rows), which is **not in the 83-clip suite**. `kp_conf` is non-discriminating (confirms M0 §D / M1).
- **Real error driver (measured, OUTSIDE D2's scope):** model **recall** — 11,223 / 12,450 frames (90.1%) have **no detection at all**; only 9.9% yield a tailset, of which 175 are technician deselections and 1,052 are accepted. Sparse clips (worst = 4–5 points / 150 frames) are a recall failure, not a kp_conf rejection. Recovering them needs a lower **box `conf`** (0.12 → 0.06 / 0.03) re-detect, which D2 explicitly excludes ("`box_conf` miscalibrated — deliberately ignored"). That is a NEW decision, not M5.
- **Decision: REJECT / CLOSE M5.** kp_conf lowering is a proven no-op on this corpus — no default change, no Colab session needed. Colab GPU re-inference only becomes relevant for a separate box-`conf` recall experiment (explicit go required; must write to a temp root to preserve the 175 deselections).
- **What's left:** nothing in ROADMAP-v2 runnable — M0–M6 all done or measured-closed. Optional future item (outside the plan): box-`conf` recall re-detect on the starved clips, GPU/Colab.

### 2026-11-24 — M5 recall follow-up: box-conf re-detect on Colab T4 — DONE (REJECTED: recall up, score worse)

- **Trigger:** user authorized Colab for re-detection. First measured the real error driver: 90.1% of frames (11,223/12,450) have **no detection**; `kp_conf` rejects **0**. So the only recall lever is box `conf` (0.12 → lower).
- **Setup:** 66/83 clips have <20 detections (262 MB total). Staged clips + model + `dog_diving` on Google Drive (`G:\...\redetect_staging`, via `out/stage_redetect.py`), re-detected all 66 on Colab **T4** with ONE pass at `conf=0.03` (imgsz 1280, CLAHE, kp_conf 0.30 unchanged, max_det=1) via `out/run_redetect.py`. 455 s GPU. Raw records → Drive → scored locally by `out/m5_redetect_analysis.py`. Runtime **unassigned** (GPU freed).
- **Recall recovered** (mean detected tailset pts/clip): baseline/0.12 = **9.9** (652 pts) → 0.06 = 13.5 (893) → 0.03 = **21.6** (1,424). **2.2× recall at conf=0.03** — the model *does* see the dog on many more frames. Sanity: the conf-0.12 re-detect == baseline (652 pts, identical errors) → pipeline is faithful.
- **But the SCORE got worse** (66-clip subset, `traj_1_2` last_n, 6 n_points):

  | box-conf view | mean_in | median_in | max_in | pts/clip | n |
  |---|---|---|---|---|---|
  | baseline / 0.12 | 16.33 | 11.50 | 81.66 | 9.9 | 304 |
  | 0.06 | 19.29 | 14.63 | 102.65 | 13.5 | 263 |
  | 0.03 | **24.49** | 18.99 | **123.65** | 21.6 | 223 |

  (baseline here is 16.33 not 15.42 — this is the harder 66-clip sparse subset, not the full 83.)
- **Why:** the added low-conf detections are **spatial junk** (pool edge / splash / sky) that still carry **high `kp_conf`** (adaptive-ladder caveat: empty-sky kp 0.96, pool-edge person kp 0.99), so the unchanged kp 0.30 gate **cannot** reject them — they corrupt the parabola fit. Per-clip @n=20: **14/40 improved, 22 regressed**; a few camera1 clips improve hugely (`193413_camera1` 18.0→2.2, `200306_camera1` 18.0→3.3) but camera0 clips regress catastrophically (`193413_camera0` 7.2→92.8, `193304_camera0` 6.0→52.2).
- **Decision: REJECT box-conf lowering.** Recall recovers but the extra points are wrong — net **+8.2 in** mean, max worse by 42 in. Empirically confirms D2's "`box_conf` miscalibrated — deliberately ignored". The sparse-clip recall failure needs a **better model** (fine-tune on distant/blurry/splash dog — the `detector-finetuning` path), not a lower conf gate.
- **Files:** `out/stage_redetect.py`, `out/run_redetect.py`, `out/m5_redetect_analysis.py`, `out/m5_redetect_results.json`. Staging (66 clips + model + code, 262 MB) left at `G:\My Drive\...\redetect_staging\` for reuse.
- **M5 fully closed:** kp_conf = no-op; box_conf = rejected. All milestones M0–M6 done.

### 2026-11-25 — Pre-bake D1: feature extractor + (A) signature study — DONE (gate passed; 1 of 4 rules ships)

- **What changed:** new `src/test_bench/deselection/rules.py` (A1–A4 as one sentence each,
  `Decision.as_auto`, `DEFAULT_A` knobs, `SHIPPING_A`/`shipping_ids()`), new
  `out/prebake_signature.py` (signature table, per-camera split, leave-one-clip-out spread), new
  `src/tests/test_bench_deselection.py` (9 tests: no-clip-id grep, A3 fire/abstain cases, CSV-string
  tolerance, shipping set vs the measured table, sentence contract). `features.py` gained
  `run_x_span_ft` (F7 run span converted point-by-point through the plane, because A3 is stated in
  feet). Nothing under `analyzed-clips/` was written; `deselected` untouched; all rules default off.
- **What was measured** (83-clip D0 copy set, re-verified after the schema change): **1,999 feature
  rows = 1,227 old + 772 raw-only**, 83/83 plane docs, 71/83 reference fits, `detections.json`
  **116/116 sha-unchanged**, `out/deselected_audit.csv` sha `65845c3ff…` unchanged, geometry
  round-trip 0.000 px, C1 cross-check still 93 bracketed / 78 kept / 1 wrong keep. Rule precision on
  the **1,052 accepted** rows (same table also counts 175 manual / 772 raw-only,
  `out/prebake/signature.json`):

  | rule | fires | accepted | manual | raw-only | precision (accepted) | LOCO precision range | per camera (manual) | verdict |
  |---|---|---|---|---|---|---|---|---|
  | A1 behind-dock x_ft < −0.25 | 582 | 116 | 37 | 429 | **0.8007** | 0.8818–0.9029 | c0 34 / c1 3 | dropped |
  | A2 border edge_px ≤ 4 | 146 | 47 | 23 | 76 | **0.6781** | 0.9521–0.9649 | c0 21 / c1 2 | dropped |
  | A3 centreline fixture run | 25 | **0** | 19 | 6 | **1.0000** | 1.0000–1.0000 | c0 16/159 · c1 3/16 | **ships** |
  | A4 body-ratio band | 1 | 0 | 1 | 0 | 1.0000 | 1.0000 | c0 1 / c1 0 | dropped (1 fire < 10) |

- **Why the drops are not a threshold problem:** A1's accepted firings are dominated by points that
  project *far* behind the dock (110 of 116 at x_ft < −2 ft — the plane inverse blows up near the
  horizon), so it is not the dock signature the plan hypothesised even before tuning; A2's accepted
  firings are keypoints just **outside** the frame (37 of 47 at edge_px < 0), which the 0.12-conf
  pipeline legitimately accepts; A4 fires once in the whole corpus. Per the plan, all three are
  recorded as measured-rejected rather than retuned, and `SHIPPING_A` keeps them disabled.
- **Caveat carried forward:** A3's 19 manual firings come from **2 clips** (`190832_camera0`,
  `194647_camera1`), so its 10.9% recall is effectively an n=2-clip estimate. The separation is not a
  missing-data artifact — 989/1,052 accepted rows carry `run_x_span_ft` and **none** of them meets
  the condition (0/989 accepted vs 19/154 manual, 7 raw-only), and it fires on both cameras. D2 must
  show its contribution in `mean_cf`, not just its precision.
- **What's left:** D2 — B1–B4 + `ref0/ref1` + B5.new on the **58 train clips** (holdout untouched),
  gate ≥60% of the 179 phase-error deselections rejected, ≤2% accepted removed, train `mean_cf`
  strictly down. Union of (A) rules now touches 80/175 manual deselections; A3 alone is 19.

### 2026-11-25 — D2 (B) trajectory-consistency rejection, train split — FAILED (measured negative)

- **What changed:** `deselection/reference.py` (`ref0/ref1/ref2`, three-fit budget, absence on
  <6 points or x-span <10 px), `rules.B1–B4` + `rules.collapse_candidates` (B5.new,
  candidate-side), `run_radius_px` (F7) added to the feature dump, `out/prebake_b_study.py`.
  9 B/reference tests added (18 pass at D2; 21 now, after D3).
- **What was measured** (train 58 clips / 765 accepted / 126 manual / 97 phase-error
  deselections; `out/prebake/b_study.json`; 83-clip version `out/prebake/b_study_all.json`):

  | gate clause | measured | threshold | verdict |
  |---|---|---|---|
  | accepted points removed | **66 / 765 = 8.63%** | ≤ 2% | **FAIL** |
  | manual phase recall | **52 / 97 = 53.61%** | ≥ 60% | **FAIL** |

- **Per rule:** B1 66 accepted / 52 phase (118 fires, **all on camera0** — camera-conditional),
  B2 0 accepted / 0 phase (2 fires, both non-phase manual rows), B3 0/0 (2 fires, 1 per camera),
  B4 abstain-only (1 accepted, 0 manual). **B5.new** on train: 644 candidates → 172 clusters →
  24 collapsed, 451 rows rejected, **0 accepted touched**; on all 83 clips: 772 → 239 clusters →
  31 collapsed, 504 rejected, 0 accepted touched. The plan's anchor was 518 rejected / 41 clusters
  under a different blob rule — reported as a mismatch, not matched by retuning.
- **Cause split of B1's accepted hits:** legit_stationary 52/68 (76.5%), legit_motion 0/29,
  legit_near_path 3/14, detector_noise 1/15. Every B1 accepted hit is
  `phase=in, region=water, motion=stationary` — in-water hold points the technician keeps about
  as often as removes, so a stationary-run radius cannot separate the class. Camera0-only firing
  means it could not be shipped as a camera rule without a separate gate.
- **Revert:** `SHIPPING_B` = B1–B4 **off**, B5 on ⇒ nothing baked, output sha-identical to
  baseline. `analyzed-clips/` untouched: 116/116 `detections.json` sha unchanged, audit CSV sha
  `65845c3f…` unchanged, feature dump still 1,999 rows (1,227 old + 772 raw-only).
- **What's left:** (B) ships nothing. Train `mean_cf` for a B-only state was not measurable at D2
  (the A/B harness landed in D3 increment 0); the D3 control `A3+B5` supplies the current-best
  train reference **15.950722 / 288 scored / median 9.752940**.

### 2026-11-25 — D3 (C) keep-gate on new detections, train split — FAILED (measured negative)

- **What changed:** `deselection/rules.py` gains C1–C4 (+`DEFAULT_C`, `c_decision`: first keep
  wins, C4 is the else-branch and not a knob); `deselection/apply.py` gains the `new_evidence`
  path (`resolve_raw_dir`/`load_raw`, `_candidates`, `_decide_candidates`) — B5 collapse on
  candidates, then the keep-gate against **`ref1`** (the survivors of (A)/(B), never `ref0`), an
  in-place fill of the empty frame record, the `anomaly` cap, and a fill-aware
  `_check_precedence`; `features.py` adds `bracket_dx_px` (the plan's "bracket pair ≥12 px apart
  in x" guard) and `out/prebake_ab.py` reports kept-new per clip. Tests: +3 (C) rules, fill
  precedence, no-clip-id scan — 21 pass.
- **Schema finding (why a "fill" and not an "append"):** `detections.json` is a **dense
  one-row-per-frame table** — all 772 raw-only rows are at frames the table already lists with
  `nose:null, tailset:null`. So new evidence cannot be appended without breaking one-per-frame:
  the stage fills the null row (`accepted:true`, `source:"redetect@0.03"`,
  `auto.verdict:"keep"`), which is exactly §5.2's "records stay one-per-frame, `n_frames`
  unchanged". `_check_precedence` now enforces that: same record count, payload frozen except
  the fill keys, `deselected:true` byte-identical, no re-acceptance without a labelled keep.
- **What was measured** (train 58 clips / 348 cells, `traj_1_2`/`last_n`, 6 n_points;
  `out/prebake/ab/d3_ctl_a3_b5.json`, `d3_c1.json`, `d3_c1c2.json`):

  | config | mean_cf | median_cf | max_cf | n_scored | kept_new | clips |
  |---|---|---|---|---|---|---|
  | `A3+B5`, no new evidence (control) | 15.950722 | 9.752940 | 81.655906 | 288 | 0 | 0 |
  | `+C1` (20 px, gap ≤8, bracket dx ≥12) | **16.056233** | 9.884629 | 81.655906 | 289 | 55 | 27/58 |
  | `+C1+C2` (C2 5 px) | 16.056233 | 10.681283 | 81.655906 | 288 | 61 | 28/58 |

- **Gate:** **FAIL** — "train `mean_cf` strictly down" is +0.105511. The cheap clauses pass
  (kept-new 55 ≥ 45; `anomaly` 0 fires; no ≤5-in clip lost its score) and C2 is **not adopted**
  (+6 keeps < 10, mean unchanged, median worse 9.88 → 10.68) — as the 19%-contamination
  measurement predicted. Of the 122 cells the kept clips move, 66 improve (mean −2.024) and 56
  regress (+2.025): the gate is symmetric, i.e. the kept candidates are as often splash/pool edge
  as dog. 3 cells lost their score (`no_crossing`), 4 gained one.
- **Revert (demonstrated, not asserted):** `new_evidence = None` ⇒ 0/58 `detections.json` changed,
  `mean_cf` back to 15.950722. `analyzed-clips/` was never written: 116/116 sha unchanged, audit
  CSV sha unchanged.
- **What's left:** a human decision — close (C) as a measured negative (A3 changes 0 bytes, B1's
  gate failed, so the plan's remaining payload would be nil), or authorize a *different* C1
  sentence (run/coherence-based candidate test) with its own gate. 20 px is not retuned and C2
  does not migrate into C1.

## D3b — (C) closed as authored; C5 "anchor flight" keep-gate measured (train only)

- **Decision applied (operator, 2026-11-25T16:15Z):** (a) (C) as authored is **closed as nil** —
  C1 at 20 px and C2 at 5 px stay implemented, default-off, recorded as a measured negative;
  (b) a new keep-gate was authorized: *the trajectory from the first accepted detection in the
  original set to the accepted ground truth*.
- **What changed:** `deselection/features.py` — `ClipContext.gt_point`, `_anchor_line()`, F9b
  columns `d_anchor_px` / `dt_anchor` / `anchor_dx_px`; `deselection/rules.py` — `C5` sentence,
  `DEFAULT_C["C5"] = {d_px 20, min_dx_px 12}`, `c5()`, `C_RULES`, `c_decision` order;
  `deselection/apply.py` — `_gt_point()` (a null `frame`/`x_px`/`y_px` yields **no anchor**, never
  0,0), threaded into both `build_context` calls, `C5` added to `NEW_ROW_RULES`;
  `out/prebake/configs/d3_c5.json` (`A3+B5+C5`, `new_evidence=raw`); two tests. **No scoring-time
  filter** was added anywhere, and `analyzed-clips/` was not written (116/116 sha unchanged).
- **The sentence:** *A new detection at a frame between the first accepted detection and the
  operator's ground-truth landing point that lies within 20 px of the straight-line interpolation
  of that anchor pair is where the body must be on the one flight the clip contains, so it is
  kept.* Anchors are the first **surviving** accepted point (the same guard C1 uses, so a rejected
  row can never anchor) and the operator's GT pixel; frames outside `[first, GT]` abstain.
- **What was measured** (train, 58 clips / 348 cells, `out/prebake/ab/d3_c5.json` / `.csv`):

  | config | mean_cf | median_cf | n_scored | carried | kept_new | clips changed |
  |---|---|---|---|---|---|---|
  | control `A3+B5` | 15.950722 | 9.752940 | 288 | 0 | 0 | 0 |
  | `C1` (closed as nil) | 16.056233 | 9.884629 | 289 | 4 | 55 | 27/58 |
  | **`C5` (anchor flight)** | **15.726602** | 9.889783 | 280 | 9 | 38 | 22/58 |

  Rejections: B5 451, C4 155 of 644 candidates. `anomaly` 0 fires; 0 cells whose baseline best
  ≤5 in lost their score. Pixel error mean_cf **18.506804** vs control 18.566947; accuracy
  **90.753860%** vs 90.674505%. Holdout untouched.
- **Gate (declared before measuring):** mean_cf strictly down — **PASS (−0.224120)**; kept_new ≥45
  — **FAIL (38)**; `anomaly` 0 — PASS; no ≤5-in clip loses a score — PASS. **Overall FAIL on the
  recall clause**, and the median moved the wrong way (+0.136843), which is D4's median clause's
  problem even if the recall bar is waived. C5 therefore ships **OFF**.
- **What's left:** operator decides whether 38 keeps at −0.224 in mean (worse median) is worth
  carrying into D4, or whether (C) is closed entirely and the plan ends with A3+B5 = baseline.
  D6's ship-default-on question is still unasked by design.

### 2026-11-25 — M5 box-conf **RE-OPENED** (operator decision) → runs as `E4b`

- **Standing assumption now in force** (`PLAN-physics-v2.md` §3.1): lowering the detection
  threshold is never valid alone; it is only valid paired with automatic deselection. No arm may be
  scored with a lowered threshold and no rules pass in it.
- **Why M5's rejection is superseded:** `m5_redetect_analysis.py` unions the `.03` raw rows and
  scores them with no rules pass present, so the `+8.2 in / n 223` arm measured the cost of junk,
  not the value of the lever. The mechanism designed to exploit the lever was absent from the
  measurement that closed it. The 27% cell loss (304→223) is part of the prize, not just the 8.2 in.
- **Re-test (E4b):** arms `.12` / `.03`-unfiltered / `.03`+frozen rules on the same 66 clips with
  the 304-cell set fixed. Gate `n_scored ≥ 304`, mean `≤ 16.328`, window coverage up per camera,
  ≥99% precision on added-row removals. Refusal clause: if E2's separability curve shows added rows
  indistinguishable from flight rows, the lever is reported dead with that measurement — no tuning
  per rung.
- **Still dead:** `kp_conf` — post-hoc (never reaches the model) and non-discriminating
  (noise median .948 vs legit .95–.97).
- **Record correction (E0, 2026-11-25):** the entry above reporting C5 at "−0.224 in mean" is an
  artifact of an inverted carry-forward in `out/prebake_ab.py::mean_cf` (fixed). Recomputed: C5 is
  `+0.305102`, a **loss**, not a pass. Do not use the −0.224 figure.

