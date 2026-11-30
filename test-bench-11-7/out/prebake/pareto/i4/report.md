# I4 — deterministic window policy vs answer-key best-of-6

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/i4/run_i4.py` -> `out/prebake/pareto/i4/metrics.json`.
Suite: all 83 clips / 45 jumps (`traj_1_2`, `last_n` and `flight_run_drop`, 6 windows `4, 6, 8, 12, 20, all`). `last_n` reproduces `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0/498` status mismatches).

## Verdict

**PARTIAL PASS — adopt `fixed_20` (`n_points=20`, best paired with `flight_run_drop`) as the single deterministic default; adaptive residual/stability policies are KILLED (`Δ > 0` vs `fixed_20`).**

- **`_cap` saturation verified:** `accepted` counts span `4..71` (median `11.0`); `70/83` clips have `< 20` accepted points (`42/83 < 12`, `20/83 < 8`). Consequently, `12/20/all` are byte-identical on `53/83` clips (`20/all` identical on `72/83`, `8/12/20/all` on `27/83`).
- **`fixed_20` strictly dominates `fixed_all`:** `0` deaths (`73/83` vs `72/83` under `last_n`; `74/83` vs `73/83` under `flight_run_drop`), `+1` recovered `<= 5 in` clip (`195309_camera0`: `0.48 in` at `n=20` vs `a=-0.000123 < 0` `no_crossing` at `all`), prevents `195818_camera0` pre-launch blowup (`14.34` vs `81.48 in`), and wins on `2/2` jump-grouped 2-fold CV and `5/5` 5-fold CV train folds under both selectors. Paired `Δ = -0.840 in` (`last_n`, jump-boot CI `[-2.845, +0.232]`) and `-0.827 in` (`flight_run_drop`, `[-2.827, +0.229]`, `0` lost `best<=5in`).
- **`n=8`'s low cell mean is a survivorship artifact:** `fixed_8` suffers `12` clip deaths vs `fixed_20` under `last_n` (`9` under `flight_run_drop`), losing `3` (`last_n`) / `2` (`flight_run_drop`) `best<=5in` clips (§4.4 fail). Paired on stable clips (`n=61` / `65`), `fixed_8` is *worse* than `fixed_20` by `+0.658 in` (`[-0.182, +1.489]`) / `+0.613 in` (`[-0.271, +1.464]`).
- **Adaptive window selectors fail §4.2:** `min_rms`, `min_dof_rms`, `min_cone_sigma`, `consensus_median`, and `stable_pair_hi` all worsen paired error vs `fixed_20` (`+0.27` to `+0.85 in`) and worsen judge-anchored mean (`19.7..21.9` vs `17.7 in`). `fallback_20_all` adds `5–6` sparse tail clips (`79/83 ok`, `0.000` Δ on `fixed_20` stable clips) at the cost of admitting `33.9–97.5 in` tail failures (`mean` `14.14 -> 16.37 in`).

## Deterministic policies vs M1 / M2 / M3 (`traj_1_2`)

| selector | policy | `ok` clips | clip mean / med vs GT (in) | `<=6 in` GT | clip mean vs judge (`<=6`) | jump `cam0-pref` GT (`<=6`) | paired `Δ` vs `fixed_20` [jump-boot CI] | died / new / lost `<=5in` |
|---|---|---|---|---|---|---|---|---|
| `last_n` | `M1` (cell-weighted) | 378/498 | 15.421 / 9.879 | 125/378 | 19.991 (70/378) | — | — | — |
| `last_n` | `M2` (clip best-of-6, oracle) | 79/83 | 15.135 / 9.063 | 33/83 | 18.595 (20/83) | — | — | — |
| `last_n` | `M3` (jump best-of-12, oracle) | 43/45 | — | — | — | 9.303 (28/45) | — | — |
| `last_n` | `fixed_8` | 62/83 | 13.771 / 9.207 | 21/83 | 20.151 (10/83) | 10.632 (18/45) | `+0.658 [-0.182, +1.489]` | 12 / 1 / 3 |
| `last_n` | `fixed_12` | 70/83 | 14.970 / 9.826 | 22/83 | 18.900 (14/83) | 10.630 (20/45) | `+0.234 [-0.163, +0.668]` | 3 / 0 / 2 |
| `last_n` | **`fixed_20`** | **73/83** | **14.989 / 9.879** | **24/83** | **17.906 (16/83)** | **9.515 (22/45)** | `0.000` (ref) | 0 / 0 / 1 |
| `last_n` | `fixed_all` | 72/83 | 16.030 / 10.136 | 23/83 | 18.797 (16/83) | 11.590 (21/45) | `+0.840 [-0.232, +2.845]` | 1 / 0 / 2 |
| `last_n` | `fallback_20_all` | 79/83 | 16.993 / 10.393 | 25/83 | 19.904 (16/83) | 11.465 (23/45) | `0.000 [0.000, 0.000]` | 0 / 6 / 0 |
| `last_n` | `min_rms` / `min_cone_sigma` | 79/83 | 17.475 / 17.367 | 25 / 22 | 22.178 / 21.841 | 12.900 / 13.153 | `+0.537` / `+0.405` | 0 / 6 / 0 |
| `flight_run_drop` | `M1` / `M2` / `M3` (oracle) | 388 / 79 / 43 | 14.878 / 14.433 / — | 132 / 34 / — | 19.712 / 18.343 / — | — / — / 8.789 (29/45) | — | — |
| `flight_run_drop` | `fixed_8` | 65/83 | 13.380 / 8.669 | 23/83 | — | — | `+0.613 [-0.271, +1.464]` | 9 / 0 / 2 |
| `flight_run_drop` | `fixed_12` | 73/83 | 14.611 / 9.773 | 23/83 | — | — | `+0.282 [-0.114, +0.733]` | 1 / 0 / 1 |
| `flight_run_drop` | **`fixed_20`** | **74/83** | **14.143 / 9.744** | **25/83** | **17.680 (15/83)** | **9.095 (23/45)** | `0.000` (ref) | **0 / 0 / 0** |
| `flight_run_drop` | `fixed_all` | 73/83 | 15.157 / 9.744 | 24/83 | 18.516 (15/83) | 11.167 (22/45) | `+0.827 [-0.229, +2.827]` | 1 / 0 / 1 |
| `flight_run_drop` | `fallback_20_all` | 79/83 | 16.374 / 9.773 | 25/83 | 19.696 (15/83) | 11.252 (23/45) | `0.000 [0.000, 0.000]` | 0 / 5 / 0 |
| `flight_run_drop` | `min_rms` / `min_cone_sigma` | 79/83 | 16.857 / 16.724 | 26 / 23 | 21.921 / 21.471 | 12.699 / 12.964 | `+0.516` / `+0.374` | 0 / 5 / 0 |

## Jump-grouped split validation (45 jumps)

Stratified 2-fold split (`Fold 0`: 22 jumps / 41 clips; `Fold 1`: 23 jumps / 42 clips) and 5-fold CV across the 45 jumps keep both camera views together:
- Under both `last_n` and `flight_run_drop`, **`2/2` 2-fold CV train folds and `5/5` 5-fold CV train folds select `fixed_20`**.
- Out-of-sample `last_n`: Fold 0 test (`16.33` vs `fixed_all` `18.23 in`, `34 vs 34 ok`) and Fold 1 test (`13.82` vs `14.06 in`, `39 vs 38 ok`); OOS combined `73/83 ok`, `14.989 in`.
- Out-of-sample `flight_run_drop`: 5-fold OOS `74/83 ok`, `14.143 in`, `0` deaths, `0` lost `<= 5 in`, beating `fixed_all` (`15.157 in`).

## Next step

Next PENDING autonomous item in `out/prebake/pareto/STATE.json`: **`I7`** (`I7 — two-view selection (choose, don't average)`).
