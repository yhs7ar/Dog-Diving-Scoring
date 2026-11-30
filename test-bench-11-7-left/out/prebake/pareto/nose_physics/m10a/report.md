# M10a — Cached Two-View Body-Vector Consistency (`prefer_cam0` / `I1` & `I15b`)

**Status:** `DONE` | **Outcome:** `KILLED` (under 5-fold jump-grouped CV with `0 lost <= 5 in`, all 5 folds select `prefer_cam0`; every `I1` body-vector gate loses `>= 1` `<= 5 in` jump; `src/` untouched)

## 1. Two-View `prefer_cam0` / `I1` Conditioning (`run_m10a.py`, `45` Jumps, `gt0` Reference)
All variants evaluated on the `45` jumps (`38` paired, `7` single; `32` `both_ok`, `8` `only_cam0_ok`, `2` `only_cam1_ok`, `3` `none_ok`; `legacy_last_n_max_diff = 0.0`):

| Variant | `ok` | Mean `\|d-gt0\|` | Med `\|d-gt0\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Paired $\Delta$ (`n=42`) | CI95 | `p(<0)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`prefer_cam0` (Baseline)** | `42/45` | `8.8983` | `5.3366` | `21` | `23` | `0` | `0` | `0.0000` | `—` | `—` |
| `i1_always` (`prefer_cam0_or_i1_cam1`) | `42/45` | `8.7776` | `6.1618` | `17` | `19` | `11` | `0` | `-0.1207` | `[-2.672, +2.217]` | `0.536` |
| `bv_ent_5` (`\|dth_en\| <= 5 deg`) | `42/45` | `8.1459` | `4.1589` | `23` | `23` | `4` | `0` | `-0.7524` | `[-2.855, +1.017]` | `0.779` |
| `bv_ent_8` (`\|dth_en\| <= 8 deg`) | `42/45` | `8.8274` | `6.1612` | `20` | `20` | `7` | `0` | `-0.0709` | `—` | `0.511` |
| `bv_take_10` (`\|dth_tk\| <= 10 deg`) | `42/45` | `9.5303` | `6.2830` | `17` | `18` | `8` | `0` | `+0.6320` | `—` | `0.203` |
| `bv_L_0.15` (`\|L0/L1 - 1\| <= 0.15`) | `42/45` | `9.1848` | `6.1612` | `18` | `19` | `8` | `0` | `+0.2865` | `—` | `0.362` |
| `nobv_ystar_8_13` *(no-BV ablation)* | `42/45` | `8.0167` | `5.2253` | `21` | `24` | `3` | `0` | `-0.8816` | `[-2.140, +0.147]` | `0.948` |
| `bv_ent8_ystar8` | `42/45` | `8.6040` | `4.8439` | `22` | `23` | `1` | `0` | `-0.2943` | `[-0.915, +0.198]` | `0.851` |
| `bv_swap_sparse_cam0` | `42/45` | `8.5058` | `4.7380` | `22` | `24` | `0` | `0` | `-0.3925` | `[-1.178, +0.000]` | `0.636` |
| **`cv_bv_gate` (5-fold CV)** | `42/45` | `8.8983` | `5.3366` | `21` | `23` | `0` | `0` | `0.0000` | `[0.000, 0.000]` | `—` |

## 2. `I15b` Single-View Body-Vector Triage (`38` Paired Jumps, `5,700` Slots, `148` Deselections)
- `base_tailset_xor`: `541 / 5700` slots (`9.49%`), `140 / 148` deselections (`94.59%` recall).
- `bv_rev_xor`: `545 / 5700` slots (`9.56%`), `142 / 148` deselections (`95.95%` recall).
- `bv_dtheta_25`: `553 / 5700` slots (`9.70%`), `144 / 148` deselections (`97.30%` recall, `+4` deselections for `+12` slots, still under `12%` slot budget; flag-only, `0` impact on `|d - gt|`).

## 3. Pareto Gate & Inline Arithmetic Traces
- **`cv_bv_gate` vs `prefer_cam0`:** `fold_choices = ['prefer_cam0', 'prefer_cam0', 'prefer_cam0', 'prefer_cam0', 'prefer_cam0']`; `8.8983 - 8.8983 = 0.0000 in`, `le5 = 21 - 21 = 0`, `lost_le5 = 0`, `new_dead = 0`, `legacy_last_n_max_diff = 0.0`.
- **`bv_ent_5` vs `prefer_cam0`:** `8.1459 - 8.8983 = -0.7524 in` (`CI95 = [-2.8545, +1.0166]`, `p(<0) = 0.779`), `le5 = 23 - 21 = +2`, but `lost_le5 = 4` (`191312, 193908, 194523, 194756`) — fails `0 lost <= 5 in` gate, and is `8.1459 - 8.0167 = +0.1292 in` worse than no-BV ablation `nobv_ystar_8_13`.
- **`bv_swap_sparse_cam0`:** `8.5058 - 8.8983 = -0.3925 in` (`p(<0) = 0.636`), driven by a single jump (`192557`) with `n0 <= 5` and `n1 >= 7`; single-clip 83-clip metrics remain `74/83 ok`, `14.1426 in`, `22 <= 5 in`.
- **Verdict:** **`KILLED`** — Two-view body-vector consistency does not improve CV `|d - gt|` under the `0 lost <= 5 in` gate. `src/` left untouched.
