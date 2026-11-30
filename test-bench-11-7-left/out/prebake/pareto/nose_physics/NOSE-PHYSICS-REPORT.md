# NOSE PHYSICS REPORT (`P0`–`P3`)

**Baseline (`configs/pipeline_v2.json`):** `traj_1_2` + `flight_run_drop` + `n_points=20` on `83` clips / `45` jumps (`38` paired, `7` single):
- Single-clip: `74 / 83 ok`, mean `|d - gt| = 14.1426 in`, median `9.6918 in`, `22 <= 5 in`, `25 <= 6 in`.
- Two-view (`prefer_cam0`): `42 / 45 ok`, mean `|d - gt0| = 8.8980 in`.

## 1. Summary of All Steps (`P0`, `M1`–`M10b`, `P2`, `P3`)
| Step | Outcome | Key Result / Inline Arithmetic Trace |
|---|---|---|
| `P0_physics_audit` | `DONE` | $\theta_{\text{takeoff}}$ vs `gt_in` $\rho = 0.7350$; $\theta_{\text{entry}}$ vs `gt_in` $\rho = 0.7601$; `71` tailset-first vs `3` nose-first |
| `M1_takeoff_angle_prior` | **`KEEP`** | **`both_spd_sp_l200_l1.0`**: `82/83 ok` (`+8`), mean `13.7282 in` (`-0.4144 in`), med `8.4441 in` (`-1.2477 in`), `28 <= 5 in` (`+6`), `0` lost `<=5`, `0` new dead, paired $\Delta = -1.4642\text{ in}$ (`p(<0)=0.948`), two-view `44/45 (7.7377 in)` |
| `M2_pitch_continuity_gate` | `KILLED` | `comb_sel_drop_35`: `74/83 ok`, `14.1394 in` ($\Delta = -0.0032\text{ in}$, `p=0.629`, not significant) |
| `M3_length_continuity_envelope` | `KILLED` | `pre_env_0.30`: `74/83 ok`, `14.1040 in` ($\Delta = -0.0386\text{ in}$, `p=0.794`, not significant) |
| `M4_com_parabolic_fit` | `KILLED` | `sel_shift_a0.1`: `73/83 ok`, `14.3261 in` (`lost_le5=1`, `new_dead=1`) |
| `M5_shared_curvature_fit` | **`KEEP`** | `failed_w0.5`: `75/83 ok` (`+1`), `14.0431 in` (`-0.0995 in`), `0` lost `<=5`, `0` new dead |
| `M6_entry_style_cutoff` | `KILLED` | `pre_rev_only`: `74/83 ok`, `15.2091 in` (`+0.9398 in`, `lost_le5=3`) |
| `M7_length_perspective_y` | `KILLED` | `lmed_cam1_s0.5` (`11.8827 in`) worse than no-$L$ ablation `const_cam1_s0.5` (`11.8240 in`, `+0.0587 in`) |
| `M8_physics_weighted_fit` | `KILLED` | `L_env_0.25`: `74/83 ok`, `14.1292 in`, `lost_le5=2` |
| `M9_pitch_parallax_cal` | `KILLED` | `strat2_cam_take_med` (`10.9207 in`, `lost_le5=9`) worse than no-pitch ablation `const_cam_med` (`10.9018 in`, `+0.0189 in`) |
| `M10a_twoview_body_vector` | `KILLED` | `bv_ent_5` (`8.1459 in`, `lost_le5=4`) worse than no-BV ablation `nobv_ystar_8_13` (`8.0167 in`) |
| `M10b_redetect_candidates` | `KILLED` | `cand2_bv_hpl`: `71/83 ok`, `16.6181 in` (`lost_le5=2`, `new_dead=4`); `cand2+M1`: `19.8761 in` |
| `P2_pareto_composition` | `KILLED` | `m1_then_m5_fallback` tied `M1` alone (`82/83`, `13.7282 in`); `M1` is the sole Pareto winner |

## 2. Integration (`P3_report_and_integration`)
- Wired `M1` (`both_spd_sp_l200_l1.0`) into `src/test_bench/scoring/takeoff_prior.py` and `src/test_bench/scoring/traj_1_2.py` behind the opt-in flag `config["takeoff_prior"] = True` (off by default, preserving `0.000000 in` legacy `last_n` and baseline `traj_1_2` invariance).
- Added unit tests in `src/tests/test_takeoff_prior.py` and verified full `pytest src/tests/ -q` passes.
