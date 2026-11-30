# I9 — fail-closed criteria for thin/fragmented zero-score clips

Reproducer: `..\test-bench\.venv\Scripts\python.exe out/prebake/pareto/i9/run_i9.py` -> `out/prebake/pareto/i9/metrics.json`.
Suite: `83` clips (`45` jumps; `17` `no_raw` clips from `E5_metrics.json`, `0/17` `detections.json` SHA mismatches). Baseline `last_n` matches `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0/498` status mismatches). Adopted policy `flight_run_drop, n=20` has `74` `ok` clips and `9` non-`ok` clips (`42/45` `prefer_cam0` jumps `ok`, `3` fail).

## Verdict

**PARTIAL PASS — adopt post-fit fail-closed exception routing (only on `status != "ok"`, `0` regressions on valid scored clips, `0` `no_raw` diffs, `4/4` zero-score clips & `9/9` `frd20` failures routed off silent `no_crossing`); REJECT unconditional pre-fit point-count/span/gap blocks.**

- **Pre-fit point-count / span / gap gates fail §4.4 & §4.5:** Thin/fragmented geometry overlaps valid `<= 5 in` scored clips (`195014_camera0` `3.62 in` at `frd20` / `2.09 in` best has `n=5, span=5, gap=0` identical to zero-score `194259_camera1`; `191551_camera1` `30.47 in` has `n=4, span=6, gap=1` identical to zero-score `190832_camera1`; `193304_camera1` `0.97 in` has `n=5, span=12, dens=0.42`; `200306_camera1` `17.97 in` has `n=8, span=8, gap=0` identical to zero-score `200306_camera0`). Consequently, any pre-fit gate catching `>= 2/4` zero-score clips kills `8..23` valid `ok` clips (`2..4` `<= 5 in` clips), and `pts_feat` gap/empty/density gates break `1..4` `no_raw` `ok` clips (`190401_camera0`, `192025_camera0`, `192235_camera0`, `192503_camera0`). Only `n >= 4` has `0` regressions (`0/4` zero-score caught).
- **All `no_crossing` cells in both `last_n` (`112/112`) and `flight_run_drop` (`104/104`) have `raw_a < 0`:** Not a single `a >= 0` curve fails to cross the centerline; silent `no_crossing` on `traj_1_2` is 100 % concave-up / thin / fragmented fits (`193524_camera0` additionally jumps at frames `113,114,120` to `x=960.0 px` within `max_gap=6 <= 10`).
- **Post-fit fail-closed routing (`status != "ok"` -> `contract.STATUSES` + reason/action):** Invoked only when the fit/crossing fails (`0/74` `ok` regressions in `frd20`, `0/378` in `last_n`, `0/388` in `flight_run_drop`, `0` lost `<= 5 in`, `0` `contract.validate` errors, `17/17` `no_raw` `detections.json` SHA-identical & `16/16` `frd20`-`ok` `no_raw` scores bit-identical):
  - `n_selected < 6` (`PARABOLA_MIN_POINTS`) -> `few_points` (`thin_chain`): `4/9` `frd20` fails (`190832_camera1` `n=4`, `194259_camera1` `n=5`, `190832_camera0` `n=5`, `191507_camera1` `n=5`).
  - `max_gap >= 5` or `empty > n` -> `few_points` (`fragmented_chain`): `2/9` `frd20` fails (`193524_camera0` `n=12, span=29, empty=17, gap=6`, `191638_camera1` `n=8, span=17, empty=9, gap=8`).
  - `raw_a < 0` (dense `n >= 6`) -> `no_fit` (`concave_up_short_arc`): `3/9` `frd20` fails (`190321_camera0` `n=6`, `192503_camera1` `n=6`, `200306_camera0` `n=8`).
- **Zero-score & jump-level (`prefer_cam0`) coverage:** Routes **`4/4` zero-score clips** (`190832_camera1`, `194259_camera1` -> `few_points/thin_chain`; `193524_camera0` -> `few_points/fragmented_chain`; `200306_camera0` -> `no_fit/concave_up_short_arc`, rescued at jump level by `200306_camera1`). Under `prefer_cam0` (`45` jumps), `42/45` score `ok` and all `3/45` unscored jumps (`190832`, `193524`, `194259`) fail closed with explicit `few_points` reasons (`0` silent `no_crossing` jumps).

## Pre-fit gate trade-off (`flight_run_drop, n=20`, `83` clips)

| feature source | gate | `zero4` caught (`/4`) | `frd20` non-ok caught (`/9`) | `ok` lost (`/74`) | `<= 5 in` lost | `no_raw` `ok` lost (`/16`) |
|---|---|---|---|---|---|---|
| `sel_feat` / `pts_feat` | `n >= 4` | **0** | 0 | 0 | 0 | 0 |
| `sel_feat` / `pts_feat` | `n >= 5` | 1 | 1 | 3 | 0 | 0 |
| `sel_feat` / `pts_feat` | `n >= 6` (`PARABOLA_MIN_POINTS`) | 2 | 4 | **8** | **2** (`193304_c1`, `195014_c0`) | 0 |
| `sel_feat` / `pts_feat` | `n >= 9` | 3 | 8 | 18 | 2 | 0 |
| `sel_feat` | `gap <= 5` | 1 | 3 | 5 | 0 | 0 |
| `pts_feat` | `gap <= 5` | 1 | 3 | 9 | **2** (`192025_c0`, `192235_c0`) | **3** |
| `sel_feat` | `empty <= 15` | 1 | 1 | 1 | 0 | 0 |
| `pts_feat` | `empty <= 15` | 1 | 1 | 4 | 1 (`192025_c0`) | **2** |
| `sel_feat` | `density >= 0.50` | 1 | 3 | 6 | 1 (`193304_c1`) | 0 |
| `sel_feat` | `n >= 6 & gap <= 5` | 3 | 6 | 11 | **2** | 0 |
| `sel_feat` | `n >= 9 & gap <= 5` | **4** | **9** | **19** | **2** | 0 |
| `pts_feat` | `n >= 9 & gap <= 5` | **4** | **9** | **23** | **4** | **3** |

## Post-fit fail-closed routing summary

| suite slice | total | `ok` | `no_crossing` before -> after | `no_fit` before -> after | `few_points` before -> after | `ok` regressions / `no_raw` diffs |
|---|---|---|---|---|---|---|
| `flight_run_drop, n=20` (`83` clips) | 83 | 74 | `9 -> 0` | `0 -> 3` (`concave_up_short_arc`) | `0 -> 6` (`4` thin, `2` frag) | **0 / 0** |
| `last_n, n=20` (`83` clips) | 83 | 73 | `10 -> 0` | `0 -> 3` (`concave_up_short_arc`) | `0 -> 7` (`4` thin, `3` frag) | **0 / 0** |
| `last_n` 6-window (`498` cells) | 498 | 378 | `112 -> 0` | `8 -> 49` (`41` concave, `8` x-span) | `0 -> 71` (`51` thin, `20` frag) | **0 / 0** |
| `flight_run_drop` 6-window (`498` cells) | 498 | 388 | `104 -> 0` | `6 -> 48` (`42` concave, `6` x-span) | `0 -> 62` (`51` thin, `11` frag) | **0 / 0** |

## Next step

Next PENDING autonomous item in `out/prebake/pareto/STATE.json`: **`I13`** (`I13 / I11 / I3-reporting — node error budget + M1/M2/M3 + model_sha`).
