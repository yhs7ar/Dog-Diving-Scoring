# P2 — Pareto Composition (`M1` + `M5` under Jump-Grouped 5-Fold CV)

**Status:** `DONE` | **Outcome:** `KILLED` (No composition improves over `M1` alone; `src/` untouched)

## 1. Candidates Evaluated
We composed the two `KEEP` methods from `M1`–`M10a`:
- **`M1` (`both_spd_sp_l200_l1.0`):** Pool-parallel takeoff-angle slope prior ($\lambda_\theta = 200$) + launch-speed gravity curvature prior ($\lambda_a = 1.0$) on sparse/short/failed arcs (`n_selected <= 10` or `x_span < 180 px` or `base.status != "ok"`).
- **`M5` (`failed_w0.5`):** Shared-curvature coupled `(tailset, nose)` parabola fit ($w_{\text{nose}} = 0.5$) on `base.status != "ok"` arcs.

Compositions tested:
1. `m1_then_m5_fallback`: Run `M1`; fall back to `M5` only if `M1` still fails.
2. `m5_then_m1_fallback`: Run `M5` on `base.status != "ok"`; run `M1` on remaining sparse/failed arcs.
3. `coupled_sp_w0.25`, `coupled_sp_w0.5`: Couple `M1` priors directly into `M5` shared-curvature least-squares on all sparse/short/failed arcs.
4. `coupled_failed_w0.5`: Coupled `M1+M5` on `base.status != "ok"` arcs, `M1` alone on other sparse arcs.

## 2. Jump-Grouped 5-Fold CV Results (`83` Clips / `45` Jumps)
| Variant | `ok` | Mean `\|d-gt\|` | Med `\|d-gt\|` | `<=5 in` | `<=6 in` | Lost `<=5` | New Dead | Two-View (`gt0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`traj_1_2`)** | `74/83` | `14.1426` | `9.6918` | `22` | `25` | `0` | `0` | `42/45 (8.8983)` |
| **`M1` only (`both_spd_sp_l200_l1.0`)** | **`82/83`** | **`13.7282`** | **`8.4441`** | **`28`** | **`31`** | **`0`** | **`0`** | **`44/45 (7.7377)`** |
| `M5` only (`failed_w0.5`) | `75/83` | `14.0431` | `9.6398` | `22` | `25` | `0` | `0` | `43/45 (8.8467)` |
| `m1_then_m5_fallback` | `82/83` | `13.7282` | `8.4441` | `28` | `31` | `0` | `0` | `44/45 (7.7377)` |
| `m5_then_m1_fallback` | `82/83` | `13.7836` | `8.4441` | `27` | `30` | `0` | `0` | `44/45 (7.8409)` |
| `coupled_sp_w0.25` | `82/83` | `13.9108` | `8.5225` | `28` | `31` | `0` | `0` | `44/45 (7.8207)` |
| `coupled_sp_w0.5` | `82/83` | `14.1035` | `8.7245` | `28` | `31` | `0` | `0` | `44/45 (7.9390)` |
| `coupled_failed_w0.5` | `82/83` | `14.0279` | `8.4441` | `28` | `31` | `0` | `0` | `44/45 (8.0675)` |

## 3. Inline Arithmetic Traces & Verdict
- `m1_then_m5_fallback` vs `M1` alone: `13.7282 - 13.7282 = 0.0000 in`, `ok: 82 - 82 = 0`, `<=5 in: 28 - 28 = 0` (the 1 clip where `M1` fails also fails in `M5`).
- `m5_then_m1_fallback` vs `M1` alone: `13.7836 - 13.7282 = +0.0554 in` (worse), `<=5 in: 27 - 28 = -1`.
- `coupled_sp_w0.25` vs `M1` alone: `13.9108 - 13.7282 = +0.1826 in` (worse).
- `coupled_failed_w0.5` vs `M1` alone: `14.0279 - 13.7282 = +0.2997 in` (worse).
- **Verdict:** `KILLED` — no `M1 + M5` composition improves over `M1` (`both_spd_sp_l200_l1.0`) alone. `M1` remains the sole Pareto winner for `P3_report_and_integration`. `src/` untouched.
