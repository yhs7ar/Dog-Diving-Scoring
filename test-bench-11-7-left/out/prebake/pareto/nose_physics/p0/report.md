# P0 — Read-Only Physics & Observability Audit

**Status:** `DONE` (read-only audit over all `83` scoring clips / `1,227` detected rows; `analyzed-clips/`, `planes/`, `copies/`, `live_jump_*/` untouched).

## 1. Baseline Parity & Coordinate Basis
- **Baseline reproduced:** `74 / 83 ok`, mean `|d - gt| = 14.1426 in`, median `9.6918 in`, `25 <= 6 in`, `22 <= 5 in` (exact match to `configs/pipeline_v2.json`).
- **Pool-parallel basis $\hat{u}_{\text{pool}}$ (`[0, 10.5] -> [35, 10.5]` through `H` + lens):** `camera0 = [-0.9999, +0.0117]`, `camera1 = [-1.0000, 0.0000]` (right→left). Flight displacement aligns with $+\hat{u}_{\text{pool}}$ on `79 / 83` clips (`4` short/unscored clips have non-monotonic endpoints).

## 2. Physics Telemetry (74 `ok` Clips)
- **Takeoff angle $\theta_{\text{takeoff}}$ (p10 / p50 / p90):** `-1.39° / +10.92° / +33.34°`.
- **Entry angle $\theta_{\text{entry}}$ (p10 / p50 / p90):** `+3.79° / +12.38° / +33.25°`.
- **Entry posture:** `71 / 74` (`95.9%`) have `y_tail > y_nose` (`tailset` lower / entering first, mean `|d - gt| = 14.1004 in`); `3 / 74` (`4.1%`) have `nose` lower (`15.1402 in`).
- **Accepted nose–tailset length $L(t)$ (p10 / p50 / p90):** `54.66 / 69.75 / 90.71 px`.
- **`nose_conf < 0.30`:** `0 / 1,227` rows (all cached detections have `nose_conf >= 0.30`, confirming `M10b` needs Colab re-detection to recover `nose`-only splash frames).

## 3. Correlations with Distance & Error (`n = 74` `ok` Clips)
| Feature | Target | `n` | Pearson `r` | Spearman `rho` | Implication |
|---|---|---:|---:|---:|---|
| $\theta_{\text{takeoff}}$ | `gt_in` | 74 | **+0.5397** | **+0.7350** | Strong ballistic range marker (`M1`) |
| $\theta_{\text{takeoff}}$ | `d - gt` | 74 | **-0.3849** | **-0.4330** | Systematic signed-error structure (`M1`/`M9`) |
| $\theta_{\text{entry}}$ | `gt_in` | 74 | **+0.7190** | **+0.7601** | Strongest single-feature jump-distance signal (`M6`/`M9`) |
| $\theta_{\text{entry}}$ | `d - gt` | 74 | -0.2162 | -0.3409 | Entry-posture parallax cue (`M9`) |
| $L_{\text{med}}$ (`cam0`) | `gt_in` | 40 | **-0.6576** | **-0.6289** | Strong perspective scale cue (`M7`) |
| $L_{\text{med}}$ (`cam1`) | `gt_in` | 34 | -0.4735 | -0.4426 | Perspective scale cue (`M7`) |

## 4. Manual-Deselection Separability (`175` Deselected vs `1,052` Accepted)
| Signal | Deselected hits | Accepted hits | Precision | Recall |
|---|---:|---:|---:|---:|
| **Reversed heading** ($\vec{b}\cdot\hat{u}_{\text{pool}} < 0$) | **98 / 175** | 67 / 1,052 | **59.39%** | **56.00%** |
| $|\Delta\theta/\Delta t| > 35^\circ/\text{f}$ | 9 / 175 | 14 / 1,052 | 39.13% | 5.14% |
| $|L - \text{med}_3(L)| / \text{med}_3(L) > 40\%$ | 3 / 175 | 2 / 1,052 | 60.00% | 1.71% |

## 5. Next Step
All 10 methods (`M1`–`M10a`) have live empirical signal to test; next scheduled fire advances to **`M1_takeoff_angle_prior`**.
