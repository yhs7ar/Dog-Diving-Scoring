# M10b: Colab Re-Detect Outputs (`out/cand2/`, `out/track_v1/`, `out/nose_recover/`)

**Outcome:** `KILLED` (no `src/` changes)

## Summary

Evaluated the Colab-synced re-detection caches (`out/cand2/` with `max_det=2` across 83 clips, `out/nose_recover/` across 83 clips, and `out/track_v1/` across 5 clips) against `configs/pipeline_v2.json` (`traj_1_2`, `flight_run_drop`, `n_points=20`: `74/83` ok, `14.1426` in mean `|d - gt|`, `22` `<= 5` in).

Across `12,450` frames in `out/cand2/`, `200` frames had `> 1` candidate. Applying M2/M3 body-vector physics (`heading + pitch + length` continuity) as a candidate selector improved `cand2_base` (`17.1214 -> 16.6181` in), but all `cand2` and `nose_recover` variants regressed substantially vs baseline on `|d - gt|`, `lost_le5`, and `new_dead`.

## Results

| Variant | ok/83 | Mean `|d-gt|` (in) | Median (in) | `<=5` in | Lost `<=5` | New Dead | Paired `Δ` (in) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`analyzed-clips`) | 74 | 14.1426 | 9.6918 | 22 | 0 | 0 | 0.0000 |
| `cand2_base` | 71 | 17.1214 | 9.8795 | 21 | 1 | 4 | +3.9958 |
| `cand2_bv_hpl` (M2/M3 selector) | 71 | 16.6181 | 9.7727 | 22 | 2 | 4 | +3.6688 |
| `cand2_bv_hpl_m1` (+ M1 KEEP) | 77 | 19.8761 | 11.1126 | 27 | 4 | 3 | +4.1587 |
| `cand2_bv_hpl_m5` (+ M5 KEEP) | 73 | 16.7233 | 9.7727 | 22 | 2 | 3 | +3.6701 |
| `nose_recover_base` | 71 | 17.1214 | 9.8795 | 21 | 1 | 4 | +3.9958 |
| `nose_recover_m1` | 77 | 20.6937 | 11.1126 | 26 | 3 | 4 | +4.2291 |

- **Inline arithmetic trace (`cand2_bv_hpl` vs Baseline):** `16.6181 - 14.1426 = +2.4755` in unconditional mean delta; paired jump-blocked delta = `+3.6688` in (`95% CI [+0.0482, +8.5117]`, `p_lt0 = 0.022`).
- **`out/track_v1/` (5 clips, ByteTrack):** `190832_camera0` (1 entry, base_ok=False), `192056_camera1` (1 entry, base_d=170.23 in), `192101_camera0` (1 entry, base_d=105.16 in), `192503_camera0` (1 entry, base_d=240.89 in), `194647_camera1` (1 entry, base_d=165.66 in).
