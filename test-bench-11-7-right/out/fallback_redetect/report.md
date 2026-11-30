# Closed-Loop Fallback Re-Detection Experiment (`thin_chain` clips)

- Baseline: `analyzed-clips/results/2026-11-27T20-00-32.json` (`pipeline_v2`, `traj_1_2`, `flight_run_drop`, `n_points=20`, `takeoff_prior=True`, `output_calibration='scale'`, `single_view_flags=True`)
- `thin_chain` (`n < 6`) clips identified: **31** (3 cached in Drive `redetect_staging/out`, 28 re-detected on Colab Tesla T4 at `box_conf=0.03`, `kp_conf=0.30`, `imgsz=1280`)

## Suite Comparison (`M1` & `jump`)

| Arm | M1 `n_ok` | M1 `vs_gt` mean | M1 `vs_gt` median | M1 `<= 5 in` | jump `n_ok` | jump `vs_gt0` mean | jump `vs_gt0` median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 75/116 | 11.396 | 7.731 | 27 (36.0%) | 44/58 | 8.767 | 6.54 |
| `conf003_no_desel` | 79/116 | 11.588 | 7.531 | 30 (38.0%) | 49/58 | 9.383 | 6.663 |
| `conf003_shipped_a3b5` | 79/116 | 11.588 | 7.531 | 30 (38.0%) | 49/58 | 9.383 | 6.663 |
| `conf003_full_ab` | 78/116 | 11.831 | 8.383 | 27 (34.6%) | 49/58 | 10.145 | 7.482 |
| `conf005_shipped_a3b5` | 78/116 | 11.533 | 7.835 | 28 (35.9%) | 47/58 | 8.725 | 6.455 |
| `conf005_full_ab` | 77/116 | 11.585 | 7.976 | 28 (36.4%) | 47/58 | 9.254 | 6.85 |

## Per-Clip Breakdown (`conf003_shipped_a3b5` — recovered or `>= 6` raw detections)

| Clip | Raw `acc` | Rej | After | Status | Fail | Dist (in) | GT (in) | Error (in) | Judge (in) |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| `190347_camera1` | 7 | 0 | 7 | few_points | thin_chain | - | - | - | 250.0 |
| `190832_camera0` | 63 | 3 | 60 | ok | - | 159.33 | 163.86 | 4.54 | 176.0 |
| `190832_camera1` | 9 | 0 | 9 | no_fit | concave_up_short_arc | - | 155.13 | - | 176.0 |
| `191021_camera0` | 14 | 0 | 14 | few_points | fragmented_chain | - | - | - | 130.0 |
| `191146_camera1` | 6 | 0 | 6 | few_points | thin_chain | - | - | - | 91.0 |
| `191230_camera1` | 9 | 0 | 9 | no_fit | concave_up_short_arc | - | 100.36 | - | 104.0 |
| `191507_camera1` | 8 | 0 | 8 | ok | - | 132.67 | 104.26 | 28.41 | 111.0 |
| `192728_camera0` | 23 | 0 | 23 | ok | - | 200.86 | - | - | 268.0 |
| `192901_camera0` | 16 | 0 | 16 | few_points | thin_chain | - | - | - | 263.0 |
| `193205_camera0` | 12 | 0 | 12 | ok | - | 254.57 | - | - | 292.0 |
| `193524_camera1` | 4 | 0 | 4 | ok | - | 232.67 | 258.41 | 25.73 | 303.0 |
| `194259_camera1` | 6 | 0 | 6 | ok | - | 168.74 | 171.28 | 2.54 | 184.0 |

## Per-Clip Breakdown (`conf005_shipped_a3b5` — recovered or `>= 6` raw detections)

| Clip | Raw `acc` | Rej | After | Status | Fail | Dist (in) | GT (in) | Error (in) | Judge (in) |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| `190832_camera0` | 15 | 3 | 12 | ok | - | 177.64 | 163.86 | 13.78 | 176.0 |
| `190832_camera1` | 6 | 0 | 6 | no_fit | concave_up_short_arc | - | 155.13 | - | 176.0 |
| `191021_camera0` | 6 | 0 | 6 | few_points | thin_chain | - | - | - | 130.0 |
| `191230_camera1` | 7 | 0 | 7 | few_points | thin_chain | - | 100.36 | - | 104.0 |
| `191507_camera1` | 8 | 0 | 8 | ok | - | 132.06 | 104.26 | 27.8 | 111.0 |
| `192728_camera0` | 13 | 0 | 13 | few_points | thin_chain | - | - | - | 268.0 |
| `193205_camera0` | 9 | 0 | 9 | ok | - | 258.98 | - | - | 292.0 |
| `194259_camera1` | 6 | 0 | 6 | ok | - | 167.97 | 171.28 | 3.31 | 184.0 |

## Per-Clip Breakdown (`conf003_full_ab` — recovered or `>= 6` raw detections)

| Clip | Raw `acc` | Rej | After | Status | Fail | Dist (in) | GT (in) | Error (in) | Judge (in) |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| `190347_camera1` | 7 | 0 | 7 | few_points | thin_chain | - | - | - | 250.0 |
| `190832_camera0` | 63 | 51 | 12 | ok | - | 148.59 | 163.86 | 15.27 | 176.0 |
| `190832_camera1` | 9 | 1 | 8 | no_fit | concave_up_short_arc | - | 155.13 | - | 176.0 |
| `191021_camera0` | 14 | 6 | 8 | few_points | thin_chain | - | - | - | 130.0 |
| `191146_camera1` | 6 | 0 | 6 | few_points | thin_chain | - | - | - | 91.0 |
| `191230_camera1` | 9 | 4 | 5 | few_points | thin_chain | - | 100.36 | - | 104.0 |
| `191507_camera1` | 8 | 5 | 3 | few_points | thin_chain | - | 104.26 | - | 111.0 |
| `192728_camera0` | 23 | 14 | 9 | few_points | thin_chain | - | - | - | 268.0 |
| `192901_camera0` | 16 | 12 | 4 | ok | - | 176.79 | - | - | 263.0 |
| `193205_camera0` | 12 | 2 | 10 | ok | - | 419.67 | - | - | 292.0 |
| `193524_camera1` | 4 | 0 | 4 | ok | - | 233.91 | 258.41 | 24.5 | 303.0 |
| `194259_camera1` | 6 | 2 | 4 | ok | - | 145.91 | 171.28 | 25.37 | 184.0 |
