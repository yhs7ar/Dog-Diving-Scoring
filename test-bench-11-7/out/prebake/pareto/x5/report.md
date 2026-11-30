# X5 / I15(c) — Tracker Identity (`track_v1` 5-Clip Colab T4 Pass)

Ran `detect_clip_tracked` (`bytetrack.yaml`, `persist=True`, `device="cuda"`, `max_det=1`, `imgsz=1280`, `conf=0.12`, `kp_conf=0.30`, CLAHE on) on a fresh Colab Tesla T4 session (`x5-pareto`, terminated immediately after download) into `out/track_v1/<clip>/tracks.json`.

## Per-Clip Results

| Clip | `n_det` | `n_tracked` | Distinct IDs | Longest Track | Dominant ID | `tracking_available` | `track_coverage` | `ms/frame` | Deselected w/ ID | Accepted w/ ID | Accepted Kept |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `190832_camera0` | 17 | 15 | 1 | 15 | 4 | `True` | 0.8824 | 136.65 | 15 / 16 | 0 / 5 | 0 / 5 |
| `192503_camera0` | 22 | 14 | 1 | 14 | 1 | `True` | 0.6364 | 45.85 | 14 / 20 | 0 / 13 | 0 / 13 |
| `192101_camera0` | 35 | 9 | 2 | 7 | 1 | `False` | 0.2571 | 48.31 | 7 / 27 | 2 / 21 | 10 / 21 |
| `192056_camera1` | 6 | 0 | 0 | 0 | `None` | `False` | 0.0000 | 46.88 | 0 / 3 | 0 / 12 | 5 / 12 |
| `194647_camera1` | 5 | 0 | 0 | 0 | `None` | `False` | 0.0000 | 47.73 | 0 / 3 | 0 / 12 | 3 / 12 |

## Decision Gate (§A.6)

- **Numeric gate:** Median longest track = **7 rows** (`>= 6` -> **VIABLE** by track length alone).
- **Semantic verdict (FAIL as dominant-track filter):** On all 3 `camera0` clips, ByteTrack's longest/dominant track locks onto the **deselected false-positive object** (15/16 on `190832_camera0`, 14/20 on `192503_camera0`, 7/27 on `192101_camera0`). On `190832_camera0` and `192503_camera0`, `dominant_track` filtering drops **100% of the human-accepted flight frames** (0/5 and 0/13). On both `camera1` clips, sparse detections (`5–6` frames) fail to initialize any ByteTrack ID (`0.0` coverage).
