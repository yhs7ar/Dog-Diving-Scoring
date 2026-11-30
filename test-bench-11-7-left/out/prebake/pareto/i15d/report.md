# I15(d) — Multi-Candidate Per Frame (`max_det=2`, 28 Affected Clips on Colab T4)

Implemented B1 schema (`candidates` list + `chosen` + top-level selected fields) in `src/dog_diving/image_set.py`, bumped `CACHE_VERSION = 5` and `DetectConfig.max_det = 2` in `src/dog_diving/detect.py`, and ran `detect_clip` (`imgsz=1280`, `conf=0.12`, `kp_conf=0.30`, CLAHE on, `device="cuda"`) across all **28 affected clips** on a fresh Colab Tesla T4 session (`i15d-pareto`, terminated immediately after download) into `out/cand2/<clip>/tracks.json`.

## Summary & Decision Gate (§B.6)

| Metric | Value | Gate / Interpretation |
|---|---:|---|
| Clips run | **28 / 28** | 100% completed (~41–46 ms/frame on T4) |
| Clips with `len(candidates) >= 2` | **21 / 28** (75.0%) | — |
| Clips with valid 2nd entity (`tailset` conf > 0.30, IoU < 0.5) | **21 / 28** (75.0%) | **PASSES ≥ 20% (≥ 6/28) gate** |
| Deselected rows in multi-candidate frames | **16 / 175** (9.1%) | Ceiling for `max_det=2` recovering deselected frames |
| Deselected rows in valid 2nd-entity frames | **16 / 175** (9.1%) | 159 / 175 deselected rows have only 1 detection |

## Interpretation

- **Gate result:** **PARTIAL PASS** — A distinct second entity appears on **75.0% (21/28)** of affected clips (well above the 20% threshold, so `max_det=2` is not dead).
- **Ceiling vs. X4:** Only **16 / 175 (9.1%)** of human-deselected rows occur in frames that gained a second candidate, meaning most false-positive deselections are single-detection wrong-state frames rather than suppressed second-dog detections.
