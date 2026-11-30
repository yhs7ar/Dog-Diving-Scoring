# COLAB REDETECT — runbook for the two deferred items (X5/I15(c), I15(d))

Written by the Pareto cron fire of **2026-11-25 ~19:0x -05:00**. Nothing in this file was
executed: it contains measured facts about today's cache plus the exact commands to run.

The three no-detect items are closed. Their reports, not this file, carry the verdicts:

| item | verdict | report |
|---|---|---|
| X4 — does manual deselection change a score? | FAIL (it does) — 13/22 paired clips move >2 in, suite mean 16.46 → 27.71 in, 4 clips lose their score | `out/prebake/pareto/x4/report.md` |
| I15(b) — single-view review flag | PASS as a review flag, FAIL as a removal rule (precision 25.9 %) | `out/prebake/pareto/i15b/report.md` |
| I5 / I15(a) — selector sweep | PARTIAL PASS — `flight_run_drop` is a safe coverage win (0 dead cells, 0 lost scores, Δ −0.29 in, CI [−0.60, +0.01]); `top_kp_conf_n` killed | `out/prebake/pareto/i5/report.md` |
| X1 / I2 — camera1 implied-focal H/K re-solve | FAIL (I2 killed) — far-rung within 0.01 %, W3 passes (ortho `1.05 -> 0.008`), but 0/34 camera1 clips drop ≥ 5 in (Δ −0.01 in); +18.09 in bias is 95.5 % `Y=10.5` parallax | `out/prebake/pareto/x1/report.md` |
| X3 / I6 — fit RMS residual vs `\|d-gt\|` | FAIL (I6 killed) — `r = +0.048` (`rho = −0.040`, `n=378`), `< 0.4` across every window & camera; low-RMS sparse fits still fail (`rms<=1 px` mean `19.71` vs `15.42 in`) | `out/prebake/pareto/x3/report.md` |
| I4 — deterministic window policy | PARTIAL PASS — adopt `fixed_20` (`74/83 ok`, `14.14 in` with `flight_run_drop`, `2/2` & `5/5` jump-CV folds); `n=8` low mean is survivorship (`12` deaths); adaptive RMS/cone selectors killed | `out/prebake/pareto/i4/report.md` |
| I7 — two-view selection | PARTIAL PASS — adopt `prefer_cam0` for coverage (`42/45 ok`, `+2..+4` jumps, `0` deaths); cross-view disagreement `19.7–22.6 in`; `min_rms` (`+3.84 in`) & `naive_avg` (`+3.34 in` vs GT) killed | `out/prebake/pareto/i7/report.md` |
| I10 — per-camera output calibration | PARTIAL PASS — modest trim (`17.68 -> 14.29 in` vs `judge_in` LOO affine on `flight_run_drop, n=20`; `last_n, n=all` `18.80 -> 16.79 / 17.20 in`); `~15` jumps/cam for affine; `prefer_cam0` `16.30 -> 11.02–12.53 in` | `out/prebake/pareto/i10/report.md` |
| I9 — fail-closed zero-score clips | PARTIAL PASS — adopt post-fit fail-closed routing on `status != "ok"` (`4/4` zero-score & `9/9` `frd20` fails routed to `few_points`/`no_fit`, `0` regressions, `0` `no_raw` diffs); pre-fit blocks rejected (break `<= 5 in` clips) | `out/prebake/pareto/i9/report.md` |
| I13 / I11 / I3-reporting — node error budget + M1/M2/M3 + `model_sha` | DONE — M1 `15.421` / M2 `15.135` / M3 `9.303 in` vs `gt_in` (`19.991` / `18.595` / `14.805` vs `judge_in`); `frd20+prefer_cam0` `8.898` `gt0_ref` / `16.302` `judge_in`; `Y=10.5` parallax (`I1`) & `gt-judge` (`-13.23 in`) dominate; `116/116` pinned to `bdb76887...` | `out/prebake/pareto/i13/report.md` |
| I1 — two-view landing-Y triangulation | PARTIAL PASS — `X_0(Y)=X_1(Y)` solves `32/32` (`Y` med `0.517 ft` vs `Y_gt_x1`), cuts `cam1` `-12.88 in` vs `gt0`, `X1` `K/R/t` pins `GT` stereo to `Z=-0.024 ft`; neutral vs `prefer_cam0` (`8.90 -> 8.78 in` `gt0`, `+2.50 in` `judge_in`) | `out/prebake/pareto/i1/report.md` |

The two items below both need frames through the model, so they belong in a GPU session, not on
this host. Everything else about them is already knowable from the cache and is stated here.

---

## 0. Ground rules for the session

1. **Never write into `analyzed-clips/`.** Today's 83-clip suite, its GT and its 175 operator
   deselection rows live there; the X4 fire proved corpus B reproduces `ab/e5_ctl.csv`
   cell-for-cell (0/168 differences), so that tree is the reference.
2. **Never write into an existing `out/live_jump_*/tracks.json`.** `cache_key()`
   (`src/dog_diving/detect.py:293-310`) contains `detector`, `clip_sha`, `model_sha`, `imgsz`,
   `conf`, `kp_conf`, `clahe`, `track_coverage_min`, `frame_range` — and **not** `tracker`,
   `device` or `max_det`. A tracked run pointed at `out/` therefore computes the *same* key hash
   as the cached `predict_v1` entry, is served from cache (`from_cache=True`) and silently never
   runs. Write to a fresh root (`out/track_v1/`, `out/cand2/`) instead.
3. **No model_sha on the record today.** `suite.clip_provenance`
   (`src/test_bench/suite.py:70-83`) fills `model_sha` from `manifest["detections"]["model_sha"]`;
   the `detections` block is an empty `{}` in every analyzed-clip manifest, so all 83 provenance
   entries are `null` (measured below). The true sha is available — put it in the manifest copy
   before the run (see §C).
4. The Colab copy returns `tracks.json` / `detections.json`; it does not return code, and it does
   not touch `analyzed-clips/`.

---

## A. X5 / I15(c) — tracker identity

### A.1 Why this needs a detect (measured this fire)

`out/prebake/pareto/colab/verify_tracks.py` walked every `out/live_jump_*/tracks.json`:

| measurement | value |
|---|---|
| `tracks.json` files | **116** |
| distinct clip dirs / cache entries | **116 / 116** |
| detectors seen | **`{"predict_v1": 116}`** — nothing else |
| entries with `tracking_available: true` | **0 / 116** |
| distinct `track_coverage` values | **`[0.0]`** (n=116) |
| stored rows | **17,400** (150 per clip, every clip) |
| rows with `track_id != null` | **0** |
| median `timings.ms_per_frame` | **251.93** (min 237.90, max 377.84) |
| median `timings.projected_clip_s` | **37.79** (min 35.68, max 56.68) |

So identity is absent from the *data*, not merely unconfigured: the shipped path
`detect_clip()` calls `image_set.detect_frames()`, which runs `model.predict(...)` with
`max_det=1` and no tracker (`src/dog_diving/image_set.py:336-337`). No cached artefact can be
asked whether ByteTrack survives, because no cached artefact ever ran ByteTrack.

### A.2 Exact configuration for a track_v1 pass

Run **`detect_clip_tracked`** (`src/dog_diving/detect.py:921`) — not `detect_clip`, which is the
predict-only path. `detect_clip_tracked` calls `model.track(..., tracker=cfg.tracker,
persist=True, device=cfg.device, max_det=cfg.max_det)` (`detect.py:1007-1011`), then
`dominant_track()` + `track_stats()` + `apply_acceptance()` (`detect.py:1026-1031`) and writes
`dominant_track`, `tracking_available`, `track_coverage`, `n_tracked_frames` into the entry.

| knob | value | where it comes from |
|---|---|---|
| `imgsz` | **1280** | `config.DEFAULT_IMGSZ` |
| `conf` | **0.12** | `config.DEFAULT_CONF` |
| `kp_conf` | **0.30** | `config.DEFAULT_KP_CONF` |
| CLAHE | **on, clip 2.5, grid 8×8** | `config.DEFAULT_CLAHE_CLIP/GRID` |
| `tracker` | **`bytetrack.yaml`**, `persist=True` | `config.DEFAULT_TRACKER`, `detect.py:1009` |
| `device` | **`cuda`** (`DEFAULT_DEVICE` is `"0"` on a CUDA host; both resolve to the same GPU) | `config.py:287` |
| `max_det` | **1** (keep it at 1 for X5 — this is the identity probe, not I15(d)) | `DetectConfig.max_det` |
| `track_coverage_min` | **0.5** (part of the cache key; keep it at the shipped value) | `DetectConfig.track_coverage_min` |
| checkpoint | `models/yolo26s-pose_dogs_inflated_clahe_720p.pt`, sha256 `bdb7688775ee3920…` | matches the `model_sha` recorded inside all 116 entries |

### A.3 The five clips (worst manual-deseload, both cameras)

Chosen this fire from the 28 affected clips in the 83-clip suite: top 3 by deselected rows on
camera0, top 2 on camera1. All five are 960×600, 30 fps, 150 frames, 5.0 s.

| clip | video | sha256 (verify after upload) | rows | deselected | accepted | cached ms/frame | cached proj. s |
|---|---|---|---|---|---|---|---|
| 192101_camera0 | live_jump_19691231_192101_camera0.mp4 | `9ef9dfe97f047e97…` | 150 | 27 | 21 | 265.95 | 39.89 |
| 192503_camera0 | live_jump_19691231_192503_camera0.mp4 | `c53ccc680a1b0cb0…` | 150 | 20 | 13 | 243.04 | 36.46 |
| 190832_camera0 | live_jump_19691231_190832_camera0.mp4 | `dac2a5d8be76a454…` | 150 | 16 | 5 | 260.21 | 39.03 |
| 192056_camera1 | live_jump_19691231_192056_camera1.mp4 | `54340821c58fde51…` | 150 | 3 | 12 | 274.13 | 41.12 |
| 194647_camera1 | live_jump_19691231_194647_camera1.mp4 | `c9c47510bf609df1…` | 150 | 3 | 12 | 245.90 | 36.89 |

Full shas, Jetson source paths and frame counts: `out/prebake/pareto/colab/track_v1_clips.json`
(`clip_table.py`). The videos are **not** tracked in git, and each manifest's
`source.original_path` points to the Jetson
(`/home/dogdiving/Documents/Captstone-Repo/end-to-end-app/data/clips/<video>`). However,
`manifest.clip_video_path` resolves **5/5** X5 clips locally on this Windows host at
`C:\Users\harri\Videos\Dog-Diving-Videos\11-7\live_jump_19691231_*_{right,left}.mp4` (verified
5/5 exact SHA-256 matches this fire), and **28/28** I15(d) clips also resolve locally there
(**18/28**, including `192056_camera1` and `194647_camera1`, are already staged on Google Drive at
`G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy\redetect_staging\clips\<clip>.mp4`).
Check `sha256sum` after upload if fetching fresh; a different file changes `clip_sha` and the
result cannot be compared to the cached baseline.

Expected cost: **193.4 s for the five clips** (sum of the cached `projected_clip_s`, i.e. the
predict path on this desktop). ByteTrack association is not instrumented in any cached artefact,
so treat 193 s as a floor and the tracker's added per-frame cost as **unmeasured** — do not quote
an estimate as if it were a measurement. On a Colab GPU wall-clock will differ in both directions
(different device, same 150 frames per clip); the cached figure is what the artefact says.

### A.4 Command

From the repo root of the Colab copy, with the five videos copied into `clips/` (named
`<clip_id>.mp4`, e.g. `192101_camera0.mp4`, so `clip.stem` matches `analyzed-clips/` instead of
`*_right`/`*_left`):

```bash
python - <<'PY'
import pathlib, sys
sys.path.insert(0, "src")
from dog_diving import detect as D

cfg = D.DetectConfig(
    model_path=pathlib.Path("models/yolo26s-pose_dogs_inflated_clahe_720p.pt"),
    imgsz=1280, conf=0.12, kp_conf=0.30,
    tracker="bytetrack.yaml", device="cuda", max_det=1,
    clahe=True, clahe_clip=2.5, clahe_grid=(8, 8),
    track_coverage_min=0.5,
)
OUT = pathlib.Path("out/track_v1")          # fresh root: cache_key ignores `tracker`
for vid in sorted(pathlib.Path("clips").glob("*.mp4")):
    res = D.detect_clip_tracked(vid, cfg, out_dir=OUT, use_cache=True)
    print(vid.name, "coverage", round(res.track_coverage, 3),
          "tracking_available", res.tracking_available,
          "dominant", res.dominant_track, "ms/f", round(res.timings["ms_per_frame"], 1))
PY
```

`out_dir` **must** be a fresh directory (§0.2). `use_cache=True` on a fresh root both runs and
writes; `use_cache=False` runs but writes nothing.

### A.5 Output location

`out/track_v1/<video stem>/tracks.json` — one cache entry per clip carrying
`records` (with `track_id` populated), `dominant_track`, `tracking_available`,
`track_coverage`, `n_tracked_frames`, `n_dominant_frames`, `n_dominant_with_kp` and `timings`
(exact key list at `src/dog_diving/detect.py:1064-1073`). The record fields are directly
comparable to today's `out/live_jump_*/tracks.json` — today is `tracking_available false /
coverage 0.0 / 0 of 17,400 rows with an id` — but note the tracked writer's entry **omits**
`detector`, `model_sha`, `layout` and `tailset_derived` (the predict-path writer at
`detect.py:894-904` sets them via a file-level header; the tracked one does not). A reader that
needs provenance must take `model_sha` from the file header `doc["model_sha"]`, which both writers
set (`detect.py:1063`), not from the entry.

### A.6 Decision gate

Per clip, group `records` by `track_id` (skip nulls) and take the **longest track's row count**.
Median of those five numbers:

- **≥ 6 rows → viable.** Tracker identity can carry a dominant-track/continuity filter; I15(c)
  proceeds to parameter work (ByteTrack `track_buffer`, `match_thresh`) on the same 5 clips.
- **< 4 rows → dead.** The detector's frame-to-frame continuity is too weak for identity to
  carry the filter, and the false-positive problem must be solved by selection instead (I5's
  `flight_run_drop`, already measured, plus the I15(b) flag as review-only).
- **4 ≤ median < 6 → inconclusive:** report the per-clip numbers and the reason (e.g. a
  stationary handler stealing the id) before spending a second run.

Also record, per clip: number of distinct ids, longest track length, and `track_coverage` — the
12 % (5/41) figure in memo N23 is the module docstring's example, not a suite measurement
(memo §5.5), and this run is what replaces it.

---

## B. I15(d) — 2–3 candidates per frame

### B.1 The schema change

Today one record is one frame: `{frame, nose, tailset, box_conf, track_id, accepted}`
(`src/dog_diving/image_set.py:339-357`, docstring `src/dog_diving/detect.py:9`), and
`max_det=1` is hardcoded at `image_set.py:337` (the `DetectConfig.max_det` field exists but the
shipped predict path does not pass it).

Two options; **B1 is the one to build**, because B2 breaks a contract that is enforced on every
write.

**B1 — candidate list inside the frame row (recommended).** One row per frame is preserved, so
`_check_records` (`src/test_bench/deselection/apply.py:223-228`, which raises
`PrebakeContractError` when frames are not unique and sorted) and every current reader keep
working unchanged:

```json
{"frame": 12,
 "candidates": [{"nose": [...], "tailset": [...], "box_conf": 0.41, "track_id": null, "accepted": true},
                {"nose": [...], "tailset": [...], "box_conf": 0.22, "track_id": null, "accepted": false}],
 "chosen": 0,
 "nose": [...], "tailset": [...], "box_conf": 0.41, "track_id": null, "accepted": true}
```

The top-level fields are the selected candidate (byte-identical semantics for today's consumers);
`candidates` is the full list; `chosen` names the winner. Verified in-source: `_point_from_record`
(`src/dog_diving/trajectory.py:248-260`) and `records_to_track`
(`src/dog_diving/pool/pipeline.py:205-246`) read only the top-level keys.

**B2 — one row per candidate.** Rejected unless the contract is rewritten: it makes frames
non-unique, and `_check_records` is called on every prebake write (`apply.py:427`, `apply.py:468`)
with a hard stop, not a repair — deliberately, because overwriting a technician's deselection is
the one irreversible action in the design.

### B.2 CACHE_VERSION

`src/dog_diving/detect.py:130` is `CACHE_VERSION = 4`. Bump to **5** in the same commit as the
record-shape change: `load_cache` (`detect.py:322-332`) returns `{}` on a version mismatch, so
every warm cache is invalidated rather than mixed with the new shape. Do **not** bump without the
shape change — it would throw away 116 valid entries for nothing.

### B.3 Every consumer of the record shape (grep over `src/`, this fire)

| file:line | what it does with a record |
|---|---|
| `src/dog_diving/image_set.py:336-357` | **the builder** for the shipped path: `max_det=1` hardcoded, one row per frame, `accepted = tail[2] > kp_conf` |
| `src/dog_diving/detect.py:9` | schema docstring |
| `src/dog_diving/detect.py:1014-1017` | record builder on the tracked path (`detect_clip_tracked`) |
| `src/dog_diving/detect.py:130`, `:148`, `:155` | `CACHE_VERSION`, `max_det`, `track_coverage_min` |
| `src/dog_diving/detect.py:293-310` | `cache_key` — what a re-detect does and does not distinguish |
| `src/dog_diving/detect.py:344-420` | `dominant_track`, `track_stats`, `apply_acceptance` (writes `accepted`) |
| `src/dog_diving/detect.py:774-905`, `:921-1076` | the two detect paths and their cache reads/writes |
| `src/dog_diving/trajectory.py:248-260` | `_point_from_record` → `{frame,x,y,kp_conf}` (`accepted` gate) |
| `src/dog_diving/trajectory.py:645` | `build_trajectory` |
| `src/dog_diving/pool/pipeline.py:205-246` | `records_to_track` (accepted-only track, `accepted` default True) |
| `src/test_bench/deselection/apply.py:223-228` | `_check_records` — one-per-frame, sorted, unique; raises |
| `src/test_bench/deselection/apply.py:264-290`, `:420`, `:451-468` | precedence checks, `prebake_clip`, deselect writes (`accepted=False`) |
| `src/test_bench/deselection/features.py:169`, `:198`, `:317`, `:405` | feature table built from accepted rows |
| `src/test_bench/analyze.py:82-85`, `:90` | rewrite `accepted` on deselect; `deselect_detections` |
| `src/test_bench/scoring/arc_2d.py:88-109`, `:129` | `_select` consumes the *point* list (`{frame,x,y,kp_conf}`), not raw records — selection is downstream of acceptance |
| `src/bench_11_7.py:221`, `src/cli_run.py:122` | `build_trajectory(det.records, …)` |
| `src/app_gui.py:2018`, `src/calibrate_tab.py:884` | UI readers of `accepted` / `tailset` |
| `src/test_bench/suite.py:70-83` | `clip_provenance` (the `model_sha` gap, §C) |

`src/test_bench/scoring/arc_2d_centerline.py:45` imports `_select` from `arc_2d`, so a selection
change is inherited by both scoring methods — no second edit.

### B.4 max_det 2–3

Set `max_det=2` (start there; 3 only if 2 shows a second entity on <20 % of the 28 clips). Two
places change: `image_set.py:337` (hardcoded `1` → `int(cfg.max_det)`) and the `DetectConfig`
default (`detect.py:148`) if the default should move. Because `max_det` is **not** in `cache_key`,
the version bump in §B.2 is what keeps the new records from colliding with today's.

### B.5 Clip set

The **28 affected clips** from the 83-clip suite (identical to X4's set; counts are deselected
rows / clip, measured from `analyzed-clips/*/detections.json` this fire, 175 rows total):

```
190321_camera0:1  190453_camera1:1  190832_camera0:16 190832_camera1:2  191116_camera0:4
191312_camera0:7  191952_camera0:6  192056_camera0:13 192056_camera1:3  192101_camera0:27
192148_camera0:14 192148_camera1:2  192240_camera0:5  192503_camera0:20 192503_camera1:2
192557_camera0:12 192807_camera1:2  192953_camera0:14 193413_camera0:1  194059_camera0:2
194148_camera1:1  194647_camera1:3  194725_camera0:3  194934_camera0:3  195014_camera0:3
195501_camera0:1  195725_camera0:3  200306_camera0:4
```

Machine-readable: `out/prebake/pareto/colab/affected_clips.json`.

### B.6 Gate

Per clip, count frames where `len(candidates) >= 2` **and** the second candidate has a non-null
`tailset` with confidence above `kp_conf` and is not the same entity (IoU of the two tailset
points' boxes < 0.5, or different `track_id` once X5 lands):

- second entity found on **≥ 20 % of the 28 clips** (i.e. ≥ 6 clips) → worth pursuing; then
  measure whether it is ever the *right* entity (needs GT, i.e. operator time).
- **no second entity on ≥ 80 % of the 28 clips (≥ 23/28) → dead.** The false positives are not
  a second detection being suppressed; they are one detection in the wrong state, and the fix is
  selection (I5) and the review flag (I15(b)), not a wider `max_det`.

Report also: how many of the 175 deselected rows sit in frames that gained a second candidate —
that is the ceiling of this lever, and it is the number to compare against X4's finding that the
rows are load-bearing.

---

## C. Both: put `model_sha` on the record

Measured this fire (`out/prebake/pareto/colab/verify_tracks.py` and the provenance scan):
**83/83** provenance entries in
`out/prebake/copies/2026-11-25T03-47-16Z/results/2026-11-25T03-47-50.json` have
`model_sha: null`. Cause is narrow: `suite.clip_provenance` reads
`manifest["detections"]["model_sha"]` (`src/test_bench/suite.py:79`), and every analyzed-clip
manifest carries `"detections": {}` (checked on `192101_camera0`). The true value is not missing
from the data — it is in every `tracks.json` entry and in `analyzed-clips/*/detections.json`
provenance: `bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4`, the sha256 of
`models/yolo26s-pose_dogs_inflated_clahe_720p.pt` (verified by hashing the checkpoint this fire).

So no Colab run is needed to fix it: populate `manifest["detections"]["model_sha"]` from the
clip's `tracks.json` entry (or from `detections.json`) at ingest, then re-run the suite once —
the numbers will be identical and reproducible from their own record for the first time. Until
then every result in `out/prebake/` is a number without its model.

## D. What to paste back

1. `out/track_v1/<clip>/tracks.json` for the five clips (after X5), and
   `out/cand2/<clip>/detections.json` + `tracks.json` for the 28 (after I15(d)).
2. The per-clip summary table the snippet prints (coverage, dominant id, ms/frame) so the cached
   baseline (median 251.93 ms/frame, 37.79 s/clip) can be compared to a real tracked run.
3. Any deviation from the config in §A.2 — a different `imgsz`, `conf` or checkpoint makes the
   run incomparable to today's cache and must be recorded as such.

---

### How every number here was obtained (this fire, no detector, no video decode)

| script | reads |
|---|---|
| `colab/verify_tracks.py` | all 116 `out/live_jump_*/tracks.json`; the results JSON provenance (83 clips) |
| `colab/pick_suite_clips.py` | `out/prebake/ab/e5_ctl.csv` (83-clip suite) + `analyzed-clips/*/detections.json` |
| `colab/quote_timings.py` | cached `timings` for the five chosen clips |
| `colab/clip_table.py` | `analyzed-clips/<clip>/manifest.json` (sha, frames, source path) |
| `colab/affected_table.py` | the 28 affected clips and their deselected/accepted counts |
| `colab/update_state_handoff.py` | records `X5` + `I15d` as `BLOCKED` (deferred to Colab) in `STATE.json` and removes `LOCK` |

---

## E. Verification & handoff log

- **2026-11-25 ~19:01 EST (`468b818b6e21`):** wrote initial `COLAB-REDETECT.md` after `X4`, `I15b`, `I5` reached `DONE`; fire aborted with HTTP 402 before removing `LOCK` or emitting final handoff status.
- **2026-11-26 00:18–00:22 EST (`1685676252d5`, `gemini-4-hydrogen`):**
  - Confirmed `STATE.json` has all three no-detect items (`X4`, `I15b`, `I5`) `DONE` and zero new `out/track_v1` / `out/cand2` outputs exist.
  - Re-ran `colab/{verify_tracks,clip_table,affected_table,quote_timings}.py`: `116/116` `predict_v1`, `0/116` `tracking_available`, `0/17400` non-null `track_id`, median `251.93 ms/f` (`37.79 s/clip`), `193.4 s` cached sum across the 5 `X5` clips; `28` affected clips / `175` deselected rows.
  - Verified model checkpoint SHA-256 (`bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4`), `5/5` `X5` local MP4 SHA-256 matches in `C:\Users\harri\Videos\Dog-Diving-Videos\11-7\`, `28/28` `I15(d)` local MP4 availability (`18/28` already in `G:\...\redetect_staging\clips\`), and `src/` line references.
  - Updated §A.3–A.4 with local video paths/naming, ran `colab/update_state_handoff.py` to mark `X5` and `I15d` `BLOCKED` (awaiting Colab) in `STATE.json`, and cleared stale `LOCK`.
- **2026-11-26 04:08 EST:** Confirmed `X4`, `I15b`, `I5` remain `DONE`, `out/track_v1` and `out/cand2` do not exist, and `torch.cuda.is_available()` is `False` on this host (`..\test-bench\.venv\Scripts\python.exe`). Cleared stale `IN_PROGRESS` marker on `X5` left from the 00:48 EST edit and restored `X5` to `BLOCKED` in `STATE.json` (no processable items on this host).
- **2026-11-26 04:21 EST:** Completed **X1** (`out/prebake/pareto/x1/report.md`, `metrics.json`, reproducer `run_x1.py`): re-solving `H`/`K` at implied focal (`446.3`/`446.14 px` camera1, `361.7`/`362.22 px` camera0) passes W3 (`ortho 0.008`) and far-rung 5 ft (< 0.01 % error) but shifts `camera1` distances by only `-0.013 in` (`0/34` drop ≥ 5 in), killing I2 as the +18 in bias fix; bias decomposition shows `+17.27 in` (95.5 %) is `Y_c = 10.5 ft` parallax from `C_x = 26.09 ft` (`Y_gt` mean `8.06 ft`). Advanced `X1` to `DONE` in `STATE.json`; next autonomous item is `X3`.
- **2026-11-26 04:26 EST:** Completed **X3** (`out/prebake/pareto/x3/report.md`, `metrics.json`, reproducer `run_x3.py`): recomputed `rms_px` across all 498 cells (`max_diff = 7.13e-13 px` vs stored, `0.0` vs bake rerun). Overall `r(rms_px, |d - gt|) = +0.0477` (`rho = -0.0397`, `n=378`), `< 0.4` in every window/camera and under `flight_run_drop` (`-0.0220`), killing **I6** as an accuracy confidence gate. Propagated Jacobian crossing uncertainty `cone_sigma_in` reaches `r = +0.3584` (`+0.6044` at `win=all`), still `< 0.5` due to `camera1` `Y`-parallax. Advanced `X3` to `DONE` in `STATE.json`; next autonomous item is `I4`.
- **2026-11-26 04:44 EST:** Completed **I4** (`out/prebake/pareto/i4/report.md`, `metrics.json`, reproducer `run_i4.py`): verified `_cap` saturation (`53/83` identical across `12/20/all`, `72/83` across `20/all`) and evaluated fixed (`4, 6, 8, 12, 20, all`), fallback, and adaptive residual/uncertainty/stability policies across `last_n` and `flight_run_drop` with jump-grouped 2-fold and 5-fold CV. `fixed_20` strictly dominates `fixed_all` (`0` deaths, `+1` `<=5 in` clip `195309_camera0`, `2/2` & `5/5` CV folds) and beats `fixed_8` on paired stable clips (`-0.658 in` `last_n` / `-0.613 in` `flight_run_drop`; `fixed_8`'s low cell mean is a survivorship artifact with `12` deaths). All adaptive RMS/cone/stability policies worsen error (`+0.27..+0.85 in` vs `fixed_20`) and are killed. Advanced `I4` to `DONE` in `STATE.json`; next autonomous item is `I7`.
- **2026-11-26 04:59 EST:** Completed **I7** (`out/prebake/pareto/i7/report.md`, `metrics.json`, reproducer `run_i7.py`): evaluated two-view rules over `45` jumps (`38` double-camera) across `flight_run_drop` and `last_n` (`n = 8, 20, all`). `prefer_cam0` gains `+2` to `+4` scored jumps (`40->42/45` at `flight_run_drop, n=20`; `38->42/45` at `last_n, all`) with `0` deaths and `0` lost `<= 5 in`. Cross-view disagreement stays `19.68 in` median (`flight_run_drop, n=20`) / `22.62 in` (`last_n, all`), `min_rms` degrades error (`+3.84 in` vs `gt0_ref`, `+5.35 in` vs `gt_own`), and `naive_avg`'s `-2.07 in` `judge_in` shift is an opposite-sign bias cancellation (`gt0-judge = -11.61 in` vs `cam1` `Y`-parallax `+17.62 in`) that hurts `gt0` by `+3.34 in`. Advanced `I7` to `DONE` in `STATE.json`; next autonomous item is `I10`.
- **2026-11-26 05:13 EST:** Completed **I10** (`out/prebake/pareto/i10/report.md`, `metrics.json`, reproducer `run_i10.py`): evaluated LOO-by-jump, 5-fold CV, `K`-jump learning curves, and two-view LOO for per-camera `offset`/`scale`/`affine` output calibration. Reproduces `BRAINSTORM-levers.md` on `last_n, n=all` (`18.80 -> 16.79 in` offset, `17.20 in` affine vs `judge_in`); on adopted `flight_run_drop, n=20`, LOO `|d - judge|` drops `17.68 -> 15.57` (`offset`) / `14.93` (`scale`) / `14.29 in` (`affine`, `<=6: 15 -> 25/74`), and `prefer_cam0` drops `16.30 -> 11.02–12.53 in`, while worsening `vs_gt_in` (`14.14 -> 18.01–18.30 in`) due to the `-12.9 in` `gt-judge` offset. Confirmed `~15` judged jumps/cam needed for `affine` (`K=5` overfits to `19.13 in`), and pooled calibration hurts `camera1` (`+2.25 in`). Advanced `I10` to `DONE` in `STATE.json`; next autonomous item is `I9`.
- **2026-11-26 05:30 EST:** Completed **I9** (`out/prebake/pareto/i9/report.md`, `metrics.json`, reproducer `run_i9.py`): tested pre-fit point-count/span/gap/density gates and post-fit fail-closed routing across all 83 clips (`45` jumps, `17` `no_raw` clips). Pre-fit blocks cannot catch `>= 2/4` zero-score clips without killing `8..23` valid `ok` clips (including `<= 5 in` `195014_camera0`, `193304_camera1`, `192503_camera0`, `192025_camera0`) and breaking `no_raw` clips (`pts_feat` gap/empty gates). Every `no_crossing` cell (`112/112` `last_n`, `104/104` `flight_run_drop`) has `raw_a < 0`. Adopting post-fit fail-closed routing (`status != "ok"` -> `few_points` `thin_chain`/`fragmented_chain` or `no_fit` `concave_up_short_arc` with operator reason/action) routes `4/4` zero-score clips and `9/9` `frd20` failures (`42/45` `prefer_cam0` jumps `ok`, `3/45` explicit `few_points`) with `0` regressions, `0` `contract.validate` errors, and `0` `no_raw` diffs (`0/17` SHA mismatches). Advanced `I9` to `DONE` in `STATE.json`; next autonomous item is `I13`.
- **2026-11-26 05:50 EST:** Completed **I13** (`out/prebake/pareto/i13/report.md`, `metrics.json`, reproducer `run_i13.py`): published the reproducible node-level error budget, unified `M1`/`M2`/`M3`/`E5` + `gt_in`/`judge_in` reporting table, and `model_sha` provenance audit (`83` suite clips / `116` `analyzed-clips/*` dirs). Baseline `last_n` matches `results/2026-11-25T03-47-50.json` and `ab/e5_ctl.csv` (`max_diff = 0.0 in`, `0` status mismatches), spanning `15.421` (`M1`), `15.135` (`M2` oracle), `15.167` (`E5` `n=375`), and `9.303 in` (`M3` oracle) vs `gt_in` (`19.991` / `18.595` / `14.805 in` vs `judge_in`). Under the adopted deployable stack (`flight_run_drop, n=20` + `prefer_cam0` + `I9`), `42/45` jumps score `ok` at `8.898 in` vs `gt0_ref` (`16.302 in` vs `judge_in`, `11.020–12.192 in` after `I10` trim), leaving `Y_c = 10.5 ft` parallax (`I1`: `+17.36 in` on `camera1`; `d(Y_gt)` cuts `frd20` clip mean `14.14 -> 8.21 in`, `63.5 % <= 6 in`) and `gt_in` vs `judge_in` (`-13.23 in` signed, `|·|` `14.47 in` mean, `|gt0 - gt1|` `6.76 in` median) as the two dominant remaining error terms. All `116/116` clips match `out/live_jump_*/tracks.json` via `clip_sha`, pinning `model_sha` to `bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4` (`models/yolo26s-pose_dogs_inflated_clahe_720p.pt`; `83/83` non-null and `0` `is_stale` on dry-run). Advanced `I13` to `DONE` in `STATE.json`.
- **2026-11-26 10:45 EST:** Completed **I1** (`out/prebake/pareto/i1/report.md`, `metrics.json`, reproducer `run_i1.py`): evaluated two-view landing-`Y` triangulation across all `38` double-camera jumps (`45` total jumps / `83` clips) under `orig` (`f=960`, `W3` fail) and `X1` implied-focal (`f=362.22/446.14 px`, `W3` pass) plane geometries (`max_diff = 0.0 in`, `0` status mismatches vs baseline). Triangulating `(gt0_px, gt1_px)` validates `X1` `K/R/t` (`Z_gt` median `-0.024 ft` vs `-0.227 ft` `orig`) and measures true `Y_gt_x1` (`7.81 ft` med, `8.20 ft` mean). Sync-free water-plane parabola intersection `X_0(Y) = X_1(Y)` (`parab_orig`) solves uniquely on `32/32` `both_ok` jumps (`flight_run_drop, n=20`), recovers `Y` to `0.517 ft` median (signed `+0.097 ft`), and cuts `camera1` error from `19.66 -> 6.77 in` (`gt0`, `Δ = -12.88 in`) / `20.77 -> 10.20 in` (`gt1`, `Δ = -10.56 in`). 3D triangulation requires `X1` `K/R/t` (`bundle_cy_orig` fails at `89.22 in` vs `Y3d_x1` `0.767 ft` / `fit3_x1` `0.557 ft` / `bundle_ly_x1` `4.24 in` med), while `parab_orig` beats 3D fits on coverage and mean error. Over all `45` jumps (`42/45 ok`), `i1_prefer_cam0` is neutral vs `prefer_cam0` on `gt0` (`8.898 -> 8.778 in`, CI `[-2.69, +2.26]`) and `+2.50 in` vs `judge_in` (`16.302 -> 18.801 in`; `12.54 in` after `I10` LOO offset). Advanced `I1` to `DONE` in `STATE.json`; all autonomous items in the queue are now `DONE`.
- **2026-11-27 13:21 EST:** Completed **X5 / I15(c)** (`out/track_v1/`, `out/prebake/pareto/x5/report.md`, `metrics.json`) on a fresh Colab Tesla T4 session (`x5-pareto`, terminated immediately after download). Numeric gate: median longest track = **7 rows** (`>= 6`, `190832_camera0`: 15, `192503_camera0`: 14, `192101_camera0`: 7, `192056_camera1`: 0, `194647_camera1`: 0). However, on all 3 `camera0` clips, ByteTrack's dominant track locks onto the deselected false-positive object, dropping `5/5` accepted rows on `190832_camera0` and `13/13` on `192503_camera0`. Marked `X5` as `DONE` in `STATE.json`.
- **2026-11-27 13:32 EST:** Completed **I15(d)** (`out/cand2/`, `out/prebake/pareto/i15d/report.md`, `metrics.json`) on a fresh Colab Tesla T4 session (`i15d-pareto`, terminated immediately after download) after implementing B1 schema (`candidates` + `chosen`), `CACHE_VERSION = 5`, and `max_det = 2` (`55/55` detect/deselection unit tests passed). **21/28 clips (75.0%)** have a valid second entity (`tailset` conf > 0.30, box IoU < 0.5), passing the `>= 20%` gate, but only **16/175 (9.1%)** deselected rows sit in frames with a second candidate. Marked `I15d` as `DONE` in `STATE.json`.

