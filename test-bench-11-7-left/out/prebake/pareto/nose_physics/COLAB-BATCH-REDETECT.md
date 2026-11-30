# COLAB BATCH RE-DETECTION RUNBOOK (`X5` + `I15(d)` + `M10b`)

Unified single-session GPU runbook batching **all** deferred inference/compute from `dockdogs-pareto-runner` (`out/prebake/pareto/COLAB-REDETECT.md`) together with **`M10b` nose-confident / tailset-occluded frame recovery** for the Nose Physics study.

## 0. Shared Session Invariants (Non-Negotiable)
- **Model checkpoint:** `models/yolo26s-pose_dogs_inflated_clahe_720p.pt` — verify SHA-256 `bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4` before running.
- **Inference settings (parity with cached baseline):** `imgsz=1280`, `conf=0.12`, `clahe=True`, `clahe_clip=2.5`, `clahe_grid=(8, 8)`, `device="cuda"`.
- **Never write to `analyzed-clips/` or `out/live_jump_*/tracks.json`:** `cache_key()` does not include `tracker`, `max_det`, or `kp_conf` acceptance logic, so every batch writes to its own fresh output root (`out/track_v1/`, `out/cand2/`, `out/nose_recover/`).
- **Local video staging (Windows host -> Colab `clips/<clip_id>.mp4`):**
  - All `83` suite clips resolve locally at `C:\Users\harri\Videos\Dog-Diving-Videos\11-7\live_jump_19691231_*_{right,left}.mp4` (rename to `<clip_id>.mp4` so `clip.stem` matches `analyzed-clips/`).
  - `18/28` `I15(d)` clips are already staged on Google Drive at `G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy\redetect_staging\clips\<clip>.mp4`.

---

## Batch 1 — `X5 / I15(c)`: ByteTrack Tracker Identity (`5` Clips, `out/track_v1/`)

- **From `dockdogs-pareto-runner` (`COLAB-REDETECT.md` §A):** Tests whether ByteTrack (`bytetrack.yaml`, `persist=True`, `max_det=1`, `kp_conf=0.30`) produces usable multi-frame `track_id`s (today `0/17,400` rows have `track_id`).
- **Clip set (`5` worst manual-deselection clips, `out/prebake/pareto/colab/track_v1_clips.json`):**
  `192101_camera0`, `192503_camera0`, `190832_camera0`, `192056_camera1`, `194647_camera1`.
- **Gate:** Median longest-track length across the 5 clips `>= 6` rows -> viable; `< 4` -> dead; `4..5` -> inconclusive.

```python
import pathlib, sys
sys.path.insert(0, "src")
from dog_diving import detect as D

X5_CLIPS = ["192101_camera0", "192503_camera0", "190832_camera0", "192056_camera1", "194647_camera1"]
cfg = D.DetectConfig(
    model_path=pathlib.Path("models/yolo26s-pose_dogs_inflated_clahe_720p.pt"),
    imgsz=1280, conf=0.12, kp_conf=0.30,
    tracker="bytetrack.yaml", device="cuda", max_det=1,
    clahe=True, clahe_clip=2.5, clahe_grid=(8, 8), track_coverage_min=0.5,
)
OUT = pathlib.Path("out/track_v1")
for cid in X5_CLIPS:
    vid = pathlib.Path("clips") / f"{cid}.mp4"
    res = D.detect_clip_tracked(vid, cfg, out_dir=OUT, use_cache=True)
    print(cid, "cov=", round(res.track_coverage, 3), "avail=", res.tracking_available,
          "dom=", res.dominant_track, "ms/f=", round(res.timings["ms_per_frame"], 1))
```

---

## Batch 2 & Batch 3 (Combined Single GPU Pass!) — `I15(d)` Multi-Candidate (`max_det=2`) + `M10b` Nose-Confident Recovery (`83` Suite Clips)

Instead of running YOLO twice, run **one single `model.predict(..., max_det=2, conf=0.12)` pass** over all `83` suite clips (which is a strict superset of `I15(d)`'s `28` affected clips in `out/prebake/pareto/colab/affected_clips.json`), recording **all candidates per frame** with raw `[x, y, conf]` for both `nose` and `tailset` **without** dropping low-`tailset` rows:

- **Serves `I15(d)` (`out/cand2/`, `28` affected clips):** Implements schema B1 (`candidates[]` + `chosen` + top-level winner, `CACHE_VERSION=5`). Gate: second distinct entity (`tailset[2] > 0.30`, box IoU `< 0.5`) found on `>= 6/28` (`>= 20%`) clips -> viable; `< 6/28` -> dead.
- **Serves `M10b` (`out/nose_recover/`, all `83` suite clips):** Captures every frame where **`nose[2] > 0.30` while `tailset[2] <= 0.30`** (or where a lower `conf=0.05` pass recovers splash-occluded `tailset` frames during tailset-first water entry). Downstream offline code reconstructs missing `tailset` as $\hat{\text{tailset}}_t = \text{nose}_t - \hat{\vec{b}}(t)$ using the pre-splash pitch/length envelope.

```python
import hashlib, json, pathlib, sys
import cv2
from ultralytics import YOLO

MODEL_PATH = pathlib.Path("models/yolo26s-pose_dogs_inflated_clahe_720p.pt")
EXPECTED_SHA = "bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4"
actual_sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
assert actual_sha == EXPECTED_SHA, f"SHA mismatch: {actual_sha}"

model = YOLO(str(MODEL_PATH))
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
OUT_CAND2 = pathlib.Path("out/cand2")
OUT_NOSE = pathlib.Path("out/nose_recover")

for vid in sorted(pathlib.Path("clips").glob("*.mp4")):
    cid = vid.stem
    cap = cv2.VideoCapture(str(vid))
    records, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        proc = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        res = model.predict(proc, imgsz=1280, conf=0.12, max_det=2, device="cuda", verbose=False)[0]
        cands = []
        if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
            kxy = res.keypoints.xy.cpu().numpy()
            kcf = res.keypoints.conf.cpu().numpy()
            bxy = res.boxes.xyxy.cpu().numpy()
            bcf = res.boxes.conf.cpu().numpy()
            for j in range(len(bcf)):
                nose = [float(kxy[j][0][0]), float(kxy[j][0][1]), float(kcf[j][0])]
                tail = [float(kxy[j][1][0]), float(kxy[j][1][1]), float(kcf[j][1])]
                cands.append({
                    "nose": nose, "tailset": tail,
                    "box_xyxy": [float(v) for v in bxy[j]], "box_conf": float(bcf[j]),
                    "track_id": None,
                    "accepted": tail[2] > 0.30,
                    "accepted_nose_only": (nose[2] > 0.30) and (tail[2] <= 0.30),
                })
        top = cands[0] if cands else {"nose": None, "tailset": None, "box_conf": None, "track_id": None, "accepted": False}
        records.append({
            "frame": idx, "candidates": cands, "chosen": 0 if cands else None,
            "nose": top["nose"], "tailset": top["tailset"],
            "box_conf": top["box_conf"], "track_id": None, "accepted": top["accepted"],
        })
        idx += 1
    cap.release()
    payload = {"schema": "cand2_nose_recover/1", "cache_version": 5, "model_sha": actual_sha,
               "clip_id": cid, "imgsz": 1280, "conf": 0.12, "max_det": 2, "records": records}
    for root in (OUT_CAND2, OUT_NOSE):
        d = root / cid
        d.mkdir(parents=True, exist_ok=True)
        (d / "detections.json").write_text(json.dumps(payload), encoding="utf-8")
    n_nose_only = sum(1 for r in records if any(c.get("accepted_nose_only") for c in r["candidates"]))
    n_two = sum(1 for r in records if len(r["candidates"]) >= 2)
    print(f"{cid}: frames={idx} multi_cand={n_two} nose_only_recover={n_nose_only}")
```

## Return Artifacts Checklist
1. `out/track_v1/<clip>/tracks.json` (5 clips, Batch 1 — `X5 / I15(c)`).
2. `out/cand2/<clip>/detections.json` (28 affected clips, Batch 2 — `I15(d)`).
3. `out/nose_recover/<clip>/detections.json` (83 suite clips, Batch 3 — `M10b`).
4. Printed console summary tables (coverage/longest track/ms per frame for Batch 1; `multi_cand` and `nose_only_recover` counts per clip for Batch 2+3).
