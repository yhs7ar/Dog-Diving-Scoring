"""Colab re-detection runner — low box conf to test model recall on <20-det maps.

Runs dog_diving.detect.detect_clip on each staged clip ONE time at the LOWEST box
conf (env CONF, default 0.03), kp_conf=0.30 (accept gate unchanged), max_det=1.
Every frame's record carries box_conf, so the three box-conf views
(0.12 / 0.06 / 0.03) are recovered post-hoc — a single inference pass.

Writes out/<clip_id>.raw.json = {clip_id, conf, imgsz, n_frames, records}.
Resumable: skips a clip whose .raw.json already exists (progress survives a
Colab timeout / disconnect).

Launch detached so a long run never blocks the notebook cell (see colab-mcp
timeout discipline):
  !nohup python run_redetect.py > redetect.log 2>&1 &
"""
import json
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))

import torch  # noqa: E402
from dog_diving import detect as D  # noqa: E402
from dog_diving.detect import DetectConfig  # noqa: E402

CONF = float(os.environ.get("CONF", "0.03"))
IMGSZ = int(os.environ.get("IMGSZ", "1280"))
KP = float(os.environ.get("KP_CONF", "0.30"))
MODEL = BASE / "models" / "yolo26s-pose_dogs_inflated_clahe_720p.pt"
CLIPS = BASE / "clips"
OUT = BASE / "out"
OUT.mkdir(exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} cuda={torch.cuda.is_available()} dev={dev}", flush=True)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), flush=True)

cfg = DetectConfig(model_path=MODEL, conf=CONF, kp_conf=KP, imgsz=IMGSZ, device=("0" if dev == "cuda" else "cpu"))
print("cfg:", cfg.as_dict(), flush=True)

todo = json.load(open(BASE / "clips_to_run.json"))
RUN_LIMIT = int(os.environ.get("RUN_LIMIT", "0"))  # >0 = pilot only the first N
if RUN_LIMIT:
    todo = todo[:RUN_LIMIT]

# Drive is a FUSE mount: cv2 seeking on it is slow/flaky. Copy each mp4 to local
# /content first, then detect from ext4.
import shutil
LOCAL = Path(os.environ.get("LOCAL_TMP", "/content/redetect_tmp"))
LOCAL.mkdir(parents=True, exist_ok=True)

model = D.load_model(cfg)
print(f"model loaded; {len(todo)} clips to process", flush=True)

t0 = time.time()
for i, cid in enumerate(todo):
    outp = OUT / f"{cid}.raw.json"
    if outp.exists():
        print(f"[{i+1}/{len(todo)}] skip {cid}", flush=True)
        continue
    src_clip = CLIPS / f"{cid}.mp4"
    clip = src_clip
    try:
        if str(BASE).startswith("/content/drive"):
            clip = LOCAL / f"{cid}.mp4"
            if not clip.is_file() or clip.stat().st_size != src_clip.stat().st_size:
                shutil.copy2(src_clip, clip)
        res = D.detect_clip(clip, cfg, use_cache=False, model=model, out_dir=OUT)
        recs = res.records
        ts = sum(1 for r in recs if r.get("tailset"))
        doc = {"clip_id": cid, "conf": CONF, "imgsz": IMGSZ, "kp_conf": KP,
               "n_frames": res.n_frames_processed, "n_tailset": ts,
               "n_accepted": res.n_accepted, "records": recs}
        json.dump(doc, open(outp, "w"))
        el = time.time() - t0
        print(f"[{i+1}/{len(todo)}] {cid}: frames={res.n_frames_processed} tailset={ts} "
              f"acc={res.n_accepted}  ({el:.0f}s elapsed)", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"[{i+1}/{len(todo)}] ERR {cid}: {e}", flush=True)
        traceback.print_exc()
print(f"DONE {len(todo)} clips in {time.time()-t0:.0f}s", flush=True)
