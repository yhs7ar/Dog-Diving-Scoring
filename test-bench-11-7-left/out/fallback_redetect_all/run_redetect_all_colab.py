"""Colab-side runner for high-recall YOLO pose detection across all 116 clips."""
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK = Path("/content/redetect_work")
WORK.mkdir(parents=True, exist_ok=True)

for tf_path in sorted(Path("/content").glob("*.tar.gz")):
    if tf_path.name == "redetect_all_out.tar.gz":
        continue
    print(f"Extracting {tf_path.name}...", flush=True)
    with tarfile.open(tf_path, "r:gz") as tf:
        tf.extractall(WORK)

sys.path.insert(0, str(WORK / "src"))

import torch  # noqa: E402
from dog_diving import detect as D  # noqa: E402
from dog_diving.detect import DetectConfig  # noqa: E402

CONF = float(os.environ.get("CONF", "0.01"))
IMGSZ = int(os.environ.get("IMGSZ", "1280"))
KP = float(os.environ.get("KP_CONF", "0.15"))
MAX_DET = int(os.environ.get("MAX_DET", "3"))

MODEL = WORK / "models" / "yolo26s-pose_dogs_inflated_clahe_720p.pt"
CLIPS = WORK / "clips"
OUT = WORK / "raw_out"
OUT.mkdir(exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} cuda={torch.cuda.is_available()} dev={dev}", flush=True)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), flush=True)

cfg = DetectConfig(
    model_path=MODEL,
    conf=CONF,
    kp_conf=KP,
    imgsz=IMGSZ,
    max_det=MAX_DET,
    device=("0" if dev == "cuda" else "cpu"),
)
print("cfg:", cfg.as_dict(), flush=True)

todo = json.loads((WORK / "clips_to_run.json").read_text(encoding="utf-8"))
model = D.load_model(cfg)
print(f"model loaded; {len(todo)} clips to process", flush=True)

t0 = time.time()
for i, cid in enumerate(todo):
    outp = OUT / f"{cid}.raw.json"
    clip = CLIPS / f"{cid}.mp4"
    try:
        res = D.detect_clip(clip, cfg, use_cache=False, model=model, out_dir=OUT)
        recs = res.records
        ts = sum(1 for r in recs if r.get("tailset"))
        doc = {
            "clip_id": cid,
            "conf": CONF,
            "imgsz": IMGSZ,
            "kp_conf": KP,
            "max_det": MAX_DET,
            "n_frames": res.n_frames_processed,
            "n_tailset": ts,
            "n_accepted": res.n_accepted,
            "records": recs,
        }
        outp.write_text(json.dumps(doc), encoding="utf-8")
        el = time.time() - t0
        print(
            f"[{i+1}/{len(todo)}] {cid}: frames={res.n_frames_processed} "
            f"tailset={ts} acc={res.n_accepted} ({el:.0f}s elapsed)",
            flush=True,
        )
    except Exception as e:  # noqa: BLE001
        import traceback
        print(f"[{i+1}/{len(todo)}] ERR {cid}: {e}", flush=True)
        traceback.print_exc()

out_tar = Path("/content/redetect_all_out.tar.gz")
with tarfile.open(out_tar, "w:gz") as tf:
    for p in sorted(OUT.glob("*.raw.json")):
        tf.add(p, arcname=p.name)
print(f"DONE {len(todo)} clips in {time.time()-t0:.0f}s -> {out_tar} ({out_tar.stat().st_size/1e6:.2f} MB)", flush=True)
