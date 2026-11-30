"""Headless Colab YOLO re-detection runner at box_conf=0.03, kp_conf=0.30."""
import json
import sys
import tarfile
import time
from pathlib import Path

BASE = Path("/content/work")
BASE.mkdir(parents=True, exist_ok=True)
for _tp in sorted(Path("/content").glob("*.tar.gz")):
    with tarfile.open(_tp, "r:gz") as _tf:
        _tf.extractall(BASE)
print("extracted", len(list((BASE / "clips").glob("*.mp4"))), "clips", flush=True)
sys.path.insert(0, str(BASE / "src"))

import torch  # noqa: E402
from dog_diving import detect as D  # noqa: E402
from dog_diving.detect import DetectConfig  # noqa: E402

CONF = 0.03
IMGSZ = 1280
KP = 0.30
MODEL = BASE / "models" / "yolo26s-pose_dogs_inflated_clahe_720p.pt"
CLIPS = BASE / "clips"
OUT = BASE / "out"
OUT.mkdir(parents=True, exist_ok=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} cuda={torch.cuda.is_available()} dev={dev}", flush=True)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0), flush=True)

cfg = DetectConfig(
    model_path=MODEL,
    conf=CONF,
    kp_conf=KP,
    imgsz=IMGSZ,
    device=("0" if dev == "cuda" else "cpu"),
)
todo = json.loads((BASE / "clips_to_run.json").read_text(encoding="utf-8"))
model = D.load_model(cfg)
print(f"model loaded; {len(todo)} clips to process", flush=True)

t0 = time.time()
for i, cid in enumerate(todo):
    outp = OUT / f"{cid}.raw.json"
    clip = CLIPS / f"{cid}.mp4"
    res = D.detect_clip(clip, cfg, use_cache=False, model=model, out_dir=OUT)
    recs = res.records
    ts = sum(1 for r in recs if r.get("tailset"))
    doc = {
        "clip_id": cid,
        "conf": CONF,
        "imgsz": IMGSZ,
        "kp_conf": KP,
        "n_frames": res.n_frames_processed,
        "n_tailset": ts,
        "n_accepted": res.n_accepted,
        "records": recs,
    }
    outp.write_text(json.dumps(doc), encoding="utf-8")
    el = time.time() - t0
    print(f"[{i+1}/{len(todo)}] {cid}: frames={res.n_frames_processed} "
          f"tailset={ts} acc={res.n_accepted} ({el:.0f}s)", flush=True)

tar_out = Path("/content/redetect_out.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    for p in sorted(OUT.glob("*.raw.json")):
        tf.add(p, arcname=p.name)
print(f"DONE {len(todo)} clips in {time.time()-t0:.0f}s -> {tar_out}", flush=True)
