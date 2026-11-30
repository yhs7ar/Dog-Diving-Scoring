import json
import os
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLIPS_DIR = Path("/content/clips")
OUT_DIR = Path("/content/out_v5")
MODEL_PATH = "/content/model.pt"
ROI_FITS = json.loads(Path("/content/roi_fits.json").read_text())

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = CLAHE.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def extract_candidates(res, kp_conf=0.10, offset_x=0.0, offset_y=0.0):
    cands = []
    if res.boxes is None or len(res.boxes) == 0:
        return cands
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
    for i in range(len(boxes)):
        b = boxes[i]
        bc = float(confs[i])
        nose = None
        tailset = None
        if kps is not None and i < len(kps):
            if kps.shape[1] > 0:
                nx, ny, nc = kps[i, 0]
                nose = [float(nx + offset_x), float(ny + offset_y), float(nc)]
            if kps.shape[1] > 1:
                tx, ty, tc = kps[i, 1]
                tailset = [float(tx + offset_x), float(ty + offset_y), float(tc)]
        acc = bool(tailset is not None and tailset[2] >= kp_conf)
        cands.append({
            "nose": nose,
            "tailset": tailset,
            "box_conf": bc,
            "box": [float(b[0] + offset_x), float(b[1] + offset_y), float(b[2] + offset_x), float(b[3] + offset_y)],
            "track_id": None,
            "accepted": acc,
        })
    return cands


def make_record(frame_idx, cands):
    accepted = [i for i, c in enumerate(cands) if c["accepted"]]
    chosen = accepted[0] if accepted else (0 if cands else None)
    rec = {"frame": frame_idx, "candidates": cands, "chosen": chosen}
    if chosen is not None:
        c = cands[chosen]
        rec.update({
            "nose": c["nose"],
            "tailset": c["tailset"],
            "box_conf": c["box_conf"],
            "track_id": c["track_id"],
            "accepted": c["accepted"],
        })
    else:
        rec.update({"nose": None, "tailset": None, "box_conf": 0.0, "track_id": None, "accepted": False})
    return rec


def run_full_frame(model, cids, setting_name, augment=False):
    sdir = OUT_DIR / setting_name
    sdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for cid in cids:
        cap = cv2.VideoCapture(str(CLIPS_DIR / f"{cid}.mp4"))
        recs = []
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = apply_clahe(frame)
            res = model.predict(img, imgsz=1280, conf=0.03, max_det=5, augment=augment, device=0, verbose=False)[0]
            cands = extract_candidates(res, kp_conf=0.10)
            recs.append(make_record(fidx, cands))
            fidx += 1
        cap.release()
        doc = {
            "clip_id": cid, "conf": 0.03, "imgsz": 1280, "kp_conf": 0.10, "max_det": 5, "augment": augment,
            "n_frames": fidx, "n_tailset": sum(1 for r in recs if r["tailset"]),
            "n_accepted": sum(1 for r in recs if r["accepted"]), "records": recs,
        }
        (sdir / f"{cid}.raw.json").write_text(json.dumps(doc))
    print(f"[{setting_name}] done {len(cids)} clips in {time.time()-t0:.1f}s", flush=True)


def run_roi_crop(model, cids, crop_half=160):
    sdir = OUT_DIR / "roi_crop"
    sdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for cid in cids:
        info = ROI_FITS[cid]
        exp = info["expected_uv"]
        if not exp:
            (sdir / f"{cid}.raw.json").write_text(json.dumps({"clip_id": cid, "records": []}))
            continue
        cap = cv2.VideoCapture(str(CLIPS_DIR / f"{cid}.mp4"))
        recs = []
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            key = str(fidx)
            if key in exp:
                u, v = exp[key]
                H, W = frame.shape[:2]
                x0 = max(0, int(round(u - crop_half)))
                y0 = max(0, int(round(v - crop_half)))
                x1 = min(W, int(round(u + crop_half)))
                y1 = min(H, int(round(v + crop_half)))
                if x1 - x0 >= 32 and y1 - y0 >= 32:
                    crop = apply_clahe(frame[y0:y1, x0:x1])
                    res = model.predict(crop, imgsz=1280, conf=0.03, max_det=5, device=0, verbose=False)[0]
                    cands = extract_candidates(res, kp_conf=0.10, offset_x=float(x0), offset_y=float(y0))
                    recs.append(make_record(fidx, cands))
            fidx += 1
        cap.release()
        doc = {
            "clip_id": cid, "conf": 0.03, "imgsz": 1280, "kp_conf": 0.10, "max_det": 5, "roi_crop": True,
            "n_frames": fidx, "n_accepted": sum(1 for r in recs if r["accepted"]), "records": recs,
        }
        (sdir / f"{cid}.raw.json").write_text(json.dumps(doc))
    print(f"[roi_crop] done {len(cids)} clips in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    cids = sorted(ROI_FITS.keys())
    run_full_frame(model, cids, "multibox_lowkp", augment=False)
    run_full_frame(model, cids, "tta_lowkp", augment=True)
    run_roi_crop(model, cids)
    with tarfile.open("/content/out_v5.tar.gz", "w:gz") as tar:
        tar.add(OUT_DIR, arcname="out_v5")
    print("ALL DONE, tarred to /content/out_v5.tar.gz", flush=True)
