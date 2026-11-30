import json
import math
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLIPS_DIR = Path("/content/clips")
OUT_DIR = Path("/content/out_v6")
MODEL_PATH = "/content/model.pt"
ROI_FITS = json.loads(Path("/content/roi_fits.json").read_text())

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_clahe(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = CLAHE.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)


def extract_candidates(res, kp_conf=0.25, offset_x=0.0, offset_y=0.0, flip_w=None):
    cands = []
    if res.boxes is None or len(res.boxes) == 0:
        return cands
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
    for i in range(len(boxes)):
        b = boxes[i]
        bc = float(confs[i])
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if flip_w is not None:
            x1, x2 = float(flip_w - x2), float(flip_w - x1)
        nose = None
        tailset = None
        if kps is not None and i < len(kps):
            if kps.shape[1] > 0:
                nx, ny, nc = kps[i, 0]
                nx = float(flip_w - nx) if flip_w is not None else float(nx)
                nose = [nx + offset_x, float(ny) + offset_y, float(nc)]
            if kps.shape[1] > 1:
                tx, ty, tc = kps[i, 1]
                tx = float(flip_w - tx) if flip_w is not None else float(tx)
                tailset = [tx + offset_x, float(ty) + offset_y, float(tc)]
        acc = bool(tailset is not None and tailset[2] >= kp_conf)
        cands.append({
            "nose": nose,
            "tailset": tailset,
            "box_conf": bc,
            "box": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
            "track_id": None,
            "accepted": acc,
        })
    return cands


def box_iou(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / (a1 + a2 - inter + 1e-9)


def nms_candidates(cands, iou_thresh=0.50, max_det=5):
    ordered = sorted(cands, key=lambda c: c["box_conf"], reverse=True)
    kept = []
    for c in ordered:
        if any(box_iou(c["box"], k["box"]) > iou_thresh for k in kept):
            continue
        kept.append(c)
        if len(kept) >= max_det:
            break
    return kept


def make_record(frame_idx, cands):
    accepted = [i for i, c in enumerate(cands) if c["accepted"]]
    chosen = accepted[0] if accepted else (0 if cands else None)
    rec = {"frame": frame_idx, "candidates": cands, "chosen": chosen}
    if chosen is not None:
        c = cands[chosen]
        rec.update({"nose": c["nose"], "tailset": c["tailset"], "box_conf": c["box_conf"], "track_id": c["track_id"], "accepted": c["accepted"]})
    else:
        rec.update({"nose": None, "tailset": None, "box_conf": 0.0, "track_id": None, "accepted": False})
    return rec


def run_full_frame_and_tta(model, cids):
    for name in ("multibox_kp30", "multibox_kp25", "flip_tta_kp30"):
        (OUT_DIR / name).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for cid in cids:
        cap = cv2.VideoCapture(str(CLIPS_DIR / f"{cid}.mp4"))
        recs_30, recs_25, recs_tta = [], [], []
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            H, W = frame.shape[:2]
            img = apply_clahe(frame)
            res = model.predict(img, imgsz=1280, conf=0.03, max_det=5, device=0, verbose=False)[0]
            c25 = extract_candidates(res, kp_conf=0.25)
            c30 = [{**c, "accepted": bool(c["tailset"] is not None and c["tailset"][2] >= 0.30)} for c in c25]
            recs_25.append(make_record(fidx, c25))
            recs_30.append(make_record(fidx, c30))

            img_flip = cv2.flip(img, 1)
            res_f = model.predict(img_flip, imgsz=1280, conf=0.03, max_det=5, device=0, verbose=False)[0]
            cf = extract_candidates(res_f, kp_conf=0.30, flip_w=W)
            merged = nms_candidates(c30 + cf, iou_thresh=0.50, max_det=5)
            recs_tta.append(make_record(fidx, merged))
            fidx += 1
        cap.release()
        for name, recs, kp in (("multibox_kp30", recs_30, 0.30), ("multibox_kp25", recs_25, 0.25), ("flip_tta_kp30", recs_tta, 0.30)):
            doc = {"clip_id": cid, "conf": 0.03, "imgsz": 1280, "kp_conf": kp, "max_det": 5, "n_frames": fidx, "n_accepted": sum(1 for r in recs if r["accepted"]), "records": recs}
            (OUT_DIR / name / f"{cid}.raw.json").write_text(json.dumps(doc))
    print(f"[full_frame + flip_tta] done {len(cids)} clips in {time.time()-t0:.1f}s", flush=True)


def run_roi_crop_640_gated(model, cids, crop_half=320, gate_px=50.0):
    sdir = OUT_DIR / "roi_crop_640_gated"
    sdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for cid in cids:
        exp = ROI_FITS[cid]["expected_uv"]
        if not exp:
            (sdir / f"{cid}.raw.json").write_text(json.dumps({"clip_id": cid, "records": []}))
            continue
        cap = cv2.VideoCapture(str(CLIPS_DIR / f"{cid}.mp4"))
        recs, fidx = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            key = str(fidx)
            if key in exp:
                u, v = exp[key]
                H, W = frame.shape[:2]
                x0, y0 = max(0, int(round(u - crop_half))), max(0, int(round(v - crop_half)))
                x1, y1 = min(W, int(round(u + crop_half))), min(H, int(round(v + crop_half)))
                if x1 - x0 >= 32 and y1 - y0 >= 32:
                    crop = apply_clahe(frame[y0:y1, x0:x1])
                    res = model.predict(crop, imgsz=640, conf=0.03, max_det=5, device=0, verbose=False)[0]
                    cands = extract_candidates(res, kp_conf=0.25, offset_x=float(x0), offset_y=float(y0))
                    gated = [c for c in cands if c["tailset"] is not None and math.hypot(c["tailset"][0] - u, c["tailset"][1] - v) <= gate_px]
                    recs.append(make_record(fidx, gated))
            fidx += 1
        cap.release()
        doc = {"clip_id": cid, "conf": 0.03, "imgsz": 640, "kp_conf": 0.25, "max_det": 5, "roi_crop": True, "gate_px": gate_px, "n_frames": fidx, "n_accepted": sum(1 for r in recs if r["accepted"]), "records": recs}
        (sdir / f"{cid}.raw.json").write_text(json.dumps(doc))
    print(f"[roi_crop_640_gated] done {len(cids)} clips in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    cids = sorted(ROI_FITS.keys())
    run_full_frame_and_tta(model, cids)
    run_roi_crop_640_gated(model, cids)
    with tarfile.open("/content/out_v6.tar.gz", "w:gz") as tar:
        tar.add(OUT_DIR, arcname="out_v6")
    print("ALL DONE, tarred to /content/out_v6.tar.gz", flush=True)
