"""Inspect all 116 clips in analyzed-clips/ for ground_truth, detections, and deselection labels."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLIPS_DIR = ROOT / "analyzed-clips"
BASELINE_PATH = CLIPS_DIR / "results" / "2026-11-27T20-00-32.json"

baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
baseline_rows = {r["clip_id"]: r for r in baseline["rows"]}

clip_dirs = sorted([d for d in CLIPS_DIR.iterdir() if d.is_dir() and d.name != "results"])
print(f"Total clip dirs: {len(clip_dirs)}")

n_ok_clips = []
missing_gt_in_clips = []
other_fail_clips = []

for d in clip_dirs:
    cid = d.name
    gt_path = d / "ground_truth.json"
    det_path = d / "detections.json"
    traj_path = d / "trajectory.json"
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
    dets = json.loads(det_path.read_text(encoding="utf-8")) if det_path.exists() else None
    traj = json.loads(traj_path.read_text(encoding="utf-8")) if traj_path.exists() else None

    b_row = baseline_rows.get(cid, {})
    b_run = b_row.get("runs", [{}])[0]
    b_status = b_run.get("status")
    has_gt_in = gt.get("gt_in") is not None

    # Count accepted / dropped in detections.json
    n_det = len(dets) if isinstance(dets, list) else 0
    n_acc = sum(1 for r in dets if r.get("accepted") is True) if isinstance(dets, list) else 0
    n_drop = sum(1 for r in dets if r.get("accepted") is False) if isinstance(dets, list) else 0
    n_none = sum(1 for r in dets if r.get("accepted") is None) if isinstance(dets, list) else 0

    info = {
        "clip_id": cid,
        "b_status": b_status,
        "has_gt_in": has_gt_in,
        "n_det": n_det,
        "n_acc": n_acc,
        "n_drop": n_drop,
        "n_none": n_none,
    }
    if b_status == "ok" and has_gt_in:
        n_ok_clips.append(info)
    elif not has_gt_in:
        missing_gt_in_clips.append(info)
    else:
        other_fail_clips.append(info)

print(f"\nBaseline n_ok (status=='ok' and has_gt_in): {len(n_ok_clips)}")
print(f"Missing gt_in: {len(missing_gt_in_clips)}")
print(f"Other fail (has_gt_in but status!='ok'): {len(other_fail_clips)}")

print("\n--- Missing gt_in clips ---")
for x in missing_gt_in_clips:
    print(f"  {x['clip_id']}: b_status={x['b_status']}, n_det={x['n_det']}, n_acc={x['n_acc']}, n_drop={x['n_drop']}, n_none={x['n_none']}")

print("\n--- Other fail clips ---")
for x in other_fail_clips:
    print(f"  {x['clip_id']}: b_status={x['b_status']}, n_det={x['n_det']}, n_acc={x['n_acc']}, n_drop={x['n_drop']}, n_none={x['n_none']}")
