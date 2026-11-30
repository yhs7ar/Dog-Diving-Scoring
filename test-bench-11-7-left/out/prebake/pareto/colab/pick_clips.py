"""Pick the 5 clips for the track_v1 pass and verify suite/affected-clip counts.

Read-only over analyzed-clips/detections.json. Writes JSON to out/prebake/pareto/colab/.
"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
CLIPS = os.path.join(ROOT, "analyzed-clips")

rows = []
for p in sorted(glob.glob(os.path.join(CLIPS, "*", "detections.json"))):
    clip = os.path.basename(os.path.dirname(p))
    recs = json.load(open(p, encoding="utf-8"))
    n = len(recs)
    des = sum(1 for r in recs if r.get("deselected") is True)
    acc = sum(1 for r in recs if r.get("accepted") is True and r.get("deselected") is not True)
    frames = [r["frame"] for r in recs]
    rows.append({"clip": clip, "n_rows": n, "n_deselected": des, "n_accepted": acc,
                 "frame_span": (max(frames) - min(frames) + 1) if frames else 0})

affected = [r for r in rows if r["n_deselected"] > 0]
top5 = sorted(affected, key=lambda r: (-r["n_deselected"], r["clip"]))[:5]
print("clips with detections.json:", len(rows))
print("clips with >=1 deselected row:", len(affected),
      "| total deselected rows:", sum(r["n_deselected"] for r in affected))
print("top5 by deselected rows:")
for r in top5:
    print("  %-20s rows=%3d deselected=%2d accepted=%3d span=%3d" % (
        r["clip"], r["n_rows"], r["n_deselected"], r["n_accepted"], r["frame_span"]))
print("per-camera of top5:", [("camera1" if c["clip"].endswith("camera1") else "camera0") for c in top5])

out = os.path.join(ROOT, "out", "prebake", "pareto", "colab", "clips.json")
json.dump({"n_clips": len(rows), "affected": affected, "top5": top5}, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out)
