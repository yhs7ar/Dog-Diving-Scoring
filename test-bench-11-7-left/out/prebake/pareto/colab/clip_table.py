"""Collect the clip identity table for the Colab runbook (video name, sha, frames, cached cost)."""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
want = ["192101_camera0", "192503_camera0", "190832_camera0", "192056_camera1", "194647_camera1"]
by_stem = {}
for p in glob.glob(os.path.join(ROOT, "out", "live_jump_*", "tracks.json")):
    d = json.load(open(p, encoding="utf-8"))
    for k, e in (d.get("entries") or {}).items():
        by_stem[os.path.basename(os.path.dirname(p))] = e.get("timings") or {}

lines = []
for cid in want:
    man = json.load(open(os.path.join(ROOT, "analyzed-clips", cid, "manifest.json"), encoding="utf-8"))
    src = man["source"]
    stem = os.path.splitext(src["filename"])[0]
    t = by_stem.get(stem, {})
    lines.append({
        "clip": cid, "video": src["filename"], "sha256": src["sha256"],
        "n_frames": man["meta"]["n_frames"], "fps": man["meta"]["fps"],
        "size": (man["meta"]["width"], man["meta"]["height"]),
        "cached_ms_per_frame": round(t.get("ms_per_frame", float("nan")), 2),
        "cached_projected_clip_s": round(t.get("projected_clip_s", float("nan")), 2),
        "jetson_path": src["original_path"],
    })
print(json.dumps(lines, indent=1))
json.dump(lines, open(os.path.join(ROOT, "out", "prebake", "pareto", "colab", "track_v1_clips.json"),
                      "w", encoding="utf-8"), indent=1)
