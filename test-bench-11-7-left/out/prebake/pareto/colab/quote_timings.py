"""Quote cached per-clip timings for the 5 chosen track_v1 clips (predict-path baseline)."""
import glob
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
want = ["192101_camera0", "192503_camera0", "190832_camera0", "192056_camera1", "194647_camera1"]

found = {}
for p in glob.glob(os.path.join(ROOT, "out", "live_jump_*", "tracks.json")):
    d = json.load(open(p, encoding="utf-8"))
    dirname = os.path.basename(os.path.dirname(p))
    for k, e in (d.get("entries") or {}).items():
        t = e.get("timings") or {}
        found[dirname] = {"n_frames_clip": e.get("n_frames_clip"),
                          "ms_per_frame": t.get("ms_per_frame"),
                          "projected_clip_s": t.get("projected_clip_s"),
                          "n_frames_processed": e.get("n_frames_processed"),
                          "tracking_available": e.get("tracking_available"),
                          "track_coverage": e.get("track_coverage")}

# map analyzed-clip id -> live_jump dir via manifest source filename
for cid in want:
    man = json.load(open(os.path.join(ROOT, "analyzed-clips", cid, "manifest.json"), encoding="utf-8"))
    stem = os.path.splitext(man["source"]["filename"])[0]
    rec = found.get(stem)
    print(cid, "| video", man["source"]["filename"], "| n_frames", man["meta"]["n_frames"],
          "| cached:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in (rec or {}).items()}))

allp = [v["projected_clip_s"] for v in found.values() if v.get("projected_clip_s")]
print("N dirs matched:", len(found), "median projected_clip_s:", round(statistics.median(allp), 2),
      "sum of the 5:", round(sum(found[os.path.splitext(json.load(open(os.path.join(ROOT,'analyzed-clips',c,'manifest.json'),encoding='utf-8'))['source']['filename'])[0]]['projected_clip_s'] for c in want), 1))
