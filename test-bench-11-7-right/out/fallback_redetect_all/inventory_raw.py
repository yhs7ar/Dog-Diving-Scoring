import json
from pathlib import Path

res_path = Path("analyzed-clips/results/2026-11-27T20-00-32.json")
data = json.loads(res_path.read_text(encoding="utf-8"))
clips = data["rows"]
print(f"Total clips in baseline JSON: {len(clips)}")

raw_local = Path("out/fallback_redetect/raw")
raw_gdrive = Path("G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging/out")

cached = {}
missing = []
for c in clips:
    cid = c["clip_id"]
    p1 = raw_local / f"{cid}.raw.json"
    p2 = raw_gdrive / f"{cid}.raw.json"
    if p1.exists():
        cached[cid] = str(p1)
    elif p2.exists():
        cached[cid] = str(p2)
    else:
        missing.append({"clip_id": cid, "video_path": c.get("video_path")})

print(f"Cached: {len(cached)}, Missing: {len(missing)}")
out_missing = Path("out/fallback_redetect_all/missing_raw_clips.json")
out_missing.write_text(json.dumps(missing, indent=2), encoding="utf-8")
out_cached = Path("out/fallback_redetect_all/cached_raw_map.json")
out_cached.write_text(json.dumps(cached, indent=2), encoding="utf-8")
