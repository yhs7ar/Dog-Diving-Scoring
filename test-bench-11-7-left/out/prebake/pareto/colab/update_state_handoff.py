"""Record X5 and I15d as BLOCKED (deferred to user Colab session) in STATE.json, then drop LOCK."""
from __future__ import annotations

import json
import os
from datetime import datetime

OUT = os.path.join(
    r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7",
    "out",
    "prebake",
    "pareto",
)

sp = os.path.join(OUT, "STATE.json")
with open(sp, encoding="utf-8") as f:
    st = json.load(f)

ts = datetime.now().astimezone().isoformat(timespec="minutes")

st["items"]["X5"] = {
    "name": "X5 / I15(c) — tracker identity (5-clip track_v1 pass)",
    "status": "BLOCKED",
    "verdict": "BLOCKED — needs Colab GPU re-detect (0/116 cached tracks.json ran tracking)",
    "report": "out/prebake/pareto/COLAB-REDETECT.md",
    "metrics": "out/prebake/pareto/colab/track_v1_clips.json",
    "gate": {
        "caches_checked": 116,
        "detectors": {"predict_v1": 116},
        "tracking_available_true": 0,
        "track_coverage_distinct": [0.0],
        "stored_rows": 17400,
        "rows_with_track_id_nonnull": 0,
        "median_ms_per_frame": 251.93,
        "median_projected_clip_s": 37.79,
        "probe_clips": 5,
        "probe_cached_projected_s_sum": 193.4,
        "probe_local_videos_sha_verified": "5/5",
        "model_sha": "bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4",
    },
    "next": "Run §A in out/prebake/pareto/COLAB-REDETECT.md in a Colab GPU session; viable if median longest track >= 6 rows, dead if < 4.",
    "finished": ts,
}

st["items"]["I15d"] = {
    "name": "I15(d) — multi-candidate per frame (max_det 2-3)",
    "status": "BLOCKED",
    "verdict": "BLOCKED — needs schema change (B1), CACHE_VERSION 4->5 bump, and Colab GPU re-detect on 28 affected clips",
    "report": "out/prebake/pareto/COLAB-REDETECT.md",
    "metrics": "out/prebake/pareto/colab/affected_clips.json",
    "gate": {
        "affected_clips": 28,
        "deselected_rows": 175,
        "local_videos_available": "28/28",
        "gdrive_staging_available": "18/28",
        "results_model_sha_null": "83/83",
        "cache_version_current": 4,
        "cache_version_target": 5,
    },
    "next": "After X5, apply schema B1 + CACHE_VERSION=5 + max_det=2 and run §B in out/prebake/pareto/COLAB-REDETECT.md in Colab; dead if no 2nd entity on >= 23/28 clips.",
    "finished": ts,
}

st["updated"] = ts
with open(sp, "w", encoding="utf-8") as f:
    json.dump(st, f, indent=1)

print("STATE.json:", {k: v["status"] for k, v in st["items"].items()})

lk = os.path.join(OUT, "LOCK")
if os.path.exists(lk):
    os.remove(lk)
print("LOCK removed:", not os.path.exists(lk))
