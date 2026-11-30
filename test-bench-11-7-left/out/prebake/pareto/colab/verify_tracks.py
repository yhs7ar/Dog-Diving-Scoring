"""Verify tracker-identity facts across every cached tracks.json.

Read-only. Writes nothing outside out/prebake/pareto/colab/.
"""
import glob
import json
import statistics
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
paths = sorted(glob.glob(os.path.join(ROOT, "out", "live_jump_*", "tracks.json")))

detectors = {}
n_entries = 0
n_tracking_true = 0
coverage_vals = []
n_rows = 0
n_trackid_nonnull = 0
per_clip_rows = {}
ms_per_frame = []
projected = []
keys_seen = set()
entry_sample = None
clip_ids = []

for p in paths:
    d = json.load(open(p, encoding="utf-8"))
    clip = os.path.basename(os.path.dirname(p))
    clip_ids.append(clip)
    entries = d.get("entries") or {}
    if entry_sample is None and entries:
        entry_sample = entries
    clip_rows = 0
    for k, e in entries.items():
        n_entries += 1
        key = e.get("key") or {}
        det = key.get("detector")
        detectors[det] = detectors.get(det, 0) + 1
        keys_seen.update(key.keys())
        if e.get("tracking_available") is True:
            n_tracking_true += 1
        if "track_coverage" in e:
            coverage_vals.append(e["track_coverage"])
        recs = e.get("records") or []
        for r in recs:
            n_rows += 1
            clip_rows += 1
            if r.get("track_id") is not None:
                n_trackid_nonnull += 1
        t = e.get("timings") or {}
        if "ms_per_frame" in t:
            ms_per_frame.append(t["ms_per_frame"])
        if "projected_clip_s" in t:
            projected.append(t["projected_clip_s"])
    per_clip_rows[clip] = clip_rows

print("tracks.json files:", len(paths))
print("distinct clip dirs:", len(set(clip_ids)))
print("entries:", n_entries)
print("detectors:", json.dumps(detectors))
print("entry.key fields:", sorted(keys_seen))
print("tracking_available true:", n_tracking_true, "/", n_entries)
if coverage_vals:
    print("track_coverage distinct:", sorted(set(coverage_vals))[:10], "n=", len(coverage_vals))
print("stored rows:", n_rows, " rows with track_id not null:", n_trackid_nonnull)
print("clips with zero rows:", sum(1 for v in per_clip_rows.values() if v == 0))
print("rows per clip: median", statistics.median(per_clip_rows.values()), "min", min(per_clip_rows.values()), "max", max(per_clip_rows.values()))
if ms_per_frame:
    print("timings ms_per_frame: n=%d median=%.2f min=%.2f max=%.2f" % (
        len(ms_per_frame), statistics.median(ms_per_frame), min(ms_per_frame), max(ms_per_frame)))
if projected:
    print("timings projected_clip_s: n=%d median=%.2f min=%.2f max=%.2f" % (
        len(projected), statistics.median(projected), min(projected), max(projected)))
if entry_sample:
    k0 = next(iter(entry_sample))
    e0 = dict(entry_sample[k0])
    if "records" in e0:
        e0["records"] = (e0["records"][:2], "len=%d" % len(entry_sample[k0]["records"]))
    print("sample entry:", json.dumps(e0)[:900])
