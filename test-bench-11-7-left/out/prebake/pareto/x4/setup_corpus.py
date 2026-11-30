"""X4 — build the two corpora: A (deselected rows re-admitted) and B (control).

Reads ONLY out/prebake/ab/e5_ctl.csv (the 83-clip suite order) and
analyzed-clips/<clip>/{detections,manifest,ground_truth}.json.
Writes only under out/prebake/pareto/x4/.
"""
import csv
import json
import os
import shutil

BASE = r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7"
SRC = os.path.join(BASE, "analyzed-clips")
OUT = os.path.join(BASE, "out", "prebake", "pareto", "x4")
FILES = ("detections.json", "manifest.json", "ground_truth.json")

suite = []
with open(os.path.join(BASE, "out", "prebake", "ab", "e5_ctl.csv"), newline="") as fh:
    for row in csv.DictReader(fh):
        if row["clip"] not in suite:
            suite.append(row["clip"])

clips, flips = [], {}
for cid in suite:
    recs = json.load(open(os.path.join(SRC, cid, "detections.json")))
    n = sum(1 for r in recs if r.get("deselected") is True)
    if n:
        clips.append(cid)
        flips[cid] = n

methods = [
    {"method": "traj_1_2", "n_points": n, "selection": "last_n"}
    for n in (4, 6, 8, 12, 20, "all")
]

for variant in ("corpus_a", "corpus_b"):
    root = os.path.join(OUT, variant)
    if os.path.isdir(root):
        shutil.rmtree(root)
    for cid in clips:
        cd = os.path.join(root, cid)
        os.makedirs(cd, exist_ok=True)
        for f in FILES:
            shutil.copy2(os.path.join(SRC, cid, f), os.path.join(cd, f))

# Variant A: flip every deselected row to accepted. B stays byte-identical.
changed = {}
for cid in clips:
    p = os.path.join(OUT, "corpus_a", cid, "detections.json")
    recs = json.load(open(p))
    n = 0
    for r in recs:
        if r.get("deselected") is True:
            r["deselected"] = False
            r["accepted"] = True
            n += 1
    json.dump(recs, open(p, "w"), indent=1)
    changed[cid] = n

for variant in ("corpus_a", "corpus_b"):
    cfg = {"clips": clips, "methods": methods}
    json.dump(cfg, open(os.path.join(OUT, f"cfg_{variant[-1]}.json"), "w"), indent=1)

manifest = {"n_clips": len(clips), "flips": flips, "changed_in_a": changed,
            "total_rows_flipped": sum(changed.values()),
            "files_copied": list(FILES), "methods": methods}
json.dump(manifest, open(os.path.join(OUT, "corpus_manifest.json"), "w"), indent=1)
print(json.dumps({k: manifest[k] for k in ("n_clips", "total_rows_flipped")}))
