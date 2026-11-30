"""Build the I5 corpus copy: 83 suite clips, detections/manifest/ground_truth only.

Reads:  analyzed-clips/<clip>/{detections.json,manifest.json,ground_truth.json}
Writes: out/prebake/pareto/i5/corpus/<clip>/ (copy) + corpus_manifest.json (sha256)
Nothing outside out/prebake/pareto/i5/ is touched.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil

REPO = r"C:\Users\harri\Documents\GitHub\Dog-Diving-Scoring\test-bench-11-7"
SRC = os.path.join(REPO, "analyzed-clips")
OUT = os.path.join(REPO, "out", "prebake", "pareto", "i5")
CORPUS = os.path.join(OUT, "corpus")
FILES = ("detections.json", "manifest.json", "ground_truth.json")

clips = list(dict.fromkeys(r["clip"] for r in csv.DictReader(
    open(os.path.join(REPO, "out", "prebake", "ab", "e5_ctl.csv")))))
print("clips", len(clips))

if os.path.isdir(CORPUS):
    shutil.rmtree(CORPUS)
os.makedirs(CORPUS)

man = {"source": "analyzed-clips", "files": {}, "n_clips": len(clips)}
for cid in clips:
    cd = os.path.join(CORPUS, cid)
    os.makedirs(cd)
    for f in FILES:
        s = os.path.join(SRC, cid, f)
        if not os.path.exists(s):
            print("MISSING", s)
            continue
        d = os.path.join(cd, f)
        shutil.copy2(s, d)
        h_s = hashlib.sha256(open(s, "rb").read()).hexdigest()
        h_d = hashlib.sha256(open(d, "rb").read()).hexdigest()
        assert h_s == h_d, (s, h_s, h_d)
        man["files"]["%s/%s" % (cid, f)] = h_s
man["all_byte_identical"] = True
json.dump(man, open(os.path.join(OUT, "corpus_manifest.json"), "w"), indent=1)
print("copied", len(man["files"]), "files; all byte-identical")
