"""Emit the 28 affected clips (suite) with deselected/accepted counts as a compact table."""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
suite = []
with open(os.path.join(ROOT, "out", "prebake", "ab", "e5_ctl.csv"), encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        if r["clip"] not in suite:
            suite.append(r["clip"])

rows = []
for cid in suite:
    recs = json.load(open(os.path.join(ROOT, "analyzed-clips", cid, "detections.json"), encoding="utf-8"))
    des = sum(1 for r in recs if r.get("deselected"))
    if des:
        rows.append((cid, des, sum(1 for r in recs if r.get("accepted")), len(recs)))

out = os.path.join(ROOT, "out", "prebake", "pareto", "colab", "affected_clips.json")
json.dump([{"clip": c, "deselected": d, "accepted": a, "rows": n} for c, d, a, n in rows],
          open(out, "w", encoding="utf-8"), indent=1)
print("affected clips:", len(rows), "rows total:", sum(r[1] for r in rows))
print(" | ".join(f"{c}:{d}" for c, d, a, n in rows))
