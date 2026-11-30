"""Restrict the clip scan to the 83-clip suite (clip list from out/prebake/ab/e5_ctl.csv)
and pick the 5 track_v1 clips with both cameras represented.

Read-only. Writes out/prebake/pareto/colab/suite_clips.json.
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
ctl = os.path.join(ROOT, "out", "prebake", "ab", "e5_ctl.csv")
suite = sorted({row["clip"] for row in csv.DictReader(open(ctl, encoding="utf-8"))})

rows = []
for clip in suite:
    p = os.path.join(ROOT, "analyzed-clips", clip, "detections.json")
    recs = json.load(open(p, encoding="utf-8"))
    des = sum(1 for r in recs if r.get("deselected") is True)
    acc = sum(1 for r in recs if r.get("accepted") is True and r.get("deselected") is not True)
    rows.append({"clip": clip, "n_rows": len(recs), "n_deselected": des, "n_accepted": acc})

affected = [r for r in rows if r["n_deselected"] > 0]
print("suite clips:", len(suite))
print("suite clips with >=1 deselect:", len(affected),
      "| deselected rows:", sum(r["n_deselected"] for r in affected))

by_cam = {"camera0": [], "camera1": []}
for r in affected:
    by_cam[r["clip"].split("_")[-1]].append(r)
for cam, lst in by_cam.items():
    lst.sort(key=lambda r: (-r["n_deselected"], r["clip"]))
    print(cam, "affected:", len(lst), "| top:", [(r["clip"], r["n_deselected"]) for r in lst[:5]])

# 5 clips: top 3 from the camera with more affected clips' worst offenders, balanced 3/2
pick = by_cam["camera0"][:3] + by_cam["camera1"][:2]
print("\nPICK (3x camera0 + 2x camera1, worst deselection load):")
for r in pick:
    print("  %-20s deselected=%2d accepted=%3d" % (r["clip"], r["n_deselected"], r["n_accepted"]))

json.dump({"suite": suite, "rows": rows, "pick": pick},
          open(os.path.join(ROOT, "out", "prebake", "pareto", "colab", "suite_clips.json"),
               "w", encoding="utf-8"), indent=1)
