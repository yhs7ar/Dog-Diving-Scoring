"""I15(b) single-view review flag -- measurement over cached detections only. (v2)

Reads: out/prebake/ab/e5_ctl.csv (suite clip list), analyzed-clips/<clip>/detections.json
Writes: out/prebake/pareto/i15b/metrics.json

Definitions used here (stated so the report can be checked):
  frame-slot  = one (jump, frame index) pair on a double-camera jump
  view sees   = the camera's record at that frame index has tailset != null
  detection row = a record with tailset != null (the null records are placeholders,
                  one per frame per camera, that carry no point and cannot be scored)
  flag        = frame-slot where exactly one of the two views sees the dog

No detector, no video, no writes outside out/prebake/pareto/.
"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, "..", "..", "..", ".."))

ctl = os.path.join(REPO, "out", "prebake", "ab", "e5_ctl.csv")

suite = []
with open(ctl, "r", encoding="utf-8") as fh:
    header = fh.readline().strip().split(",")
    idx = header.index("clip")
    for line in fh:
        parts = line.rstrip("\r\n").split(",")
        if len(parts) <= idx:
            continue
        clip = parts[idx].strip()
        if clip and clip not in suite:
            suite.append(clip)
suite.sort()


def load_rows(clip):
    with open(os.path.join(REPO, "analyzed-clips", clip, "detections.json"), "r",
              encoding="utf-8") as fh:
        return json.load(fh)


def jump_of(clip):
    i = clip.rfind("_camera")
    if i < 0:
        return clip, None
    return clip[:i], int(clip[i + 7:])


clip_rows = {c: load_rows(c) for c in suite}
clip_deselected = {c: sum(1 for r in clip_rows[c] if r.get("deselected") is True) for c in suite}
clip_accepted = {c: sum(1 for r in clip_rows[c] if r.get("accepted") is True) for c in suite}
clip_detrows = {c: sum(1 for r in clip_rows[c] if r.get("tailset") is not None) for c in suite}

jumps = defaultdict(dict)
for clip in suite:
    j, cam = jump_of(clip)
    if cam is not None:
        jumps[j][cam] = clip
paired = {j: v for j, v in jumps.items() if 0 in v and 1 in v}
single_cam = {j: v for j, v in jumps.items() if not (0 in v and 1 in v)}

# frame-length agreement check between paired cameras
frame_len_mismatch = []
for j, cams in sorted(paired.items()):
    if len(clip_rows[cams[0]]) != len(clip_rows[cams[1]]):
        frame_len_mismatch.append([j, len(clip_rows[cams[0]]), len(clip_rows[cams[1]])])

acc = defaultdict(int)
per_clip = []
for j, cams in sorted(paired.items()):
    c0, c1 = clip_rows[cams[0]], clip_rows[cams[1]]
    n = min(len(c0), len(c1))
    pc = {cams[0]: {"flag": 0, "both": 0, "neither": 0, "desel_covered": 0},
          cams[1]: {"flag": 0, "both": 0, "neither": 0, "desel_covered": 0}}
    for f in range(n):
        r0, r1 = c0[f], c1[f]
        s0 = r0.get("tailset") is not None
        s1 = r1.get("tailset") is not None
        acc["slots"] += 1
        cls = "both" if (s0 and s1) else ("single" if (s0 or s1) else "neither")
        acc["slots_" + cls] += 1
        if s0 and not s1:
            acc["slots_cam0_only"] += 1
        if s1 and not s0:
            acc["slots_cam1_only"] += 1
        for cam, r, mine in ((0, r0, s0), (1, r1, s1)):
            det = r.get("tailset") is not None
            de = r.get("deselected") is True
            ac = r.get("accepted") is True
            key = "detrows" if det else "nullrows"
            acc[key + "_" + cls] += 1
            acc[key + "_desel_" + cls] += de
            acc[key + "_accepted_" + cls] += ac
            if de and not det:
                acc["nullrow_deselected"] += 1
            if cls == "single":
                pc[cams[cam]]["flag"] += 1
                if de and det:
                    pc[cams[cam]]["desel_covered"] += 1
            if cls == "both":
                pc[cams[cam]]["both"] += 1
            if cls == "neither":
                pc[cams[cam]]["neither"] += 1

    for c in (cams[0], cams[1]):
        per_clip.append({
            "clip": c, "jump": j, "paired_jump": True,
            "rows": len(clip_rows[c]), "detection_rows": clip_detrows[c],
            "deselected": clip_deselected[c], "accepted": clip_accepted[c],
            "flag_slots": pc[c]["flag"], "both_view_slots": pc[c]["both"],
            "desel_in_flag_slots": pc[c]["desel_covered"],
            "desel_uncovered": clip_deselected[c] - pc[c]["desel_covered"],
        })

for c in suite:
    j, cam = jump_of(c)
    if j in paired:
        continue
    per_clip.append({
        "clip": c, "jump": j, "paired_jump": False,
        "rows": len(clip_rows[c]), "detection_rows": clip_detrows[c],
        "deselected": clip_deselected[c], "accepted": clip_accepted[c],
        "flag_slots": None, "both_view_slots": None,
        "desel_in_flag_slots": None, "desel_uncovered": None,
    })

suite_deselected = sum(clip_deselected.values())
desel_paired = sum(clip_deselected[c] for c in suite if jump_of(c)[0] in paired)
desel_singlecam = sum(clip_deselected[c] for c in suite if jump_of(c)[0] in single_cam)

flag_slots = acc["slots_single"]
deselected_in_flag = acc["detrows_desel_single"]
acc_in_flag = acc["detrows_accepted_single"]
det_single = acc["detrows_single"]
det_both = acc["detrows_both"]

# clips where the flag would surface every deselection, and those where it surfaces none
cov = []
for row in per_clip:
    if row["deselected"] == 0:
        continue
    if not row["paired_jump"]:
        cov.append((row["clip"], row["deselected"], None, None, row["detection_rows"]))
        continue
    cov.append((row["clip"], row["deselected"], row["desel_in_flag_slots"],
                row["flag_slots"], row["detection_rows"]))

metrics = {
    "sources": {
        "suite_list": "out/prebake/ab/e5_ctl.csv (clip column, deduped)",
        "detections": "analyzed-clips/<clip>/detections.json",
    },
    "suite": {
        "clips": len(suite), "rows": sum(len(r) for r in clip_rows.values()),
        "detection_rows": sum(clip_detrows.values()),
        "accepted_rows": sum(clip_accepted.values()),
        "deselected_rows": suite_deselected,
        "clips_with_deselection": sum(1 for c in suite if clip_deselected[c] > 0),
        "clips_with_deselection_ids": [c for c in suite if clip_deselected[c] > 0],
    },
    "jumps": {
        "jumps_in_suite": len(jumps), "paired_jumps": len(paired),
        "single_camera_jumps": len(single_cam), "single_camera_jump_ids": sorted(single_cam),
        "frame_len_mismatch": frame_len_mismatch,
    },
    "frame_slots": {
        "slots": acc["slots"],
        "both_view": acc["slots_both"],
        "cam0_only": acc.get("slots_cam0_only"),
        "cam1_only": acc.get("slots_cam1_only"),
        "neither": acc["slots_neither"],
        "single_view": flag_slots,
        "single_view_frac_of_slots": flag_slots / acc["slots"],
        "both_view_frac_of_slots": acc["slots_both"] / acc["slots"],
    },
    "detection_rows": {
        "single_view": det_single, "both_view": det_both,
        "desel_single": deselected_in_flag, "desel_both": acc["detrows_desel_both"],
        "accepted_single": acc_in_flag, "accepted_both": acc["detrows_accepted_both"],
        "deselection_rate_single": deselected_in_flag / det_single if det_single else None,
        "deselection_rate_both": acc["detrows_desel_both"] / det_both if det_both else None,
        "relative_risk": ((deselected_in_flag / det_single) / (acc["detrows_desel_both"] / det_both))
        if det_single and det_both and acc["detrows_desel_both"] else None,
        "flag_precision_as_removal_rule": deselected_in_flag / det_single if det_single else None,
        "accepted_lost_per_true_positive": acc_in_flag / deselected_in_flag if deselected_in_flag else None,
        "single_view_frac_of_detection_rows": det_single / (det_single + det_both),
    },
    "null_placeholder_rows": {
        "nullrow_deselected": acc["nullrow_deselected"],
        "note": "records with tailset null; count only to show they carry no view",
    },
    "recall": {
        "deselected_rows_all": suite_deselected,
        "deselected_rows_in_paired_jumps": desel_paired,
        "deselected_rows_in_single_camera_jumps": desel_singlecam,
        "flagged_deselected_rows": deselected_in_flag,
        "recall_over_all_175": deselected_in_flag / suite_deselected,
        "recall_over_paired_jump_rows_only": deselected_in_flag / desel_paired,
        "single_camera_jump_deselections_pct_of_all": desel_singlecam / suite_deselected,
    },
    "per_affected_clip": [
        {"clip": c, "deselected": d, "covered": cov_d, "flag_slots": fs, "detection_rows": dr}
        for (c, d, cov_d, fs, dr) in cov
    ],
    "per_clip": per_clip,
}

with open(os.path.join(ROOT, "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, indent=2)

print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_clip", "per_affected_clip")}, indent=2))
print("--- affected paired clips: deselected / covered-by-flag / flag_slots / detection_rows ---")
for r in metrics["per_affected_clip"]:
    cvg = "--" if r["covered"] is None else r["covered"]
    fs_ = "--" if r["flag_slots"] is None else r["flag_slots"]
    print(f'{r["clip"]:<18} {r["deselected"]:>3} {str(cvg):>3} {str(fs_):>4} {r["detection_rows"]:>4}')
tot_d = sum(r["deselected"] for r in metrics["per_affected_clip"])
tot_c = sum(r["covered"] for r in metrics["per_affected_clip"] if r["covered"] is not None)
print(f'affected total deselected={tot_d} covered={tot_c}')
