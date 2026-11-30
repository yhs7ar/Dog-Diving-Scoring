"""I15(b) aggregates read back from metrics.json (written by scan.py this fire)."""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.abspath(__file__))
m = json.load(open(os.path.join(ROOT, "metrics.json"), encoding="utf-8"))

aff = m["per_affected_clip"]
paired_aff = [r for r in aff if r["flag_slots"] is not None]
fs = [r["flag_slots"] for r in paired_aff]
ds = [r["deselected"] for r in paired_aff]
dr = [r["detection_rows"] for r in paired_aff]

out = {
    "affected_clips_total": len(aff),
    "affected_clips_paired": len(paired_aff),
    "affected_clips_single_camera": len(aff) - len(paired_aff),
    "flag_slots_on_affected_clips": sum(fs),
    "detection_rows_on_affected_clips": sum(dr),
    "deselected_on_affected_paired_clips": sum(ds),
    "covered_on_affected_paired_clips": sum(r["covered"] for r in paired_aff),
    "flag_slots_per_affected_clip_median": statistics.median(fs),
    "flag_slots_per_affected_clip_mean": sum(fs) / len(fs),
    "flag_slots_per_affected_clip_min_max": [min(fs), max(fs)],
    "clips_with_zero_coverage": [r["clip"] for r in paired_aff
                                 if r["deselected"] > 0 and r["covered"] == 0],
    "clips_with_partial_coverage": [{"clip": r["clip"], "deselected": r["deselected"],
                                     "covered": r["covered"]} for r in paired_aff
                                    if 0 < r["covered"] < r["deselected"]],
    "single_camera_affected": [{"clip": r["clip"], "deselected": r["deselected"]}
                               for r in aff if r["flag_slots"] is None],
    "all_paired_clips_flag_slots_total": m["frame_slots"]["single_view"],
    "all_paired_clips_detection_rows": m["detection_rows"]["single_view"] + m["detection_rows"]["both_view"],
    "deselections_in_both_view_frames": m["detection_rows"]["desel_both"],
    "memo_checks": {
        "memo_single_view_frac_9p5": 0.095,
        "measured_single_view_frac": m["frame_slots"]["single_view_frac_of_slots"],
        "memo_recall_80p0": 0.800,
        "measured_recall": m["recall"]["recall_over_all_175"],
        "memo_rate_single_25p9": 0.259,
        "measured_rate_single": m["detection_rows"]["deselection_rate_single"],
        "memo_rate_both_1p4": 0.014,
        "measured_rate_both": m["detection_rows"]["deselection_rate_both"],
        "memo_rel_risk_18x": 18.0,
        "measured_rel_risk": m["detection_rows"]["relative_risk"],
        "memo_accepted_per_tp_4": 4.0,
        "measured_accepted_per_tp": m["detection_rows"]["accepted_lost_per_true_positive"],
    },
}
with open(os.path.join(ROOT, "aggregates.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
