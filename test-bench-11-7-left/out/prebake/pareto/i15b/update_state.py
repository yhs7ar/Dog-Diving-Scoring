"""Update out/prebake/pareto/STATE.json after the I15(b) fire (Python only)."""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
PARE = os.path.abspath(os.path.join(ROOT, ".."))
STATE = os.path.join(PARE, "STATE.json")

with open(STATE, "r", encoding="utf-8") as fh:
    st = json.load(fh)

m = json.load(open(os.path.join(ROOT, "metrics.json"), encoding="utf-8"))
a = json.load(open(os.path.join(ROOT, "aggregates.json"), encoding="utf-8"))

st["items"]["I15b"] = {
    "name": "single-view review flag",
    "status": "DONE",
    "verdict": "PASS as review flag (fails as removal rule: precision 25.9 %)",
    "report": "out/prebake/pareto/i15b/report.md",
    "metrics": "out/prebake/pareto/i15b/metrics.json",
    "gate": {
        "suite_clips": m["suite"]["clips"],
        "deselected_rows": m["recall"]["deselected_rows_all"],
        "flagged_deselected_rows": m["recall"]["flagged_deselected_rows"],
        "recall_over_all_175": m["recall"]["recall_over_all_175"],
        "recall_over_paired_jumps": m["recall"]["recall_over_paired_jump_rows_only"],
        "uncoverable_single_camera_jump_rows": m["recall"]["deselected_rows_in_single_camera_jumps"],
        "flag_slots": m["frame_slots"]["single_view"],
        "frame_slots": m["frame_slots"]["slots"],
        "single_view_frac": m["frame_slots"]["single_view_frac_of_slots"],
        "precision_flag": m["detection_rows"]["flag_precision_as_removal_rule"],
        "rate_single": m["detection_rows"]["deselection_rate_single"],
        "rate_both": m["detection_rows"]["deselection_rate_both"],
        "relative_risk": m["detection_rows"]["relative_risk"],
        "accepted_lost_per_true_positive": m["detection_rows"]["accepted_lost_per_true_positive"],
        "flag_slots_on_affected_clips": a["flag_slots_on_affected_clips"],
        "detection_rows_on_affected_clips": a["detection_rows_on_affected_clips"],
        "n26_confirmed": True,
        "n26_corrections": [
            "relative risk 19.0x, not 18x (unrounded rates)",
            "as a filter it loses 2.86 accepted rows per true positive, not ~4",
        ],
    },
    "next": "No further bake for I15(b). Next fire: item 3 I5 / I15(a) selector sweep.",
    "finished": "2026-11-25T18:10-05:00",
}

order = st.get("order", ["X4", "I15b", "I5", "X5", "I15d"])
st["order"] = order
st["updated"] = "2026-11-25T18:10-05:00"

with open(STATE, "w", encoding="utf-8") as fh:
    json.dump(st, fh, indent=1)
print(json.dumps(st["items"]["I15b"]["gate"], indent=1))
print("statuses:", {k: v["status"] for k, v in st["items"].items()})
