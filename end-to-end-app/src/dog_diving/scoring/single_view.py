"""Single-view review flags (XOR across paired camera frames, non-mutating)."""
from __future__ import annotations

from typing import Any, Sequence


def _has_view(rec: dict | None) -> bool:
    """True when ``rec`` carries a non-null tailset keypoint."""
    return bool(rec is not None and rec.get("tailset") is not None)


def _annotate_records(records: Sequence[dict] | None, flags: dict[int, bool] | None
                      ) -> list[dict] | None:
    """Return non-mutating copies with ``single_view_flag`` attached."""
    if records is None:
        return None
    return [
        {**r, "single_view_flag": (None if flags is None else flags.get(int(r.get("frame", i))))}
        for i, r in enumerate(records)
    ]


def compute_single_view_flags(cam0_records: Sequence[dict] | None,
                              cam1_records: Sequence[dict] | None) -> dict[str, Any]:
    """Compute single-view review flags (flag only, never auto-remove or mutate).

    A paired frame-slot is flagged when ``xor(tailset_cam0 != None, tailset_cam1 != None)``.
    For single-camera jumps (either input ``None``), returns ``paired_jump=False`` and
    empty flag sets.
    """
    if cam0_records is None or cam1_records is None:
        return {
            "paired_jump": False,
            "flags": {}, "by_frame": {}, "view_by_frame": {},
            "flagged_frames": [], "cam0_only_frames": [], "cam1_only_frames": [],
            "both_view_frames": [], "neither_frames": [],
            "n_slots": 0, "n_single_view": 0, "n_both_view": 0,
            "n_cam0_only": 0, "n_cam1_only": 0, "n_neither": 0,
            "single_view_frac": 0.0,
            "cam0_records": _annotate_records(cam0_records, None),
            "cam1_records": _annotate_records(cam1_records, None),
        }

    map0 = {int(r.get("frame", i)): r for i, r in enumerate(cam0_records)}
    map1 = {int(r.get("frame", i)): r for i, r in enumerate(cam1_records)}
    frames = sorted(set(map0) & set(map1))
    flags: dict[int, bool] = {}
    view_by_frame: dict[int, str] = {}
    buckets: dict[str, list[int]] = {"both": [], "cam0_only": [], "cam1_only": [], "neither": []}
    flagged: list[int] = []
    for f in frames:
        s0, s1 = _has_view(map0[f]), _has_view(map1[f])
        flag = bool(s0 ^ s1)
        view = "both" if (s0 and s1) else ("cam0_only" if s0 else ("cam1_only" if s1 else "neither"))
        flags[f] = flag
        view_by_frame[f] = view
        buckets[view].append(f)
        if flag:
            flagged.append(f)

    n_slots = len(frames)
    return {
        "paired_jump": True,
        "flags": flags, "by_frame": dict(flags), "view_by_frame": view_by_frame,
        "flagged_frames": flagged,
        "cam0_only_frames": buckets["cam0_only"],
        "cam1_only_frames": buckets["cam1_only"],
        "both_view_frames": buckets["both"],
        "neither_frames": buckets["neither"],
        "n_slots": n_slots,
        "n_single_view": len(flagged),
        "n_both_view": len(buckets["both"]),
        "n_cam0_only": len(buckets["cam0_only"]),
        "n_cam1_only": len(buckets["cam1_only"]),
        "n_neither": len(buckets["neither"]),
        "single_view_frac": (len(flagged) / n_slots) if n_slots else 0.0,
        "cam0_records": _annotate_records(cam0_records, flags),
        "cam1_records": _annotate_records(cam1_records, flags),
    }
