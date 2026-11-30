"""Closed-loop fallback re-detection + second-round deselection for thin_chain clips."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import manifest as M
from . import suite as S
from .deselection import apply as A
from .deselection import features as F

DEFAULT_BOX_CONF: float = 0.05
DEFAULT_KP_CONF: float = 0.30
PIPELINE_V2_CFG: list[dict[str, Any]] = [{
    "method": "traj_1_2",
    "selection": "flight_run_drop",
    "n_points": 20,
    "takeoff_prior": True,
    "fail_closed_routing": True,
}]


def is_thin_chain(row_or_run: Mapping[str, Any]) -> bool:
    """True when a clip's baseline run failed with ``thin_chain`` (n < 6)."""
    runs = row_or_run.get("runs")
    run = runs[0] if runs else row_or_run
    score = run.get("score") if isinstance(run.get("score"), Mapping) else run
    failure = score.get("failure") or {}
    return failure.get("code") == "thin_chain" or "thin_chain" in str(score.get("warnings") or "")


def filter_raw_records(
    base_records: Sequence[Mapping[str, Any]],
    raw_records: Sequence[Mapping[str, Any]],
    *,
    box_conf: float = DEFAULT_BOX_CONF,
    kp_conf: float = DEFAULT_KP_CONF,
) -> list[dict[str, Any]]:
    """Gate raw detections at ``box_conf``/``kp_conf`` while preserving human deselections."""
    desel = {int(r["frame"]) for r in base_records if r.get("deselected")}
    out: list[dict[str, Any]] = []
    for r in raw_records:
        rec = dict(r)
        frame = int(rec["frame"])
        ts, bc = rec.get("tailset"), rec.get("box_conf")
        if frame in desel:
            rec["deselected"] = True
            rec["accepted"] = False
        else:
            rec["accepted"] = (
                bool(ts) and len(ts) > 2 and ts[2] is not None and float(ts[2]) > kp_conf
                and bc is not None and float(bc) > box_conf
            )
        out.append(rec)
    return out


def apply_fallback_deselection(
    clip_dir: str | Path,
    records: Sequence[Mapping[str, Any]],
    *,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
    config_id: str = "fallback_r1r2r6",
) -> list[dict[str, Any]]:
    """Run ``prebake_clip`` in a scratch dir so source ``analyzed-clips/`` is untouched."""
    cdir = Path(clip_dir)
    rule_map = dict(rules) if rules is not None else A.fallback_rules()
    cfg = A.PrebakeConfig.from_dict({"config_id": config_id, "rules": rule_map})
    with tempfile.TemporaryDirectory(prefix="fallback_desel_") as tmp:
        wdir = Path(tmp) / cdir.name
        wdir.mkdir(parents=True, exist_ok=True)
        for fn in ("manifest.json", "ground_truth.json", "meta.json"):
            src = cdir / fn
            if src.is_file():
                shutil.copy2(src, wdir / fn)
        M.write_json(wdir / "detections.json", list(records))
        return A.prebake_clip(wdir, config=cfg).records


def run_closed_loop_suite(
    clips_root: str | Path,
    baseline_rows: Sequence[Mapping[str, Any]],
    raw_dir: str | Path,
    *,
    box_conf: float = DEFAULT_BOX_CONF,
    kp_conf: float = DEFAULT_KP_CONF,
    rules: Mapping[str, Mapping[str, Any]] | None = None,
    output_calibration: str = "scale",
    single_view_flags: bool = True,
) -> dict[str, Any]:
    """Apply fallback re-detect + deselection to ``thin_chain`` clips and score with pipeline_v2."""
    croot, rdir = Path(clips_root), Path(raw_dir)
    clips: list[dict[str, Any]] = []
    recs_by_clip: dict[str, list[dict[str, Any]]] = {}
    recovered_ids: list[str] = []

    for row in baseline_rows:
        cid = str(row["clip_id"])
        cdir = croot / cid
        man = M.read_manifest(cdir)
        base_recs = M.read_json(cdir / "detections.json")
        recs = base_recs
        rp = rdir / f"{cid}.raw.json"
        if is_thin_chain(row) and rp.is_file():
            raw_recs = json.loads(rp.read_text(encoding="utf-8")).get("records") or []
            gated = filter_raw_records(base_recs, raw_recs, box_conf=box_conf, kp_conf=kp_conf)
            recs = apply_fallback_deselection(cdir, gated, rules=rules)
            recovered_ids.append(cid)
        gt = (M.read_json(cdir / "ground_truth.json")
              if (cdir / "ground_truth.json").is_file()
              else {"gt_in": None, "judge_present": False})
        clips.append({
            "clip_id": cid,
            "points": F.accepted_points(recs),
            "plane_doc": M.clip_plane(man),
            "gt": gt,
            "frame_size": [int(man["meta"]["width"]), int(man["meta"]["height"])],
        })
        recs_by_clip[cid] = recs

    res = S.run_suite(
        clips,
        PIPELINE_V2_CFG,
        output_calibration=output_calibration,
        single_view_flags=single_view_flags,
        records_by_clip=recs_by_clip,
    )
    res["fallback_redetect"] = {
        "box_conf": box_conf,
        "kp_conf": kp_conf,
        "rules": sorted(rules if rules is not None else A.fallback_rules()),
        "n_thin_chain_processed": len(recovered_ids),
        "thin_chain_clips": recovered_ids,
    }
    return res
