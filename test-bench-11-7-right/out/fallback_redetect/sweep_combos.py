"""Sweep box_conf thresholds x deselection rule subsets on thin_chain clips."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as M  # noqa: E402
from test_bench import suite as S  # noqa: E402
from test_bench.deselection import apply as A  # noqa: E402
from test_bench.deselection import features as F  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
RAW_DIR = OUT_DIR / "raw"
CLIPS_ROOT = REPO / "analyzed-clips"
BASELINE_JSON = CLIPS_ROOT / "results" / "2026-11-27T20-00-32.json"

SUITE_CFG = [{
    "method": "traj_1_2",
    "selection": "flight_run_drop",
    "n_points": 20,
    "takeoff_prior": True,
    "fail_closed_routing": True,
}]

RULE_SETS: dict[str, dict[str, dict[str, Any]]] = {
    "none": {},
    "A3_B5": {"A3": {}, "B5": {}},
    "A_all": {"A1": {}, "A2": {}, "A3": {}, "A4": {}},
    "A3_A4": {"A3": {}, "A4": {}},
    "A3_B1": {"A3": {}, "B1": {}},
    "A3_R1_R2": {"A3": {}, "R1": {}, "R2": {}},
    "A3_R3px": {"A3": {}, "R3": {"form": "px"}},
    "A3_R5": {"A3": {}, "R5": {}},
    "A3_R1_R2_R5": {"A3": {}, "R1": {}, "R2": {}, "R5": {}},
    "A_R1_R2_R5": {"A1": {}, "A2": {}, "A3": {}, "A4": {}, "R1": {}, "R2": {}, "R5": {}},
}


def load_base():
    doc = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    thin_ids = [r["clip_id"] for r in doc["rows"] if "thin_chain" in str(r)]
    clips, recs = [], {}
    for row in doc["rows"]:
        cid = row["clip_id"]
        cdir = CLIPS_ROOT / cid
        man = M.read_manifest(cdir)
        r = M.read_json(cdir / "detections.json")
        gt = (M.read_json(cdir / "ground_truth.json")
              if (cdir / "ground_truth.json").is_file()
              else {"gt_in": None, "judge_present": False})
        clips.append({
            "clip_id": cid,
            "points": F.accepted_points(r),
            "plane_doc": M.clip_plane(man),
            "gt": gt,
            "frame_size": [int(man["meta"]["width"]), int(man["meta"]["height"])],
        })
        recs[cid] = r
    return clips, recs, thin_ids


def build_recs(cid: str, thresh: float) -> list[dict[str, Any]]:
    base = M.read_json(CLIPS_ROOT / cid / "detections.json")
    desel = {int(r["frame"]) for r in base if r.get("deselected")}
    raw = json.loads((RAW_DIR / f"{cid}.raw.json").read_text(encoding="utf-8"))["records"]
    out = []
    for r in raw:
        rec = dict(r)
        f = int(rec["frame"])
        ts, bc = rec.get("tailset"), rec.get("box_conf")
        if f in desel:
            rec["deselected"] = True
            rec["accepted"] = False
        else:
            rec["accepted"] = (
                bool(ts) and len(ts) > 2 and ts[2] is not None and float(ts[2]) > 0.30
                and bc is not None and float(bc) > thresh
            )
        out.append(rec)
    return out


def eval_arm(base_clips, base_recs, thin_ids, thresh: float, rname: str, rules: dict) -> dict[str, Any]:
    work = OUT_DIR / "_sweep_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cfg = A.PrebakeConfig.from_dict({"config_id": rname, "rules": rules}) if rules else None

    updated = {}
    for cid in thin_ids:
        recs = build_recs(cid, thresh)
        if cfg is not None:
            cdir = work / cid
            cdir.mkdir()
            for fn in ("manifest.json", "ground_truth.json", "meta.json"):
                src = CLIPS_ROOT / cid / fn
                if src.is_file():
                    shutil.copy2(src, cdir / fn)
            M.write_json(cdir / "detections.json", recs)
            recs = A.prebake_clip(cdir, config=cfg).records
        updated[cid] = recs
    shutil.rmtree(work)

    clips = []
    recs_map = dict(base_recs)
    for c in base_clips:
        cid = c["clip_id"]
        if cid in updated:
            recs_map[cid] = updated[cid]
            cn = dict(c)
            cn["points"] = F.accepted_points(updated[cid])
            clips.append(cn)
        else:
            clips.append(c)

    res = S.run_suite(clips, SUITE_CFG, output_calibration="scale", single_view_flags=True, records_by_clip=recs_map)
    m1_errs = [r["runs"][0]["score_error_in"] for r in res["rows"] if r["runs"][0].get("score_error_in") is not None]
    le5 = sum(1 for e in m1_errs if e <= 5.0)
    m1, jmp = res["M1"]["vs_gt"], res["jump"]["vs_gt0"]
    return {
        "thresh": thresh, "rules": rname,
        "m1_ok": res["M1"]["n_ok"],
        "m1_mean": round(m1["mean"], 3),
        "m1_med": round(m1["median"], 3),
        "le5": le5,
        "jmp_ok": res["jump"]["n_ok"],
        "jmp_mean": round(jmp["mean"], 3),
        "jmp_med": round(jmp["median"], 3),
    }


def main() -> int:
    base_clips, base_recs, thin_ids = load_base()
    rows = []
    for thresh in (0.03, 0.04, 0.05, 0.06, 0.08):
        for rname, rules in RULE_SETS.items():
            row = eval_arm(base_clips, base_recs, thin_ids, thresh, rname, rules)
            rows.append(row)
            print(f"conf={thresh:.2f} {rname:12s} | M1: {row['m1_ok']}/116 mean={row['m1_mean']:6.3f} med={row['m1_med']:6.3f} <=5={row['le5']:2d} "
                  f"| jump: {row['jmp_ok']}/58 mean={row['jmp_mean']:6.3f} med={row['jmp_med']:6.3f}", flush=True)
    (OUT_DIR / "sweep_combos.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
