"""Closed-loop fallback re-detection experiment for thin_chain (n < 6) clips."""
from __future__ import annotations

import json
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as M  # noqa: E402
from test_bench import suite as S  # noqa: E402
from test_bench.deselection import apply as A  # noqa: E402
from test_bench.deselection import features as F  # noqa: E402

BASELINE_JSON = REPO / "analyzed-clips" / "results" / "2026-11-27T20-00-32.json"
CLIPS_ROOT = REPO / "analyzed-clips"
OUT_DIR = Path(__file__).resolve().parent
RAW_DIR = OUT_DIR / "raw"

SUITE_CFG = [{
    "method": "traj_1_2",
    "selection": "flight_run_drop",
    "n_points": 20,
    "takeoff_prior": True,
    "fail_closed_routing": True,
}]


def load_baseline_clips() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[str]]:
    base_doc = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    thin_ids = [r["clip_id"] for r in base_doc["rows"] if "thin_chain" in str(r)]
    clips: list[dict[str, Any]] = []
    recs_by_clip: dict[str, list[dict[str, Any]]] = {}
    for row in base_doc["rows"]:
        cid = row["clip_id"]
        cdir = CLIPS_ROOT / cid
        man = M.read_manifest(cdir)
        recs = M.read_json(cdir / "detections.json")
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
    return clips, recs_by_clip, thin_ids


def build_fallback_records(cid: str, conf_thresh: float) -> list[dict[str, Any]]:
    base = M.read_json(CLIPS_ROOT / cid / "detections.json")
    desel = {int(r["frame"]) for r in base if r.get("deselected")}
    raw = json.loads((RAW_DIR / f"{cid}.raw.json").read_text(encoding="utf-8"))["records"]
    out: list[dict[str, Any]] = []
    for r in raw:
        rec = dict(r)
        f = int(rec["frame"])
        ts, bc = rec.get("tailset"), rec.get("box_conf")
        if f in desel:
            rec["deselected"] = True
            rec["accepted"] = False
        else:
            ok = (bool(ts) and len(ts) > 2 and ts[2] is not None and float(ts[2]) > 0.30
                  and bc is not None and float(bc) > conf_thresh)
            rec["accepted"] = ok
        out.append(rec)
    return out


def apply_desel_to_thin(
    thin_ids: list[str],
    conf_thresh: float,
    rules: dict[str, dict[str, Any]] | None,
    arm_name: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    work = OUT_DIR / f"_work_{arm_name}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cfg = A.PrebakeConfig.from_dict({"config_id": arm_name, "rules": rules or {}}) if rules else None
    updated: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for cid in thin_ids:
        recs = build_fallback_records(cid, conf_thresh)
        n_raw = sum(1 for r in recs if r.get("accepted"))
        if cfg is not None:
            cdir = work / cid
            cdir.mkdir()
            for fn in ("manifest.json", "ground_truth.json", "meta.json"):
                src = CLIPS_ROOT / cid / fn
                if src.is_file():
                    shutil.copy2(src, cdir / fn)
            M.write_json(cdir / "detections.json", recs)
            res = A.prebake_clip(cdir, config=cfg)
            recs = res.records
            n_rej = res.n_rejected
        else:
            n_rej = 0
        n_after = sum(1 for r in recs if r.get("accepted"))
        updated[cid] = recs
        counts[cid] = {"raw_acc": n_raw, "rejected": n_rej, "after_desel": n_after}
    shutil.rmtree(work)
    return updated, counts


def summarize_arm(res: dict[str, Any]) -> dict[str, Any]:
    m1_errs = [r["runs"][0]["score_error_in"] for r in res["rows"]
               if r["runs"][0].get("score_error_in") is not None]
    le5 = sum(1 for e in m1_errs if e <= 5.0)
    m1 = res["M1"]["vs_gt"]
    jmp = res["jump"]["vs_gt0"]
    return {
        "M1": {
            "n_ok": res["M1"]["n_ok"],
            "n_total": res["M1"]["n_total"],
            "mean": round(m1["mean"], 3) if m1["mean"] is not None else None,
            "median": round(m1["median"], 3) if m1["median"] is not None else None,
            "le_5_in": le5,
            "le_5_pct": round(100.0 * le5 / len(m1_errs), 1) if m1_errs else None,
            "le_3_in": m1["le_3_in"],
            "le_6_in": m1["le_6_in"],
        },
        "jump": {
            "n_ok": res["jump"]["n_ok"],
            "n_jumps": res["jump"]["n_jumps"],
            "vs_gt0_n_ok": jmp["n_ok"],
            "vs_gt0_mean": round(jmp["mean"], 3) if jmp["mean"] is not None else None,
            "vs_gt0_median": round(jmp["median"], 3) if jmp["median"] is not None else None,
        },
    }


def main() -> int:
    base_clips, base_recs, thin_ids = load_baseline_clips()
    base_res = S.run_suite(
        base_clips, SUITE_CFG,
        output_calibration="scale", single_view_flags=True, records_by_clip=base_recs,
    )
    arms_spec = [
        ("conf003_no_desel", 0.03, None),
        ("conf003_shipped_a3b5", 0.03, A.shipped_rules()),
        ("conf003_full_ab", 0.03, {k: {} for k in ("A1", "A2", "A3", "A4", "B1", "B2", "B3")}),
        ("conf005_shipped_a3b5", 0.05, A.shipped_rules()),
        ("conf005_full_ab", 0.05, {k: {} for k in ("A1", "A2", "A3", "A4", "B1", "B2", "B3")}),
    ]
    all_summaries: dict[str, Any] = {"baseline": summarize_arm(base_res)}
    per_clip_all: dict[str, list[dict[str, Any]]] = {}

    for arm_name, thresh, rules in arms_spec:
        updated_recs, counts = apply_desel_to_thin(thin_ids, thresh, rules, arm_name)
        clips = []
        recs_map = dict(base_recs)
        for c in base_clips:
            cid = c["clip_id"]
            if cid in updated_recs:
                recs_map[cid] = updated_recs[cid]
                c_new = dict(c)
                c_new["points"] = F.accepted_points(updated_recs[cid])
                clips.append(c_new)
            else:
                clips.append(c)
        res = S.run_suite(
            clips, SUITE_CFG,
            output_calibration="scale", single_view_flags=True, records_by_clip=recs_map,
        )
        all_summaries[arm_name] = summarize_arm(res)
        row_map = {r["clip_id"]: r for r in res["rows"]}
        clip_rows = []
        for cid in thin_ids:
            run = row_map[cid]["runs"][0]
            gt_in = row_map[cid]["gt"].get("gt_in")
            judge_in = row_map[cid]["gt"].get("judge_in")
            sc = run["score"]
            clip_rows.append({
                "clip_id": cid,
                **counts[cid],
                "status": sc.get("status"),
                "failure_code": (sc.get("failure") or {}).get("code"),
                "distance_in": round(sc["distance_in"], 2) if sc.get("distance_in") is not None else None,
                "gt_in": round(gt_in, 2) if gt_in is not None else None,
                "score_error_in": round(run["score_error_in"], 2) if run.get("score_error_in") is not None else None,
                "judge_in": judge_in,
                "vs_judge_in": round(run["vs_judge_in"], 2) if run.get("vs_judge_in") is not None else None,
            })
        per_clip_all[arm_name] = clip_rows

    out_doc = {"summaries": all_summaries, "thin_chain_clips": thin_ids, "per_clip": per_clip_all}
    (OUT_DIR / "results.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("=== SUMMARY ===")
    for k, v in all_summaries.items():
        m1, j = v["M1"], v["jump"]
        print(f"{k:22s} | M1: n_ok={m1['n_ok']}/{m1['n_total']} mean={m1['mean']} med={m1['median']} <=5in={m1['le_5_in']} ({m1['le_5_pct']}%) "
              f"| jump: n_ok={j['n_ok']}/{j['n_jumps']} gt0_mean={j['vs_gt0_mean']} gt0_med={j['vs_gt0_median']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
