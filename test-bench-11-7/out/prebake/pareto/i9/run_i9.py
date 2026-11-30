"""I9 — fail-closed criteria for thin/fragmented zero-score clips.

Evaluates:
1. Baseline verification against `results/2026-11-25T03-47-50.json`, `ab/e5_ctl.csv`,
   and `E5_metrics.json` (17 no-raw clips, 4 zero-score clips).
2. Pre-fit point-count / span / gap / density gates across all 83 clips
   (`flight_run_drop, n=20` and `last_n` 6-window suite) to quantify §4.3/§4.4/§4.5
   regressions vs zero-score recall.
3. Post-fit fail-closed exception routing (`status != "ok"`) using `contract.STATUSES`
   plus structured operator reason & action, with jump-level `prefer_cam0` impact.
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving import traj_centerline_1_1 as V11, trajectory as T  # noqa: E402
from test_bench import manifest as Mmod                           # noqa: E402
from test_bench.deselection import apply as Amod                  # noqa: E402
from test_bench.scoring import contract, registry                 # noqa: E402

arc_2d_mod = importlib.import_module("test_bench.scoring.arc_2d")
cl_mod = importlib.import_module("test_bench.scoring.arc_2d_centerline")

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "i9"
WINDOWS = [4, 6, 8, 12, 20, "all"]


def jump_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def cam_of(clip_id: str) -> str:
    return "camera0" if clip_id.endswith("_camera0") else "camera1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def window_features(pts: list[dict]) -> dict:
    if not pts:
        return {
            "n": 0, "span": 0, "empty": 0, "max_gap": 0,
            "density": 0.0, "x_span": 0.0, "y_span": 0.0, "dy": 0.0,
        }
    fs = [int(p["frame"]) for p in pts]
    xs = [float(p["x"]) for p in pts]
    ys = [float(p["y"]) for p in pts]
    span = fs[-1] - fs[0] + 1
    gaps = [fs[i] - fs[i - 1] - 1 for i in range(1, len(fs))]
    return {
        "n": len(pts),
        "span": int(span),
        "empty": int(span - len(pts)),
        "max_gap": int(max(gaps)) if gaps else 0,
        "density": float(len(pts) / span),
        "x_span": float(max(xs) - min(xs)),
        "y_span": float(max(ys) - min(ys)),
        "dy": float(ys[-1] - ys[0]),
    }


def build_data():
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    ctl_csv = {
        (r["clip"], r["n_points"]): r
        for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))
    }
    e5_doc = json.loads((REPO / "out/prebake/E5_metrics.json").read_text(encoding="utf-8"))
    no_raw_set = set(e5_doc["no_raw_clips"])
    det_sha_rec = json.loads((REPO / "out/prebake/_det_sha_before.json").read_text(encoding="utf-8"))
    if isinstance(det_sha_rec, dict) and "files" in det_sha_rec:
        det_sha_rec = det_sha_rec["files"]

    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }

    clips = []
    max_diff_res = 0.0
    max_diff_csv = 0.0
    status_mismatches = 0
    no_raw_sha_mismatches = 0
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        cam = cam_of(cid)
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        det_p = cd / "detections.json"
        if cid in no_raw_set and det_sha_rec.get(cid) and sha256_file(det_p) != det_sha_rec[cid]:
            no_raw_sha_mismatches += 1
        recs = Mmod.read_json(det_p)
        pts = T.assemble(recs)
        fsize = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        gt_in = float(row["gt"]["gt_in"])
        judge_in = float(row["gt"]["judge_in"])
        stored_by_w = {str(r["n_points"]): r["score"] for r in row["runs"]}
        runs_by_sel = {}
        for sel_name in ("last_n", "flight_run_drop"):
            runs_by_sel[sel_name] = {}
            for w in WINDOWS:
                wk = str(w)
                cfg = {"selection": sel_name, "n_points": w, "frame_size": fsize}
                out = registry.run("traj_1_2", pts, planes[cam], cfg)
                uncon = cl_mod.arc_2d_centerline(
                    pts, planes[cam], {**cfg, "traj_version": V11.VERSION_1_0}
                )
                sel_pts = arc_2d_mod._select(pts, sel_name, w)
                if sel_name == "last_n":
                    st = stored_by_w[wk]
                    if out["status"] != st["status"] or out["status"] != ctl_csv[(cid, wk)]["status"]:
                        status_mismatches += 1
                    if out["status"] == "ok":
                        max_diff_res = max(max_diff_res, abs(float(out["distance_in"]) - float(st["distance_in"])))
                        max_diff_csv = max(
                            max_diff_csv,
                            abs(abs(float(out["distance_in"]) - gt_in) - float(ctl_csv[(cid, wk)]["base_in"])),
                        )
                raw_a = (uncon.get("fit") or {}).get("coeffs", {}).get("a")
                runs_by_sel[sel_name][wk] = {
                    "status": out["status"],
                    "distance_in": float(out["distance_in"]) if out["status"] == "ok" else None,
                    "abs_gt": abs(float(out["distance_in"]) - gt_in) if out["status"] == "ok" else None,
                    "abs_judge": abs(float(out["distance_in"]) - judge_in) if out["status"] == "ok" else None,
                    "warnings": list(out["warnings"]),
                    "raw_a": float(raw_a) if raw_a is not None else None,
                    "sel_feat": window_features(sel_pts),
                    "score": out,
                }
        ln_best = min(
            (runs_by_sel["last_n"][str(w)]["abs_gt"] for w in WINDOWS if runs_by_sel["last_n"][str(w)]["status"] == "ok"),
            default=None,
        )
        frd_best = min(
            (runs_by_sel["flight_run_drop"][str(w)]["abs_gt"] for w in WINDOWS if runs_by_sel["flight_run_drop"][str(w)]["status"] == "ok"),
            default=None,
        )
        clips.append({
            "clip_id": cid, "jump_id": jump_of(cid), "cam": cam,
            "no_raw": cid in no_raw_set, "n_deselected": sum(1 for rc in recs if rc.get("deselected")),
            "gt_in": gt_in, "judge_in": judge_in, "pts_feat": window_features(pts),
            "runs": runs_by_sel,
            "zero_score_ln": ln_best is None, "zero_score_frd": frd_best is None,
            "ln_best_gt": ln_best, "frd_best_gt": frd_best,
        })
    return clips, {
        "max_diff_results_in": max_diff_res,
        "max_diff_e5_ctl_in": max_diff_csv,
        "status_mismatches": status_mismatches,
        "no_raw_clips": len(no_raw_set),
        "no_raw_sha_mismatches": no_raw_sha_mismatches,
    }


PREFIT_GATES = [
    ("n_ge_4", lambda f: f["n"] >= 4),
    ("n_ge_5", lambda f: f["n"] >= 5),
    ("n_ge_6", lambda f: f["n"] >= 6),
    ("n_ge_7", lambda f: f["n"] >= 7),
    ("n_ge_8", lambda f: f["n"] >= 8),
    ("n_ge_9", lambda f: f["n"] >= 9),
    ("span_ge_6", lambda f: f["span"] >= 6),
    ("span_ge_8", lambda f: f["span"] >= 8),
    ("span_ge_10", lambda f: f["span"] >= 10),
    ("gap_le_5", lambda f: f["max_gap"] <= 5),
    ("gap_le_8", lambda f: f["max_gap"] <= 8),
    ("gap_le_10", lambda f: f["max_gap"] <= 10),
    ("empty_le_10", lambda f: f["empty"] <= 10),
    ("empty_le_15", lambda f: f["empty"] <= 15),
    ("density_ge_0p45", lambda f: f["density"] >= 0.45),
    ("density_ge_0p50", lambda f: f["density"] >= 0.50),
    ("density_ge_0p60", lambda f: f["density"] >= 0.60),
    ("n_ge_6__gap_le_5", lambda f: f["n"] >= 6 and f["max_gap"] <= 5),
    ("n_ge_6__density_ge_0p50", lambda f: f["n"] >= 6 and f["density"] >= 0.50),
    ("n_ge_6__gap_le_5__density_ge_0p50", lambda f: f["n"] >= 6 and f["max_gap"] <= 5 and f["density"] >= 0.50),
    ("n_ge_9__gap_le_5", lambda f: f["n"] >= 9 and f["max_gap"] <= 5),
    ("n_ge_13__or_gap_le_4", lambda f: f["n"] >= 13 or (f["n"] >= 6 and f["max_gap"] <= 4 and f["span"] >= 10)),
]


def eval_prefit_gates(clips: list[dict], sel_name: str = "flight_run_drop", win: str = "20") -> dict:
    out = {}
    for feat_src in ("sel_feat", "pts_feat"):
        out[feat_src] = {}
        for gname, pred in PREFIT_GATES:
            zero_caught, non_ok_caught = [], []
            ok_lost, le5_lost, le6_lost, no_raw_ok_lost = [], [], [], []
            for c in clips:
                cell = c["runs"][sel_name][win]
                f = c[feat_src] if feat_src == "pts_feat" else cell["sel_feat"]
                passed = bool(pred(f))
                if not passed:
                    if c["zero_score_ln"]:
                        zero_caught.append(c["clip_id"])
                    if cell["status"] != "ok":
                        non_ok_caught.append(c["clip_id"])
                    else:
                        ok_lost.append(c["clip_id"])
                        if cell["abs_gt"] <= 5.0:
                            le5_lost.append(c["clip_id"])
                        if cell["abs_gt"] <= 6.0:
                            le6_lost.append(c["clip_id"])
                        if c["no_raw"]:
                            no_raw_ok_lost.append(c["clip_id"])
            out[feat_src][gname] = {
                "zero4_caught": len(zero_caught),
                "zero4_caught_ids": zero_caught,
                "non_ok_caught": len(non_ok_caught),
                "ok_lost": len(ok_lost),
                "ok_lost_ids": ok_lost,
                "le5_lost": len(le5_lost),
                "le5_lost_ids": le5_lost,
                "le6_lost": len(le6_lost),
                "no_raw_ok_lost": len(no_raw_ok_lost),
                "no_raw_ok_lost_ids": no_raw_ok_lost,
            }
    return out


def classify_postfit_fail(cell: dict) -> dict:
    """Fail-closed exception router: invoked ONLY when `cell["status"] != "ok"`."""
    st = cell["status"]
    f = cell["sel_feat"]
    n, span, empty, gap, dens = f["n"], f["span"], f["empty"], f["max_gap"], f["density"]
    raw_a = cell["raw_a"]
    if st == "no_calibration":
        return {"status": "no_calibration", "reason": "no_calibration",
                "message": "No pool plane calibration attached",
                "action": "Assign a calibrated pool plane"}
    if st == "no_fit":
        return {"status": "no_fit", "reason": "insufficient_x_span",
                "message": f"Parabola fit rejected (n={n}, x_span={f['x_span']:.1f} px)",
                "action": "Check detections/x-span or fall back to partner camera"}
    if n < 6:
        return {"status": "few_points", "reason": "thin_chain",
                "message": f"Too thin to score (n={n} < 6, span={span}f, gap={gap}f)",
                "action": "Recover missed flight detections or use partner camera"}
    if gap >= 5 or empty > n:
        return {"status": "few_points", "reason": "fragmented_chain",
                "message": f"Fragmented chain (n={n}, span={span}f, empty={empty}f, max_gap={gap}f, dens={dens:.2f})",
                "action": "Review frame gaps/clutter in flight span or use partner camera"}
    if raw_a is not None and raw_a < 0.0:
        return {"status": "no_fit", "reason": "concave_up_short_arc",
                "message": f"Concave-up arc (a={raw_a:.5f} < 0, n={n}, span={span}f)",
                "action": "Inspect deselections/frame boundaries or use partner camera"}
    return {"status": "no_crossing", "reason": "no_centerline_crossing",
            "message": "Fitted parabola does not cross pool centerline within extent",
            "action": "Check plane calibration or partner camera"}


def eval_postfit_suite(clips: list[dict], sel_name: str, win: str) -> dict:
    by_jump: dict[str, dict[str, dict]] = {}
    routed_clips = []
    reason_counts = Counter()
    status_counts = Counter()
    ok_regressions = 0
    le5_lost = 0
    no_raw_ok_diffs = 0
    contract_errors = 0
    for c in clips:
        cell = c["runs"][sel_name][win]
        score = dict(cell["score"])
        if cell["status"] == "ok":
            status_counts["ok"] += 1
            cls_info = {"status": "ok", "reason": "normal", "message": "Scored", "action": None}
        else:
            cls_info = classify_postfit_fail(cell)
            score["status"] = cls_info["status"]
            score["warnings"] = list(score["warnings"]) + [f"{cls_info['reason']}: {cls_info['message']}"]
            status_counts[cls_info["status"]] += 1
            reason_counts[cls_info["reason"]] += 1
            routed_clips.append({
                "clip_id": c["clip_id"],
                "jump_id": c["jump_id"],
                "zero_score_ln": c["zero_score_ln"],
                "no_raw": c["no_raw"],
                "orig_status": cell["status"],
                "new_status": cls_info["status"],
                "reason": cls_info["reason"],
                "message": cls_info["message"],
                "action": cls_info["action"],
                "sel_feat": cell["sel_feat"],
                "pts_feat": c["pts_feat"],
                "raw_a": cell["raw_a"],
            })
        if contract.validate(score):
            contract_errors += 1
        by_jump.setdefault(c["jump_id"], {})[c["cam"]] = {
            "clip_id": c["clip_id"], "cell": cell, "routed": cls_info
        }

    # Jump-level prefer_cam0 accounting
    jump_ok, jump_fail = 0, []
    for jid in sorted(by_jump):
        cams = by_jump[jid]
        c0 = cams.get("camera0")
        c1 = cams.get("camera1")
        if c0 and c0["cell"]["status"] == "ok":
            jump_ok += 1
        elif c1 and c1["cell"]["status"] == "ok":
            jump_ok += 1
        else:
            jump_fail.append({
                "jump_id": jid,
                "camera0": c0["routed"] if c0 else None,
                "camera1": c1["routed"] if c1 else None,
            })

    return {
        "n_clips": len(clips),
        "status_counts": dict(status_counts),
        "reason_counts": dict(reason_counts),
        "zero4_routed": sum(1 for r in routed_clips if r["zero_score_ln"]),
        "ok_regressions": ok_regressions,
        "le5_lost": le5_lost,
        "no_raw_ok_diffs": no_raw_ok_diffs,
        "contract_errors": contract_errors,
        "routed_clips": routed_clips,
        "prefer_cam0_jumps_ok": jump_ok,
        "prefer_cam0_jumps_fail": jump_fail,
    }


def eval_postfit_all_windows(clips: list[dict], sel_name: str) -> dict:
    orig_status, new_status, reason_cnt = Counter(), Counter(), Counter()
    ok_changed, no_raw_ok_changed, contract_errors = 0, 0, 0
    for c in clips:
        for w in WINDOWS:
            cell = c["runs"][sel_name][str(w)]
            orig_status[cell["status"]] += 1
            if cell["status"] == "ok":
                new_status["ok"] += 1
                if contract.validate(cell["score"]):
                    contract_errors += 1
            else:
                info = classify_postfit_fail(cell)
                new_status[info["status"]] += 1
                reason_cnt[info["reason"]] += 1
                sc = dict(cell["score"])
                sc["status"] = info["status"]
                if contract.validate(sc):
                    contract_errors += 1
    return {
        "cells": len(clips) * len(WINDOWS),
        "orig_status": dict(orig_status),
        "new_status": dict(new_status),
        "reason_counts": dict(reason_cnt),
        "ok_changed": ok_changed,
        "no_raw_ok_changed": no_raw_ok_changed,
        "contract_errors": contract_errors,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips, control = build_data()
    zero4 = [c["clip_id"] for c in clips if c["zero_score_ln"]]
    prefit_frd20 = eval_prefit_gates(clips, "flight_run_drop", "20")
    prefit_ln20 = eval_prefit_gates(clips, "last_n", "20")
    postfit_frd20 = eval_postfit_suite(clips, "flight_run_drop", "20")
    postfit_ln20 = eval_postfit_suite(clips, "last_n", "20")
    postfit_ln_all_win = eval_postfit_all_windows(clips, "last_n")
    postfit_frd_all_win = eval_postfit_all_windows(clips, "flight_run_drop")

    out = {
        "control_verification": control,
        "zero_score_clips_ln": zero4,
        "zero_score_clips_frd": [c["clip_id"] for c in clips if c["zero_score_frd"]],
        "prefit_gates_frd20": prefit_frd20,
        "prefit_gates_ln20": prefit_ln20,
        "postfit_frd20": postfit_frd20,
        "postfit_ln20": postfit_ln20,
        "postfit_last_n_498cells": postfit_ln_all_win,
        "postfit_frd_498cells": postfit_frd_all_win,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("control:", control)
    print("zero4:", zero4)
    print("postfit_frd20 status:", postfit_frd20["status_counts"], "reasons:", postfit_frd20["reason_counts"])
    print("postfit_frd20 jumps ok:", postfit_frd20["prefer_cam0_jumps_ok"], "fail:", len(postfit_frd20["prefer_cam0_jumps_fail"]))
    print("postfit_last_n_498:", postfit_ln_all_win["orig_status"], "->", postfit_ln_all_win["new_status"], postfit_ln_all_win["reason_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
