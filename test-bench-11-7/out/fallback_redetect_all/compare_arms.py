"""Compare Arm A (Baseline), Arm B (thin_chain-only fallback), and Arm C (All-clips two-round)."""
import json
from pathlib import Path
from typing import Any

from test_bench import deselection as D
from test_bench import manifest as M
from test_bench import suite as P2
from test_bench.deselection import features as F
from test_bench.fallback_redetect import (
    DEFAULT_KP_CONF,
    PIPELINE_V2_CFG,
    apply_fallback_deselection,
    filter_raw_records,
    is_thin_chain,
)

CLIPS_ROOT = Path("analyzed-clips")
BASELINE_PATH = CLIPS_ROOT / "results" / "2026-11-27T20-00-32.json"
RAW_DIRS = [
    Path("out/fallback_redetect_all/raw"),
    Path("out/fallback_redetect/raw"),
    Path(r"G:\My Drive\School\UVA\AA_ECE_Capstone\ECE_Capstone_Group\Izzy\redetect_staging\out"),
]


def find_raw(cid: str) -> Path | None:
    for d in RAW_DIRS:
        p = d / f"{cid}.raw.json"
        if p.is_file():
            return p
    return None


def score_suite(clips_meta: list[dict[str, Any]], recs_by_clip: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    clips = [
        {
            "clip_id": cm["clip_id"],
            "points": F.accepted_points(recs_by_clip[cm["clip_id"]]),
            "plane_doc": M.clip_plane(cm["manifest"]),
            "gt": cm["ground_truth"],
            "frame_size": [int(cm["manifest"]["meta"]["width"]), int(cm["manifest"]["meta"]["height"])],
        }
        for cm in clips_meta
    ]
    return P2.run_suite(
        clips,
        PIPELINE_V2_CFG,
        output_calibration="scale",
        single_view_flags=True,
        records_by_clip=recs_by_clip,
    )


def summarize(name: str, res: dict[str, Any]) -> dict[str, Any]:
    m1 = res.get("M1", {})
    m1_gt = m1.get("vs_gt", {})
    jmp = res.get("jump", {})
    jmp_gt0 = jmp.get("vs_gt0", {})
    rows = res.get("rows", [])
    le5 = sum(1 for r in rows if r.get("vs_gt_in") is not None and abs(r["vs_gt_in"]) <= 5.0)
    out = {
        "arm": name,
        "M1_n_ok": m1.get("n_ok"),
        "M1_mean": m1_gt.get("mean"),
        "M1_median": m1_gt.get("median"),
        "M1_le5": le5,
        "jump_n_ok": jmp.get("n_ok"),
        "jump_vs_gt0_mean": jmp_gt0.get("mean"),
        "jump_vs_gt0_median": jmp_gt0.get("median"),
    }
    print(
        f"{name:32s} | M1: n={out['M1_n_ok']:3d} mean={out['M1_mean']:.2f} med={out['M1_median']:.2f} <=5in={le5:2d} | "
        f"Jump: n={out['jump_n_ok']:2d} mean={out['jump_vs_gt0_mean']:.2f} med={out['jump_vs_gt0_median']:.2f}"
    )
    return out


def additive_fill(base_recs: list[dict[str, Any]], gated_recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep base_recs; fill frames that have no accepted detection from gated_recs."""
    by_frame = {int(r["frame"]): dict(r) for r in base_recs if "frame" in r}
    for r in gated_recs:
        f = int(r["frame"])
        cur = by_frame.get(f)
        if cur is None or not cur.get("accepted"):
            by_frame[f] = dict(r)
    return [by_frame[k] for k in sorted(by_frame)]


def main() -> None:
    baseline_rows = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["rows"]
    clips_meta: list[dict[str, Any]] = []
    base_recs_map: dict[str, list[dict[str, Any]]] = {}
    raw_recs_map: dict[str, list[dict[str, Any]]] = {}

    for row in baseline_rows:
        cid = str(row["clip_id"])
        cdir = CLIPS_ROOT / cid
        man = M.read_manifest(cdir)
        base_recs = M.read_json(cdir / "detections.json")
        gt = (
            M.read_json(cdir / "ground_truth.json")
            if (cdir / "ground_truth.json").is_file()
            else {"gt_in": None, "judge_present": False}
        )
        clips_meta.append(
            {
                "clip_id": cid,
                "clip_dir": cdir,
                "manifest": man,
                "ground_truth": gt,
                "row": row,
            }
        )
        base_recs_map[cid] = base_recs
        rp = find_raw(cid)
        if rp is not None:
            raw_recs_map[cid] = json.loads(rp.read_text(encoding="utf-8")).get("records") or []

    print(f"Loaded {len(clips_meta)} clips; raw.json available for {len(raw_recs_map)} clips.\n")

    results: dict[str, Any] = {}

    # Arm A: Baseline
    res_a = score_suite(clips_meta, base_recs_map)
    results["Arm_A_baseline"] = summarize("Arm A (Baseline)", res_a)

    # Arm B: thin_chain-only fallback at 0.05 and 0.03
    res_b_03 = None
    for bc in (0.05, 0.03):
        recs_b: dict[str, list[dict[str, Any]]] = {}
        for cm in clips_meta:
            cid = cm["clip_id"]
            base_recs = base_recs_map[cid]
            if is_thin_chain(cm["row"]) and cid in raw_recs_map:
                gated = filter_raw_records(base_recs, raw_recs_map[cid], box_conf=bc, kp_conf=DEFAULT_KP_CONF)
                recs_b[cid] = apply_fallback_deselection(cm["clip_dir"], gated)
            else:
                recs_b[cid] = base_recs
        res_b = score_suite(clips_meta, recs_b)
        results[f"Arm_B_thin_bc{bc}"] = summarize(f"Arm B (thin_chain, bc={bc})", res_b)
        if bc == 0.03:
            res_b_03 = res_b

    # Arm C: All-clips two-round (full replacement & additive fill) at 0.05 and 0.03
    res_c_full_03 = None
    for bc in (0.05, 0.03):
        recs_c_full: dict[str, list[dict[str, Any]]] = {}
        recs_c_add: dict[str, list[dict[str, Any]]] = {}
        for cm in clips_meta:
            cid = cm["clip_id"]
            cdir = cm["clip_dir"]
            base_recs = base_recs_map[cid]
            # Round 1 deselection (shipped_rules)
            r1_recs = D.apply_rules(cdir, base_recs, rules=D.shipped_rules()) if hasattr(D, "apply_rules") else base_recs
            if cid in raw_recs_map:
                gated = filter_raw_records(r1_recs, raw_recs_map[cid], box_conf=bc, kp_conf=DEFAULT_KP_CONF)
                recs_c_full[cid] = apply_fallback_deselection(cdir, gated)
                if is_thin_chain(cm["row"]):
                    recs_c_add[cid] = recs_c_full[cid]
                else:
                    filled = additive_fill(r1_recs, gated)
                    recs_c_add[cid] = apply_fallback_deselection(cdir, filled)
            else:
                recs_c_full[cid] = r1_recs
                recs_c_add[cid] = r1_recs

        res_cf = score_suite(clips_meta, recs_c_full)
        results[f"Arm_C_full_bc{bc}"] = summarize(f"Arm C full (all, bc={bc})", res_cf)
        res_ca = score_suite(clips_meta, recs_c_add)
        results[f"Arm_C_add_bc{bc}"] = summarize(f"Arm C additive (all, bc={bc})", res_ca)
        if bc == 0.03:
            res_c_full_03 = res_cf

    # Per-clip wins/regressions between Arm B (bc=0.03) and Arm C full (bc=0.03)
    if res_b_03 and res_c_full_03:
        b_rows = {r["clip_id"]: r for r in res_b_03["rows"]}
        c_rows = {r["clip_id"]: r for r in res_c_full_03["rows"]}
        wins, regs = [], []
        for cid, br in b_rows.items():
            cr = c_rows[cid]
            be, ce = br.get("vs_gt_in"), cr.get("vs_gt_in")
            if be is None and ce is not None:
                wins.append((cid, None, round(abs(ce), 2)))
            elif be is not None and ce is None:
                regs.append((cid, round(abs(be), 2), None))
            elif be is not None and ce is not None:
                diff = abs(ce) - abs(be)
                if diff <= -1.0:
                    wins.append((cid, round(abs(be), 2), round(abs(ce), 2)))
                elif diff >= 1.0:
                    regs.append((cid, round(abs(be), 2), round(abs(ce), 2)))
        print(f"\nArm C full (0.03) vs Arm B (0.03): {len(wins)} wins (>=1 in better or recovered), {len(regs)} regressions (>=1 in worse or lost)")
        print("  Top wins:", wins[:10])
        print("  Top regressions:", regs[:10])
        results["wins_C_vs_B_03"] = wins
        results["regs_C_vs_B_03"] = regs

    Path("out/fallback_redetect_all/comparison_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
