"""M5 (D2/D4) — lower the tailset kp_conf floor, measured WITHOUT re-inference.

kp_conf never reaches the YOLO model: `dog_diving.detect.apply_acceptance` sets
`accepted = tailset[2] > kp_conf` post-hoc on records that already carry their own
keypoint confidence (detect.py comment L657-661). So "lower the kp_conf floor" is
exactly a re-acceptance of the SAVED detections.json — no GPU, no re-detect.

This script re-applies the floor at 0.30/0.25/0.20/0.15 on the 83-clip suite,
rebuilds points, and re-scores traj_1_2, reporting mean/median/max score_error_in
vs the 15.42 baseline. It only ever ADDS points (never removes an accepted or a
deselected row), which is the faithful model of a lowered kp_conf gate.

Run from repo root:
  ../test-bench/.venv/Scripts/python.exe out/m5_kpconf_sweep.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from test_bench import manifest as man_mod          # noqa: E402
from test_bench import suite as suite_mod           # noqa: E402
from dog_diving import trajectory as traj_mod        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "analyzed-clips"
CFG = Path(__file__).resolve().parent / "suite_traj_1_2.json"
HOLDOUT = Path(__file__).resolve().parent / "holdout_split.json"


def load_prepared(cfg, root, floor):
    cid = cfg
    cdir = man_mod.clip_dir(root, cid)
    man = man_mod.read_manifest(cdir)
    records = man_mod.read_json(cdir / "detections.json")
    # Re-apply the kp_conf floor: add points only (never remove accepted/deselected).
    if floor is not None:
        for r in records:
            if r.get("accepted") or r.get("deselected"):
                continue
            ts = r.get("tailset")
            if ts and ts[2] is not None and float(ts[2]) > floor:
                r["accepted"] = True
    points = traj_mod.assemble(records)
    plane = man_mod.clip_plane(man)
    gt = (man_mod.read_json(cdir / "ground_truth.json")
          if (cdir / "ground_truth.json").is_file() else {"gt_in": None, "judge_present": False})
    meta = man["meta"]
    return {"clip_id": cid, "points": points, "plane_doc": plane, "gt": gt,
            "frame_size": [int(meta["width"]), int(meta["height"])]}


def agg(res):
    runs = [run for row in res["rows"] for run in row["runs"]]
    errs = [r["score_error_in"] for r in runs if r.get("score_error_in") is not None]
    accs = [r["accuracy_pct"] for r in runs if r.get("accuracy_pct") is not None]
    errs_sorted = sorted(errs)
    import statistics
    return {
        "n": len(errs),
        "mean": round(statistics.mean(errs), 3) if errs else None,
        "median": round(statistics.median(errs), 3) if errs else None,
        "max": round(max(errs), 3) if errs else None,
        "acc": round(statistics.mean(accs), 2) if accs else None,
    }


def main():
    cfgdoc = json.load(open(CFG))
    ids = cfgdoc["clips"]
    methods = cfgdoc["methods"]
    holdout = set()
    if HOLDOUT.is_file():
        h = json.load(open(HOLDOUT))
        holdout = set(h.get("holdout", h.get("holdout_clips", [])))

    # baseline sanity: which clips actually change at each floor?
    baseline_records = {}
    for cid in ids:
        baseline_records[cid] = man_mod.read_json(man_mod.clip_dir(ROOT, cid) / "detections.json")

    def changed_clips(floor):
        changed = []
        for cid in ids:
            recs = [dict(r) for r in baseline_records[cid]]
            added = 0
            for r in recs:
                if r.get("accepted") or r.get("deselected"):
                    continue
                ts = r.get("tailset")
                if ts and ts[2] is not None and float(ts[2]) > floor:
                    added += 1
            if added:
                changed.append((cid, added))
        return changed

    print("=== clips gaining points when the kp_conf floor is lowered (suite only) ===")
    for floor in (0.25, 0.20, 0.15):
        ch = changed_clips(floor)
        print(f"  floor {floor:.2f}: {len(ch)} clips change -> {ch}")

    print("\n=== score sweep on the 83-clip suite (traj_1_2, last_n, 6 n_points) ===")
    results = {}
    for floor in (0.30, 0.25, 0.20, 0.15):
        clips = [load_prepared(cid, ROOT, floor if floor < 0.30 else None) for cid in ids]
        res = suite_mod.run_suite(clips, methods)
        a = agg(res)
        results[floor] = (res, a)
        print(f"  floor {floor:.2f}: mean={a['mean']} median={a['median']} max={a['max']} acc={a['acc']}% (n={a['n']})")

    base = results[0.30][1]
    print("\n=== delta vs baseline (0.30) ===")
    for floor in (0.25, 0.20, 0.15):
        a = results[floor][1]
        dm = None if a['mean'] is None or base['mean'] is None else round(a['mean'] - base['mean'], 3)
        print(f"  floor {floor:.2f}: dmean={dm}  (identical suite output={results[floor][0]['rows'] == results[0.30][0]['rows']})")

    # holdout slice at fixed n=8 if available
    if holdout:
        print(f"\n=== holdout (n={len(holdout)}) fixed n_points=8, last_n ===")
        m8 = [m for m in methods if str(m.get("n_points")) == "8"]
        for floor in (0.30, 0.25, 0.20, 0.15):
            clips = [load_prepared(cid, ROOT, floor if floor < 0.30 else None)
                     for cid in ids if cid in holdout]
            res = suite_mod.run_suite(clips, m8)
            a = agg(res)
            print(f"  floor {floor:.2f}: mean={a['mean']} median={a['median']} max={a['max']}")

    out = {"floors": {str(k): v[1] for k, v in results.items()},
           "changed": {str(f): changed_clips(f) for f in (0.25, 0.20, 0.15)}}
    (Path(__file__).resolve().parent / "m5_kpconf_sweep_results.json").write_text(
        json.dumps(out, indent=2))
    print("\nwrote out/m5_kpconf_sweep_results.json")


if __name__ == "__main__":
    main()
