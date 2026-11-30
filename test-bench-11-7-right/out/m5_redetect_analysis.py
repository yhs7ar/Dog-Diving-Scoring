"""M5-recall analysis — does lowering box conf recover the dog on <20-det clips?

Reads the Colab re-detect raw records (out/<cid>.raw.json, produced at conf=0.03,
one infer pass) and re-scores traj_1_2 under three box-conf views
(>0.12 = baseline conf, >0.06, >0.03) plus the original baseline detections.

Faithful to the baseline: the technician's deselected frames (deselected:true in
analyzed-clips/<clip>/detections.json) stay EXCLUDED in every re-detect view, so
the only thing that varies is box-conf recall + kp_conf 0.30 (unchanged accept gate).

RAW_DIR defaults to the Drive staging out/ (read directly from G:). Run:
  ../test-bench/.venv/Scripts/python.exe out/m5_redetect_analysis.py
"""
from __future__ import annotations
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from test_bench import manifest as M  # noqa: E402
from test_bench import suite as S  # noqa: E402
from dog_diving import trajectory as traj  # noqa: E402

RAW = Path(os.environ.get(
    "RAW_DIR",
    r"G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging/out"))
ROOT = REPO / "analyzed-clips"
KP = 0.30
THRESH = [0.12, 0.06, 0.03]
NPTS = [4, 6, 8, 12, 20, "all"]
METHODS = [{"method": "traj_1_2", "n_points": n, "selection": "last_n"} for n in NPTS]


def load_clip(cid: str) -> dict | None:
    cdir = ROOT / cid
    rp = RAW / f"{cid}.raw.json"
    if not rp.is_file():
        return None
    man = M.read_manifest(cdir)
    plane = M.clip_plane(man)
    gt = (M.read_json(cdir / "ground_truth.json")
          if (cdir / "ground_truth.json").is_file() else {"gt_in": None, "judge_present": False})
    meta = man["meta"]
    base = M.read_json(cdir / "detections.json")
    desel = {r["frame"] for r in base if r.get("deselected")}
    raw = json.load(open(rp))
    return {"cid": cid, "plane": plane, "gt": gt,
            "fs": [int(meta["width"]), int(meta["height"])],
            "base": base, "desel": desel, "raw": raw}


def points_for(clip: dict, threshold: float | None, baseline: bool):
    if baseline:
        recs = clip["base"]
    else:
        recs = []
        for r in clip["raw"]["records"]:
            r = dict(r)
            ts, bc = r.get("tailset"), r.get("box_conf")
            ok = (bool(ts) and ts[2] is not None and float(ts[2]) > KP
                  and bc is not None and float(bc) > threshold
                  and r["frame"] not in clip["desel"])
            r["accepted"] = ok
            recs.append(r)
    return traj.assemble(recs)


def score_views(clips: list[dict], view: str) -> dict:
    cds = []
    for c in clips:
        if view == "baseline":
            pts = points_for(c, None, True)
        else:
            pts = points_for(c, float(view), False)
        cds.append({"clip_id": c["cid"], "points": pts, "plane_doc": c["plane"],
                    "gt": c["gt"], "frame_size": c["fs"]})
    res = S.run_suite(cds, METHODS)
    runs = [r for row in res["rows"] for r in row["runs"]]
    errs = [r["score_error_in"] for r in runs if r.get("score_error_in") is not None]
    # best-config (n_points that minimises mean) per view
    by_np = {}
    for r in runs:
        if r.get("score_error_in") is None:
            continue
        by_np.setdefault(r["n_points"], []).append(r["score_error_in"])
    npts_mean = {str(k): round(statistics.mean(v), 2) for k, v in by_np.items()}
    return {
        "mean": round(statistics.mean(errs), 3) if errs else None,
        "median": round(statistics.median(errs), 3) if errs else None,
        "max": round(max(errs), 3) if errs else None,
        "n": len(errs),
        "per_n_points_mean": npts_mean,
        "rows": {row["clip_id"]: {r["n_points"]: r["score_error_in"] for r in row["runs"]}
                 for row in res["rows"]},
    }


def main():
    cfg = json.load(open(REPO / "out" / "suite_traj_1_2.json"))
    ids = cfg["clips"]
    clips = []
    missing = []
    for cid in ids:
        c = load_clip(cid)
        if c is None:
            missing.append(cid)
        else:
            clips.append(c)
    print(f"clips with re-detect raw: {len(clips)} / {len(ids)} (missing {len(missing)}: {missing[:8]})")

    # point-count deltas per threshold
    print("\n=== mean detected tailset points per clip, by box-conf view ===")
    for view in ["baseline", "0.12", "0.06", "0.03"]:
        cnts = []
        for c in clips:
            pts = points_for(c, None, True) if view == "baseline" else points_for(c, float(view), False)
            cnts.append(len(pts))
        print(f"  {view:9s}: mean {statistics.mean(cnts):5.1f} pts/clip, median {statistics.median(cnts):5.1f}, "
              f"total {sum(cnts)}")

    print("\n=== score_error_in by view (traj_1_2, last_n, 6 n_points) ===")
    results = {}
    for view in ["baseline", "0.12", "0.06", "0.03"]:
        r = score_views(clips, view)
        results[view] = r
        print(f"  {view:9s}: mean={r['mean']}  median={r['median']}  max={r['max']}  n={r['n']}")
        print(f"             per-n_points mean: {r['per_n_points_mean']}")

    # per-clip delta (baseline -> 0.03), n_points=20 (lowest-error config seen in prior M's)
    NP = 20
    print(f"\n=== per-clip score_error_in @ n_points={NP}: baseline -> conf0.03 ===")
    b = results["baseline"]["rows"]
    c3 = results["0.03"]["rows"]
    deltas = []
    for cid in b:
        if cid in c3 and b[cid].get(NP) is not None and c3[cid].get(NP) is not None:
            deltas.append((cid, b[cid][NP], c3[cid][NP], c3[cid][NP] - b[cid][NP]))
    deltas.sort(key=lambda x: x[3])
    for cid, bb, cc, dd in deltas[:8]:
        print(f"  {cid:22s} {bb:8.2f} -> {cc:8.2f}  ({dd:+7.2f})")
    print("  ...")
    for cid, bb, cc, dd in deltas[-4:]:
        print(f"  {cid:22s} {bb:8.2f} -> {cc:8.2f}  ({dd:+7.2f})")
    if deltas:
        imp = [d[3] for d in deltas]
        print(f"  delta mean {statistics.mean(imp):+.2f} in, improved {sum(1 for x in imp if x<0)}/{len(imp)} clips, "
              f"regressed {sum(1 for x in imp if x>1.0)}")

    out = REPO / "out" / "m5_redetect_results.json"
    json.dump({v: {k: results[v][k] for k in ("mean", "median", "max", "n", "per_n_points_mean")}
               for v in results}, open(out, "w"), indent=2)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
