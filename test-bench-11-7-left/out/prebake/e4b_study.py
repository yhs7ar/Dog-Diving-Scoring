"""E4b — threshold pairing (M5 re-opened, PLAN-physics-v2.md §3.1). Three arms, one reducer.

Arms, on the 66 clips that carry a conf=0.03 re-detect (``out/suite_traj_1_2.json`` ∩ raw):

* **A** ``.12`` baseline — the stored ``detections.json`` accepted set, scored as-is;
* **B** ``.03`` unfiltered — every raw row with ``tailset kp_conf > 0.30`` and
  ``box_conf > 0.03`` on a frame the technician did not deselect (M5's own predicate), no
  rules pass.  Cost-of-junk reference only (§3.1).
* **C** ``.03`` + the frozen E3/E4 rule set (A3 old-row, B5 candidate-style collapse on the
  rows the ``.12`` table does not already carry; nothing from the R family).

Arithmetic is the corrected paired reducer's (E3/E4): stable / dead / new cells, paired
delta over cells scored in both, sd/sem, analytic CI95 and a clip-level bootstrap.  Never
``out/prebake_ab.py::summarize``.

Also measures the refusal clause's population: the E2 R1 threshold sweep applied to the
*added* rows (``.03`` rows at frames the ``.12`` accepted set does not carry) vs the accepted
flight rows, since that is the class the clause names.

Writes ``out/prebake/E4b_metrics.json``.  Read-only on analyzed-clips/, planes/, copies/.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
sys.path.insert(0, str(ROOT / "src"))

from test_bench import manifest as M                       # noqa: E402
from test_bench import suite as S                          # noqa: E402
from test_bench.deselection import features as F           # noqa: E402
from test_bench.deselection import rules as RU             # noqa: E402
from test_bench.deselection.apply import camera_of         # noqa: E402
from dog_diving import trajectory as traj                  # noqa: E402

RAW = Path(os.environ.get(
    "RAW_DIR",
    r"G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging/out"))
CLIPS_DIR = ROOT / "analyzed-clips"
KP = 0.30
BASE_CONF = 0.12
LOW_CONF = 0.03
NPTS = [4, 6, 8, 12, 20, "all"]
METHODS = [{"method": "traj_1_2", "n_points": n, "selection": "last_n"} for n in NPTS]
BOOT = 20000
SEED = 20261125
MDE_Z = 2.8          # 80% power, alpha .05 two-sided: MDE = 2.8 * sem


def load_clip(cid: str) -> dict | None:
    cdir = CLIPS_DIR / cid
    rp = RAW / f"{cid}.raw.json"
    if not rp.is_file():
        return None
    man = M.read_manifest(cdir)
    gt = (M.read_json(cdir / "ground_truth.json")
          if (cdir / "ground_truth.json").is_file()
          else {"gt_in": None, "judge_present": False})
    meta = man["meta"]
    base = M.read_json(cdir / "detections.json")
    desel = {int(r["frame"]) for r in base if r.get("deselected")}
    raw = json.load(open(rp))
    return {"cid": cid, "plane": M.clip_plane(man), "gt": gt,
            "fs": [int(meta["width"]), int(meta["height"])],
            "base": base, "desel": desel, "raw": raw}


def low_rows(clip: dict) -> list[dict]:
    """M5's .03 predicate, verbatim: tailset kp > .30, box_conf > .03, not human-deselected."""
    out = []
    for r in clip["raw"]["records"]:
        r = dict(r)
        ts, bc = r.get("tailset"), r.get("box_conf")
        ok = (bool(ts) and ts[2] is not None and float(ts[2]) > KP
              and bc is not None and float(bc) > LOW_CONF
              and int(r["frame"]) not in clip["desel"])
        if ok:
            r["accepted"] = True
            r["deselected"] = False
            out.append(r)
    return out


def base_rows(clip: dict) -> list[dict]:
    return [dict(r) for r in clip["base"]]


def arm_a(clip: dict) -> dict:
    recs = base_rows(clip)
    return {"records": recs, "removals": [], "n_source": len(recs), "n_added_over_base": 0,
            "n_A3": 0, "n_B5": 0}


def arm_b(clip: dict) -> dict:
    recs = low_rows(clip)
    base_frames = {int(r["frame"]) for r in clip["base"] if r.get("accepted")}
    added = [r for r in recs if int(r["frame"]) not in base_frames]
    return {"records": recs, "removals": [], "n_source": len(recs),
            "n_added_over_base": len(added), "n_A3": 0, "n_B5": 0}


def arm_c(clip: dict) -> dict:
    """A3 (old-row sentence) then B5 (collapse) over the .03 set; B5 only on added rows."""
    cid, camera = clip["cid"], camera_of(clip["cid"])
    recs = low_rows(clip)
    size = clip["fs"]
    plane = clip["plane"]
    base_frames = {int(r["frame"]) for r in clip["base"] if r.get("accepted")}
    added_frames = {int(r["frame"]) for r in recs if int(r["frame"]) not in base_frames}

    # --- A3 through the production feature path, on the .03 table as old rows ---
    ctx = F.build_context(cid, camera, recs, plane, size)
    a3_frames = set()
    for rec in recs:
        row = F.features_for(rec, ctx, "old")
        if row is None:
            continue
        d = RU.a3(row, **RU.DEFAULT_A["A3"])
        if d is not None:
            a3_frames.add(int(rec["frame"]))

    # --- B5 cluster collapse over the rows the .12 table does not carry ---
    added_recs = [r for r in recs if int(r["frame"]) in added_frames
                  and int(r["frame"]) not in a3_frames]
    b5_frames: set[int] = set()
    clusters = []
    if added_recs:
        ctx_raw = F.build_context(cid, camera, [r for r in recs if int(r["frame"]) not in a3_frames],
                                  plane, size, raw_records=added_recs)
        rows = [r for r in (F.features_for(c, ctx_raw, "raw") for c in added_recs) if r is not None]
        for clust in RU.collapse_candidates(rows, **RU.DEFAULT_B["B5"]):
            clusters.append({"n_members": clust["n_members"], "frame_span": clust["frame_span"],
                             "collapsed": clust["collapsed"],
                             "rejected": len(clust["rejected_frames"])})
            b5_frames.update(int(f) for f in clust["rejected_frames"])

    kept = [r for r in recs if int(r["frame"]) not in a3_frames]
    kept = [dict(r, accepted=int(r["frame"]) not in b5_frames) for r in kept]
    # rows removed by A3 are dropped from the point set entirely (accepted False, same shape)
    dropped = [dict(r, accepted=False) for r in recs if int(r["frame"]) in a3_frames]
    removals = sorted({*a3_frames, *b5_frames})
    return {"records": kept + dropped, "removals": removals, "n_source": len(recs),
            "n_added_over_base": len(added_frames),
            "n_A3": len(a3_frames), "n_A3_added": len(a3_frames & added_frames),
            "n_A3_base": len(a3_frames & base_frames),
            "n_B5": len(b5_frames), "n_B5_added": len(b5_frames & added_frames),
            "n_B5_base": len(b5_frames & base_frames),
            "clusters": clusters,
            "removals_base_accepted": len(set(removals) & base_frames)}


def points(records: list[dict]):
    return traj.assemble(records)


def score_arms(clips: list[dict]) -> dict:
    out = {}
    for name, fn in (("A", arm_a), ("B", arm_b), ("C", arm_c)):
        cds, per_clip = [], {}
        for c in clips:
            st = fn(c)
            pts = points(st["records"])
            cds.append({"clip_id": c["cid"], "points": pts, "plane_doc": c["plane"],
                        "gt": c["gt"], "frame_size": c["fs"]})
            per_clip[c["cid"]] = {k: v for k, v in st.items() if k != "records"}
        res = S.run_suite(cds, METHODS)
        cells = {}
        cov = {}
        for row in res["rows"]:
            cid = row["clip_id"]
            for run in row["runs"]:
                key = (cid, str(run["n_points"]))
                cells[key] = {"baked_in": run.get("score_error_in"), "status": run["score"]["status"],
                              "n_fit": (run["score"].get("fit") or {}).get("n_points_used"),
                              "frames": (run["score"].get("fit") or {}).get("selected_frames") or [],
                              "entry_frame": run["score"].get("entry_frame")}
                fr = cells[key]["frames"]
                cov.setdefault(cid, []).append(
                    {"span": (max(fr) - min(fr) + 1) if fr else None,
                     "n": len(fr) if fr else None,
                     "entry": run["score"].get("entry_frame") if run["score"]["status"] == "ok" else None})
        out[name] = {"cells": cells, "per_clip": per_clip, "coverage": cov,
                     "n_cells": len(cells),
                     "n_scored": sum(1 for v in cells.values() if v["baked_in"] is not None),
                     "mean_scored": (round(statistics.mean(v["baked_in"] for v in cells.values()
                                                          if v["baked_in"] is not None), 6)
                                     if any(v["baked_in"] is not None for v in cells.values()) else None)}
        print(f"arm {name}: cells {out[name]['n_cells']} scored {out[name]['n_scored']} "
              f"mean {out[name]['mean_scored']}")
    return out


def compare(ctl: dict, arm: dict) -> dict:
    keys = sorted(set(ctl["cells"]) | set(arm["cells"]))
    stable, died, new = [], [], []
    for k in keys:
        cv = ctl["cells"].get(k, {}).get("baked_in")
        av = arm["cells"].get(k, {}).get("baked_in")
        if cv is not None and av is not None:
            stable.append((k, cv, av))
        elif cv is not None and av is None:
            died.append({"clip": k[0], "n_points": k[1], "control_in": cv,
                         "status": arm["cells"].get(k, {}).get("status", "missing")})
        elif cv is None and av is not None:
            new.append({"clip": k[0], "n_points": k[1], "arm_in": av})
    d = [v - c for (_k, c, v) in stable]
    sem = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else None
    # clip-level bootstrap: resample clips, keep their cells together
    per_clip: dict[str, list[float]] = {}
    for k, c, v in stable:
        per_clip.setdefault(k[0], []).append(v - c)
    ids = sorted(per_clip)
    import random
    rng = random.Random(SEED)
    means = []
    for _ in range(BOOT):
        pick = [ids[rng.randrange(len(ids))] for _ in ids]
        pool = [x for cid in pick for x in per_clip[cid]]
        means.append(sum(pool) / len(pool))
    means.sort()
    ci_a = [statistics.mean(d) - 1.96 * sem, statistics.mean(d) + 1.96 * sem] if sem else None
    return {
        "control_n_cells": ctl["n_cells"], "control_n_scored": ctl["n_scored"],
        "arm_n_cells": arm["n_cells"], "arm_n_scored": arm["n_scored"],
        "control_mean_scored": ctl["mean_scored"], "arm_mean_scored": arm["mean_scored"],
        "stable_cells": len(stable), "dead_cells": len(died), "new_cells": len(new),
        "dead_cell_list": died,
        "new_cell_list": new,
        "paired_delta": round(statistics.mean(d), 6) if d else None,
        "paired_sd": round(statistics.stdev(d), 6) if len(d) > 1 else None,
        "paired_sem": round(sem, 6) if sem else None,
        "paired_ci95_analytic": [round(x, 4) for x in ci_a] if ci_a else None,
        "paired_bootstrap_ci95": [round(means[int(0.025 * len(means))], 4),
                                  round(means[int(0.975 * len(means)) - 1], 4)],
        "p_delta_lt0": sum(1 for m in means if m < 0) / len(means),
        "mde_2p8sem": round(MDE_Z * sem, 4) if sem else None,
    }


def sweep_on_added(clips: list[dict]) -> dict:
    """E2's R1 threshold sweep, applied to the added rows vs the accepted flight rows."""
    acc_rows, add_rows = [], []
    added_total = 0
    for c in clips:
        cid, cam = c["cid"], camera_of(c["cid"])
        base_frames = {int(r["frame"]) for r in c["base"] if r.get("accepted")}
        lr = low_rows(c)
        added = [r for r in lr if int(r["frame"]) not in base_frames]
        added_total += len(added)
        if not added:
            continue
        ctx = F.build_context(cid, cam, [r for r in c["base"] if r.get("accepted")],
                              c["plane"], c["fs"], raw_records=added)
        for rec in c["base"]:
            row = F.features_for(rec, ctx, "old")
            if row is not None and rec.get("accepted"):
                acc_rows.append(row)
        for rec in added:
            row = F.features_for(rec, ctx, "raw")
            if row is not None:
                add_rows.append(row)
    table = []
    for T in (5, 10, 15, 20, 30, 60, 120, 250):
        fa = sum(1 for row in acc_rows if RU.r1(row, t_px=T, form="step") is not None)
        fd = sum(1 for row in add_rows if RU.r1(row, t_px=T, form="step") is not None)
        table.append({"T_px_per_frame": T, "fires_accepted": fa, "of_accepted": len(acc_rows),
                      "fires_added": fd, "of_added": len(add_rows),
                      "rate_accepted": round(fa / len(acc_rows), 4) if acc_rows else None,
                      "rate_added": round(fd / len(add_rows), 4) if add_rows else None,
                      "lift": (round(fd / len(add_rows), 4) / (fa / len(acc_rows))
                               if acc_rows and add_rows and fa else None)})
    return {"added_rows": added_total, "accepted_rows": len(acc_rows),
            "added_rows_featured": len(add_rows), "table": table}


def window_coverage(arms: dict, clips: list[dict]) -> dict:
    out = {}
    for name in ("A", "B", "C"):
        per_cam = {"camera0": [], "camera1": []}
        for cid, cells in arms[name]["coverage"].items():
            cam = camera_of(cid)
            spans = [x["span"] for x in cells if x["span"] is not None]
            if spans:
                per_cam.setdefault(cam, []).append(statistics.median(spans))
        out[name] = {cam: {"clips": len(v),
                           "median_span": round(statistics.median(v), 2) if v else None,
                           "mean_span": round(statistics.mean(v), 2) if v else None}
                     for cam, v in per_cam.items()}
    return out


def precision_on_added_removals(clips: list[dict], arms: dict) -> dict:
    """Removals C makes on rows A never carried, split by the .12 flight corridor."""
    outside = inside = 0
    unconstrained = 0
    for c in clips:
        cid, cam = c["cid"], camera_of(c["cid"])
        base_frames = {int(r["frame"]) for r in c["base"] if r.get("accepted")}
        rem = [f for f in arms["C"]["per_clip"][cid]["removals"] if f not in base_frames]
        if not rem:
            continue
        ctx = F.build_context(cid, cam, [r for r in c["base"] if r.get("accepted")],
                              c["plane"], c["fs"])
        lr = {int(r["frame"]): r for r in low_rows(c)}
        for f in rem:
            row = F.features_for(lr[f], ctx, "old")
            if row is None:
                unconstrained += 1
                continue
            in_span = row.get("in_span")
            d_arc = row.get("d_arc_px")
            if in_span is True and d_arc is not None and float(d_arc) <= 5.0:
                inside += 1          # on the flight path the .12 rows already fit -> false removal
            else:
                outside += 1         # outside the corridor the incumbent flight constrains
    n = inside + outside
    return {"removed_added": n, "outside_corridor": outside, "inside_corridor_false": inside,
            "unconstrained": unconstrained,
            "precision_bound": round(outside / n, 4) if n else None}


def main() -> int:
    cfg = json.load(open(ROOT / "out" / "suite_traj_1_2.json"))
    clips, missing = [], []
    for cid in cfg["clips"]:
        c = load_clip(cid)
        (clips if c is not None else missing).append(c if c is not None else cid)
    print(f"clips with raw: {len(clips)}/{len(cfg['clips'])} missing {len(missing)}")
    arms = score_arms(clips)
    ab = compare(arms["B"], arms["C"])
    ca = compare(arms["A"], arms["C"])
    ba = compare(arms["A"], arms["B"])
    pop = {name: {"n_source": sum(v["n_source"] for v in arms[name]["per_clip"].values()),
                  "n_added_over_base": sum(v["n_added_over_base"] for v in arms[name]["per_clip"].values()),
                  "n_A3": sum(v.get("n_A3", 0) for v in arms[name]["per_clip"].values()),
                  "n_A3_added": sum(v.get("n_A3_added", 0) for v in arms[name]["per_clip"].values()),
                  "n_A3_base": sum(v.get("n_A3_base", 0) for v in arms[name]["per_clip"].values()),
                  "n_B5": sum(v.get("n_B5", 0) for v in arms[name]["per_clip"].values()),
                  "n_B5_added": sum(v.get("n_B5_added", 0) for v in arms[name]["per_clip"].values()),
                  "n_B5_base": sum(v.get("n_B5_base", 0) for v in arms[name]["per_clip"].values()),
                  "clusters": sum(len(v.get("clusters", [])) for v in arms[name]["per_clip"].values()),
                  "collapsed_clusters": sum(1 for v in arms[name]["per_clip"].values()
                                            for x in v.get("clusters", []) if x["collapsed"]),
                  "removals_base_accepted": sum(v.get("removals_base_accepted", 0)
                                                for v in arms[name]["per_clip"].values())}
           for name in ("A", "B", "C")}
    doc = {
        "scope": {"clips": len(clips), "missing_raw": missing,
                  "cell_universe": 66 * len(NPTS), "methods": len(METHODS)},
        "reproduce_targets": {"A": {"mean": 16.328, "n": 304},
                              "B": {"mean": 24.485, "n": 223}},
        "arms": {name: {k: arms[name][k] for k in ("n_cells", "n_scored", "mean_scored")}
                 for name in ("A", "B", "C")},
        "population": pop,
        "compare_C_vs_B": ab, "compare_C_vs_A": ca, "compare_B_vs_A": ba,
        "window_coverage": window_coverage(arms, clips),
        "precision_on_added_removals": precision_on_added_removals(clips, arms),
        "refusal_sweep_added_vs_accepted": sweep_on_added(clips),
        "per_clip": {name: arms[name]["per_clip"] for name in ("A", "B", "C")},
        "cells": {name: {f"{k[0]}|{k[1]}": v for k, v in arms[name]["cells"].items()}
                  for name in ("A", "B", "C")},
    }
    (PRE / "E4b_metrics.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps({k: doc[k] for k in ("arms", "population", "compare_C_vs_B",
                                          "compare_C_vs_A", "window_coverage",
                                          "precision_on_added_removals")}, indent=1)[:4000])
    print("refusal sweep:")
    for r in doc["refusal_sweep_added_vs_accepted"]["table"]:
        print(" ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
