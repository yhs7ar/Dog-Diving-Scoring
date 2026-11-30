"""M10a diagnostic: two-view body-vector consistency, I1 conditioning, and I15b triage."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1
from test_bench.deselection import features as feat_mod
from test_bench.scoring import two_view

rows, planes, bases = m1.load_dataset()
by_jump: dict[str, dict[str, dict]] = {}
for r in rows:
    dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
    recs = dets if isinstance(dets, list) else dets.get("records", [])
    r["recs"] = recs
    r["by_f"] = {int(rec["frame"]): rec for rec in recs}
    by_jump.setdefault(r["jump"], {})[r["cam"]] = r

# 1. Baseline prefer_cam0 vs prefer_cam0_or_i1_cam1 across 45 jumps
for pol in ("prefer_cam0", "prefer_cam0_or_i1_cam1"):
    errs, le5, le6, dead, res_by = [], 0, 0, [], {}
    for jid, cams in sorted(by_jump.items()):
        r0 = cams.get("camera0")
        r1 = cams.get("camera1")
        gt0 = (r0["gt_in"] if r0 else r1["gt_in"])
        out = two_view.select_jump_view(
            r0["base"] if r0 else None, r1["base"] if r1 else None,
            policy=pol, plane0=planes["camera0"], plane1=planes["camera1"],
        )
        if out["status"] == "ok":
            e = abs(out["distance_in"] - gt0)
            errs.append(e)
            le5 += int(e <= 5.0)
            le6 += int(e <= 6.0)
        else:
            dead.append(jid)
        res_by[out["resolved_by"]] = res_by.get(out["resolved_by"], 0) + 1
    print(f"policy={pol:22s} ok={len(errs)}/45 mean={np.mean(errs):.4f} med={np.median(errs):.4f} le5={le5} le6={le6} by={res_by}")

# 2. I15b triage: baseline tailset-xor vs body-vector additions on 38 paired jumps
paired = {j: c for j, c in sorted(by_jump.items()) if "camera0" in c and "camera1" in c}
tot_slots = base_flag = base_desel = tot_desel = 0
bv_flag = bv_desel = 0
for jid, cams in paired.items():
    r0, r1 = cams["camera0"]["recs"], cams["camera1"]["recs"]
    sv = feat_mod.compute_single_view_flags(r0, r1)
    tot_slots += sv["n_slots"]
    base_flag += sv["n_single_view"]
    m0 = {int(x["frame"]): x for x in r0}
    m1_f = {int(x["frame"]): x for x in r1}
    for f in sorted(set(m0) & set(m1_f)):
        x0, x1 = m0[f], m1_f[f]
        d0, d1 = bool(x0.get("deselected")), bool(x1.get("deselected"))
        tot_desel += int(d0) + int(d1)
        f_tail = sv["flags"][f]
        base_desel += int(f_tail and d0) + int(f_tail and d1)
        n0, n1 = x0.get("nose") is not None, x1.get("nose") is not None
        f_bv = f_tail or (n0 ^ n1)
        bv_flag += int(f_bv)
        bv_desel += int(f_bv and d0) + int(f_bv and d1)
print(f"I15b base: slots={base_flag}/{tot_slots} ({base_flag/tot_slots:.4f}) desel={base_desel}/{tot_desel} ({base_desel/tot_desel:.4f})")
print(f"I15b +nose_xor: slots={bv_flag}/{tot_slots} ({bv_flag/tot_slots:.4f}) desel={bv_desel}/{tot_desel} ({bv_desel/tot_desel:.4f})")

# 3. Both-ok jumps: compare prefer_cam0 vs I1 error vs body-vector agreement
both_ok = [(j, c) for j, c in paired.items() if c["camera0"]["base"]["status"] == "ok" and c["camera1"]["base"]["status"] == "ok"]
p0_e, i1_e, y_stars = [], [], []
for jid, cams in both_ok:
    r0, r1 = cams["camera0"], cams["camera1"]
    e0 = abs(r0["base"]["distance_in"] - r0["gt_in"])
    tri = two_view.triangulate_landing_y(r0["base"], planes["camera0"], r1["base"], planes["camera1"])
    ei = abs(tri["distance_in"] - r0["gt_in"]) if tri else e0
    p0_e.append(e0)
    i1_e.append(ei)
    y_stars.append(tri["y_ft"] if tri else None)
print(f"Both-ok (n={len(both_ok)}): prefer_cam0 mean={np.mean(p0_e):.4f} le5={sum(e<=5 for e in p0_e)}; I1 mean={np.mean(i1_e):.4f} le5={sum(e<=5 for e in i1_e)}")
print(f"  I1 better than cam0 on {sum(ei < e0 for ei, e0 in zip(i1_e, p0_e))}/{len(both_ok)}; lost<=5={sum(e0<=5 and ei>5 for ei, e0 in zip(i1_e, p0_e))}, gained<=5={sum(e0>5 and ei<=5 for ei, e0 in zip(i1_e, p0_e))}")
