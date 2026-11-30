"""Detailed M10a diagnostic: per-jump both_ok table + missed I15b deselections."""
from __future__ import annotations

import json, math, sys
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
    u_pool, v_up = bases[r["cam"]]
    thetas, Ls = [], []
    for p in r["sel"]:
        rec = r["by_f"].get(int(p["frame"]), {})
        if rec.get("nose") and rec.get("tailset"):
            b = np.array([float(rec["nose"][0]) - float(rec["tailset"][0]),
                          float(rec["nose"][1]) - float(rec["tailset"][1])], dtype=float)
            thetas.append(math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool)))))
            Ls.append(float(np.hypot(b[0], b[1])))
    r["th_take"] = float(np.median(thetas[:3])) if len(thetas) >= 3 else (thetas[0] if thetas else None)
    r["th_ent"] = float(np.median(thetas[-3:])) if len(thetas) >= 3 else (thetas[-1] if thetas else None)
    r["L_med"] = float(np.median(Ls)) if Ls else None
    by_jump.setdefault(r["jump"], {})[r["cam"]] = r

print("jid    |  d0-gt |  d1-gt |  i1-gt |  y_star | dth_tk | dth_en | L0/L1 | n0/n1")
for jid, cams in sorted(by_jump.items()):
    if "camera0" not in cams or "camera1" not in cams:
        continue
    r0, r1 = cams["camera0"], cams["camera1"]
    if r0["base"]["status"] != "ok" or r1["base"]["status"] != "ok":
        continue
    tri = two_view.triangulate_landing_y(r0["base"], planes["camera0"], r1["base"], planes["camera1"])
    d0 = r0["base"]["distance_in"] - r0["gt_in"]
    d1 = r1["base"]["distance_in"] - r0["gt_in"]
    di = (tri["distance_in"] - r0["gt_in"]) if tri else float("nan")
    ys = tri["y_ft"] if tri else float("nan")
    dtk = abs(r0["th_take"] - r1["th_take"]) if (r0["th_take"] is not None and r1["th_take"] is not None) else float("nan")
    den = abs(r0["th_ent"] - r1["th_ent"]) if (r0["th_ent"] is not None and r1["th_ent"] is not None) else float("nan")
    lr = (r0["L_med"] / r1["L_med"]) if (r0["L_med"] and r1["L_med"]) else float("nan")
    print(f"{jid} | {d0:+6.2f} | {d1:+6.2f} | {di:+6.2f} | {ys:7.2f} | {dtk:6.2f} | {den:6.2f} | {lr:5.2f} | {len(r0['sel']):2d}/{len(r1['sel']):2d}")

# Check the 8 missed deselections in paired jumps
missed = []
for jid, cams in sorted(by_jump.items()):
    if "camera0" not in cams or "camera1" not in cams:
        continue
    r0, r1 = cams["camera0"], cams["camera1"]
    sv = feat_mod.compute_single_view_flags(r0["recs"], r1["recs"])
    m0 = {int(x["frame"]): x for x in r0["recs"]}
    m1_f = {int(x["frame"]): x for x in r1["recs"]}
    for f in sorted(set(m0) & set(m1_f)):
        if sv["flags"][f]:
            continue
        for cam, rec in (("camera0", m0[f]), ("camera1", m1_f[f])):
            if rec.get("deselected"):
                missed.append((jid, cam, f, rec.get("tailset"), rec.get("nose")))
print(f"Missed deselections ({len(missed)}):")
for m in missed:
    print(" ", m[0], m[1], f"f={m[2]}", "has_tail=", m[3] is not None, "has_nose=", m[4] is not None)
