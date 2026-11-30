"""M10a — Cached two-view body-vector consistency for prefer_cam0/I1 & I15b triage."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m10a"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(M1_DIR))

import run_m1 as m1  # noqa: E402
from test_bench.deselection import features as feat_mod  # noqa: E402
from test_bench.scoring import two_view  # noqa: E402


def clip_body_stats(r: dict, u_pool: np.ndarray, v_up: np.ndarray) -> dict:
    """Compute clip-level body-vector stats on selected points."""
    thetas, Ls, revs = [], [], 0
    for p in r["sel"]:
        rec = r["by_f"].get(int(p["frame"]), {})
        if rec.get("nose") and rec.get("tailset"):
            b = np.array([float(rec["nose"][0]) - float(rec["tailset"][0]),
                          float(rec["nose"][1]) - float(rec["tailset"][1])], dtype=float)
            thetas.append(math.degrees(math.atan2(float(np.dot(b, v_up)), float(np.dot(b, u_pool)))))
            Ls.append(float(math.hypot(b[0], b[1])))
            if float(np.dot(b, u_pool)) < 0.0:
                revs += 1
    return {
        "n_sel": len(r["sel"]),
        "n_bv": len(thetas),
        "th_take": float(np.median(thetas[:3])) if len(thetas) >= 3 else (thetas[0] if thetas else None),
        "th_ent": float(np.median(thetas[-3:])) if len(thetas) >= 3 else (thetas[-1] if thetas else None),
        "L_med": float(np.median(Ls)) if Ls else None,
        "rev_frac": revs / len(thetas) if thetas else 0.0,
    }


def eval_twoview(
    by_jump: dict[str, dict[str, dict]],
    planes: dict,
    rule_fn,
    base_tv: dict[str, dict],
) -> dict:
    """Evaluate a two-view jump rule against prefer_cam0 baseline (45 jumps)."""
    ok_errs, base_errs, pairs, judge_errs = [], [], [], []
    lost_le5, gained_le5, new_dead, revived = [], [], [], []
    by_res = {}
    for jid, cams in sorted(by_jump.items()):
        r0 = cams.get("camera0")
        r1 = cams.get("camera1")
        gt0 = r0["gt_in"] if r0 else r1["gt_in"]
        j0 = r0["judge_in"] if r0 else r1["judge_in"]
        pr = rule_fn(jid, r0, r1, planes)
        br = base_tv[jid]
        by_res[pr["resolved_by"]] = by_res.get(pr["resolved_by"], 0) + 1
        p_ok, b_ok = pr["status"] == "ok", br["status"] == "ok"
        if p_ok:
            e = abs(pr["distance_in"] - gt0)
            ok_errs.append(e)
            judge_errs.append(abs(pr["distance_in"] - j0))
        if b_ok:
            base_errs.append(abs(br["distance_in"] - gt0))
        if p_ok and b_ok:
            pe, be = abs(pr["distance_in"] - gt0), abs(br["distance_in"] - gt0)
            pairs.append((jid, be, pe))
            if be <= 5.0 and pe > 5.0:
                lost_le5.append(jid)
            if be > 5.0 and pe <= 5.0:
                gained_le5.append(jid)
        elif b_ok and not p_ok:
            new_dead.append(jid)
            if abs(br["distance_in"] - gt0) <= 5.0:
                lost_le5.append(jid)
        elif p_ok and not b_ok:
            revived.append(jid)
    return {
        "ok": len(ok_errs), "total": len(by_jump),
        "mean_abs_gt0": round(float(np.mean(ok_errs)), 4) if ok_errs else None,
        "median_abs_gt0": round(float(np.median(ok_errs)), 4) if ok_errs else None,
        "le_5": int(sum(1 for e in ok_errs if e <= 5.0)),
        "le_6": int(sum(1 for e in ok_errs if e <= 6.0)),
        "mean_abs_judge": round(float(np.mean(judge_errs)), 4) if judge_errs else None,
        "paired": m1.boot_delta_ci(pairs),
        "lost_le5": lost_le5, "gained_le5": gained_le5,
        "new_dead": new_dead, "revived": revived, "resolved_by": by_res,
    }


def make_rule(name: str):
    """Return a two-view rule function(jid, r0, r1, planes) -> ScoreResult."""
    def rule(jid: str, r0: dict | None, r1: dict | None, planes: dict) -> dict:
        b0 = r0["base"] if r0 else None
        b1 = r1["base"] if r1 else None
        if name == "prefer_cam0":
            return two_view.select_jump_view(b0, b1, policy="prefer_cam0")
        if name == "i1_always":
            return two_view.select_jump_view(
                b0, b1, policy="prefer_cam0_or_i1_cam1",
                plane0=planes["camera0"], plane1=planes["camera1"],
            )
        p0_res = two_view.select_jump_view(b0, b1, policy="prefer_cam0")
        ok0 = b0 is not None and b0.get("status") == "ok"
        ok1 = b1 is not None and b1.get("status") == "ok"
        if not (ok0 and ok1):
            return p0_res
        tri = two_view.triangulate_landing_y(b0, planes["camera0"], b1, planes["camera1"])
        if tri is None:
            return p0_res
        s0, s1 = r0["bv"], r1["bv"]
        dth_en = abs(s0["th_ent"] - s1["th_ent"]) if (s0["th_ent"] is not None and s1["th_ent"] is not None) else 999.0
        dth_tk = abs(s0["th_take"] - s1["th_take"]) if (s0["th_take"] is not None and s1["th_take"] is not None) else 999.0
        l_err = abs((s0["L_med"] / s1["L_med"]) - 1.0) if (s0["L_med"] and s1["L_med"]) else 999.0
        ys = tri["y_ft"]
        d0, d1 = float(b0["distance_in"]), float(b1["distance_in"])
        cond = False
        if name.startswith("bv_ent_"):
            cond = dth_en <= float(name.split("_")[-1])
        elif name.startswith("bv_take_"):
            cond = dth_tk <= float(name.split("_")[-1])
        elif name.startswith("bv_L_"):
            cond = l_err <= float(name.split("_")[-1])
        elif name == "bv_comb_10_0.20":
            cond = dth_en <= 10.0 and dth_tk <= 15.0 and l_err <= 0.20
        elif name == "nobv_npts_10":
            cond = s0["n_sel"] >= 10 and s1["n_sel"] >= 10
        elif name == "nobv_ystar_7_14":
            cond = 7.0 <= ys <= 14.0
        elif name == "nobv_ystar_8_13":
            cond = 8.0 <= ys <= 13.0
        elif name == "nobv_diff_15":
            cond = abs(d0 - d1) <= 15.0
        elif name == "nobv_diff_25":
            cond = abs(d0 - d1) <= 25.0
        elif name == "bv_ent8_ystar8":
            cond = dth_en <= 8.0 and 8.0 <= ys <= 13.0
        elif name == "bv_ent8_n10":
            cond = dth_en <= 8.0 and s0["n_sel"] >= 10 and s1["n_sel"] >= 10
        elif name == "bv_swap_sparse_cam0":
            if s0["n_sel"] <= 5 and s1["n_sel"] >= 7 and dth_en <= 10.0:
                return two_view._with_view_meta(b1, "camera1", "bv_swap_cam1", "prefer_cam0")
            return p0_res
        if cond:
            out = two_view._with_view_meta(b0, "camera0", "i1_triangulation", "prefer_cam0_or_i1_cam1", triangulation=tri)
            out["distance_in"] = float(tri["distance_in"])
            out["distance_ft"] = float(tri["distance_in"]) / 12.0
            return out
        return p0_res
    return rule


def i15b_sweep(by_jump: dict[str, dict[str, dict]], bases: dict) -> dict:
    """Evaluate I15b single-view flagging + body-vector consistency additions on 38 paired jumps."""
    paired = {j: c for j, c in sorted(by_jump.items()) if "camera0" in c and "camera1" in c}
    schemes = ("base_tailset_xor", "bv_rev_xor", "bv_dtheta_25", "bv_dtheta_35", "bv_dtheta_45", "bv_Lratio_0.35")
    res = {}
    for sc in schemes:
        tot_slots = flagged = tot_desel = caught_desel = 0
        for jid, cams in paired.items():
            r0, r1 = cams["camera0"], cams["camera1"]
            sv = feat_mod.compute_single_view_flags(r0["recs"], r1["recs"])
            m0 = {int(x["frame"]): x for x in r0["recs"]}
            m1_f = {int(x["frame"]): x for x in r1["recs"]}
            u0, v0 = bases["camera0"]
            u1, v1 = bases["camera1"]
            l_rats = []
            for f in sorted(set(m0) & set(m1_f)):
                x0, x1 = m0[f], m1_f[f]
                if x0.get("nose") and x0.get("tailset") and x1.get("nose") and x1.get("tailset"):
                    l0 = math.hypot(x0["nose"][0] - x0["tailset"][0], x0["nose"][1] - x0["tailset"][1])
                    l1 = math.hypot(x1["nose"][0] - x1["tailset"][0], x1["nose"][1] - x1["tailset"][1])
                    if l1 > 1.0:
                        l_rats.append(l0 / l1)
            l_med = float(np.median(l_rats)) if l_rats else 1.0
            for f in sorted(set(m0) & set(m1_f)):
                x0, x1 = m0[f], m1_f[f]
                tot_slots += 1
                d0, d1 = bool(x0.get("deselected")), bool(x1.get("deselected"))
                tot_desel += int(d0) + int(d1)
                fl = sv["flags"][f]
                if not fl and sc != "base_tailset_xor":
                    if x0.get("nose") and x0.get("tailset") and x1.get("nose") and x1.get("tailset"):
                        b0 = np.array([x0["nose"][0] - x0["tailset"][0], x0["nose"][1] - x0["tailset"][1]], float)
                        b1 = np.array([x1["nose"][0] - x1["tailset"][0], x1["nose"][1] - x1["tailset"][1]], float)
                        if sc == "bv_rev_xor":
                            fl = (float(np.dot(b0, u0)) < 0) ^ (float(np.dot(b1, u1)) < 0)
                        elif sc.startswith("bv_dtheta_"):
                            th0 = math.degrees(math.atan2(float(np.dot(b0, v0)), float(np.dot(b0, u0))))
                            th1 = math.degrees(math.atan2(float(np.dot(b1, v1)), float(np.dot(b1, u1))))
                            fl = abs((th0 - th1 + 180.0) % 360.0 - 180.0) > float(sc.split("_")[-1])
                        elif sc == "bv_Lratio_0.35":
                            l0, l1 = float(np.hypot(*b0)), float(np.hypot(*b1))
                            if l1 > 1.0 and l_med > 0.1:
                                fl = abs((l0 / l1) / l_med - 1.0) > 0.35
                flagged += int(fl)
                caught_desel += int(fl and d0) + int(fl and d1)
        res[sc] = {
            "flagged_slots": flagged, "total_slots": tot_slots,
            "slot_frac": round(flagged / tot_slots, 4),
            "caught_desel": caught_desel, "total_desel": tot_desel,
            "desel_recall": round(caught_desel / tot_desel, 4),
        }
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    by_jump: dict[str, dict[str, dict]] = {}
    for r in rows:
        dets = json.loads((REPO / "analyzed-clips" / r["clip"] / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        r["recs"] = recs
        r["by_f"] = {int(rec["frame"]): rec for rec in recs}
        r["bv"] = clip_body_stats(r, *bases[r["cam"]])
        by_jump.setdefault(r["jump"], {})[r["cam"]] = r

    legacy_diff = m1.check_legacy_last_n(rows, planes)
    base_tv = {jid: two_view.select_jump_view(
        c.get("camera0", {}).get("base"), c.get("camera1", {}).get("base"), policy="prefer_cam0"
    ) for jid, c in by_jump.items()}

    names = [
        "prefer_cam0", "i1_always",
        "bv_ent_5", "bv_ent_8", "bv_ent_12", "bv_ent_15",
        "bv_take_10", "bv_take_15", "bv_L_0.15", "bv_L_0.20", "bv_comb_10_0.20",
        "nobv_npts_10", "nobv_ystar_7_14", "nobv_ystar_8_13", "nobv_diff_15", "nobv_diff_25",
        "bv_ent8_ystar8", "bv_ent8_n10", "bv_swap_sparse_cam0",
    ]
    variants = {}
    for nm in names:
        res = eval_twoview(by_jump, planes, make_rule(nm), base_tv)
        variants[nm] = res
        p = res["paired"]
        d_s = f"{p['delta']:+.4f}" if p["delta"] is not None else "None"
        p_s = f"{p['p_lt0']:.3f}" if p["p_lt0"] is not None else "None"
        print(f"{nm:20s} ok={res['ok']:2d}/45 mean={res['mean_abs_gt0']:.4f} med={res['median_abs_gt0']:.4f} le5={res['le_5']:2d} le6={res['le_6']:2d} lost5={len(res['lost_le5']):2d} d={d_s} p={p_s}")

    # Jump-grouped 5-fold CV selecting best BV gate on training folds (min mean_abs_gt0 with 0 lost_le5 if any, else min mean_abs_gt0)
    jids = sorted(by_jump.keys())
    fold_of = {j: i % 5 for i, j in enumerate(jids)}
    bv_grid = ["prefer_cam0", "bv_ent_5", "bv_ent_8", "bv_ent_12", "bv_ent_15", "bv_take_10", "bv_take_15", "bv_L_0.15", "bv_L_0.20", "bv_comb_10_0.20"]
    cv_preds, fold_choices = {}, []
    for f in range(5):
        tr_j = {j: c for j, c in by_jump.items() if fold_of[j] != f}
        te_j = {j: c for j, c in by_jump.items() if fold_of[j] == f}
        best_nm, best_key = "prefer_cam0", (1, -1e9)
        for nm in bv_grid:
            tr_r = eval_twoview(tr_j, planes, make_rule(nm), base_tv)
            key = (1 if len(tr_r["lost_le5"]) == 0 else 0, -tr_r["mean_abs_gt0"])
            if key > best_key:
                best_key, best_nm = key, nm
        fold_choices.append(best_nm)
        rule = make_rule(best_nm)
        for j, c in te_j.items():
            cv_preds[j] = rule(j, c.get("camera0"), c.get("camera1"), planes)
    cv_res = eval_twoview(by_jump, planes, lambda j, r0, r1, pl: cv_preds[j], base_tv)
    cv_res["fold_choices"] = fold_choices
    variants["cv_bv_gate"] = cv_res
    print(f"cv_bv_gate           ok={cv_res['ok']:2d}/45 mean={cv_res['mean_abs_gt0']:.4f} le5={cv_res['le_5']:2d} lost5={len(cv_res['lost_le5']):2d} folds={fold_choices}")

    i15b = i15b_sweep(by_jump, bases)
    for k, v in i15b.items():
        print(f"I15b {k:16s} slots={v['flagged_slots']}/{v['total_slots']} ({v['slot_frac']:.4f}) desel={v['caught_desel']}/{v['total_desel']} ({v['desel_recall']:.4f})")

    out = {"legacy_last_n_max_diff": legacy_diff, "twoview_variants": variants, "i15b_triage": i15b}
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
