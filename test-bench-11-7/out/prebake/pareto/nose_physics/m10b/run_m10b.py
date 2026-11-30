"""M10b: Evaluate Colab re-detect outputs (cand2, track_v1, nose_recover)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
M1_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m1"
M5_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m5"
P2_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "p2"
OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "m10b"
sys.path.insert(0, str(M1_DIR))
sys.path.insert(0, str(M5_DIR))
sys.path.insert(0, str(P2_DIR))
import run_m1 as m1  # noqa: E402
import run_p2 as p2  # noqa: E402


def load_recs(folder: Path, clip: str) -> list[dict]:
    d = json.loads((folder / clip / "detections.json").read_text(encoding="utf-8"))
    return d.get("records", d.get("frames", [])) if isinstance(d, dict) else d


def select_cand_bv(recs: list[dict], u_pool: np.ndarray, v_up: np.ndarray,
                   mode: str = "heading_pitch_len") -> list[dict]:
    """Select candidate per frame using M2/M3 body-vector physics."""
    out = []
    # First pass: collect single-candidate lengths & angles for median reference
    single_L, single_th = [], []
    for rec in recs:
        cands = rec.get("candidates") or []
        if len(cands) == 1:
            c = cands[0]
            if c.get("nose") and c.get("tailset"):
                v = np.array([c["nose"][0] - c["tailset"][0], c["nose"][1] - c["tailset"][1]], float)
                L = float(np.linalg.norm(v))
                if L > 1.0:
                    single_L.append(L)
                    single_th.append(float(np.arctan2(np.dot(v, v_up), np.dot(v, u_pool))))
    L_med = float(np.median(single_L)) if single_L else None
    th_med = float(np.median(single_th)) if single_th else None

    prev_th = th_med
    for rec in recs:
        cands = rec.get("candidates") or []
        if len(cands) <= 1:
            out.append(rec)
            if len(cands) == 1 and cands[0].get("nose") and cands[0].get("tailset"):
                v = np.array([cands[0]["nose"][0] - cands[0]["tailset"][0], cands[0]["nose"][1] - cands[0]["tailset"][1]], float)
                if np.linalg.norm(v) > 1.0:
                    prev_th = float(np.arctan2(np.dot(v, v_up), np.dot(v, u_pool)))
            continue
        best_c, best_cost = cands[0], 1e9
        for idx, c in enumerate(cands):
            cost = 0.05 * idx  # slight tie-break toward higher conf (cand 0)
            if c.get("nose") and c.get("tailset"):
                v = np.array([c["nose"][0] - c["tailset"][0], c["nose"][1] - c["tailset"][1]], float)
                L = float(np.linalg.norm(v))
                th = float(np.arctan2(np.dot(v, v_up), np.dot(v, u_pool))) if L > 1.0 else 0.0
                if "heading" in mode and np.dot(v, u_pool) < 0:
                    cost += 10.0  # reversed heading penalty
                if "pitch" in mode and prev_th is not None and L > 1.0:
                    dth = abs(th - prev_th)
                    cost += min(dth, 2 * np.pi - dth)
                if "len" in mode and L_med is not None and L_med > 1.0:
                    cost += 2.0 * abs(L - L_med) / L_med
            else:
                cost += 5.0
            if cost < best_cost:
                best_cost, best_c = cost, c
        new_rec = dict(rec)
        new_rec["tailset"] = best_c.get("tailset")
        new_rec["nose"] = best_c.get("nose")
        out.append(new_rec)
        if new_rec.get("nose") and new_rec.get("tailset"):
            v = np.array([new_rec["nose"][0] - new_rec["tailset"][0], new_rec["nose"][1] - new_rec["tailset"][1]], float)
            if np.linalg.norm(v) > 1.0:
                prev_th = float(np.arctan2(np.dot(v, v_up), np.dot(v, u_pool)))
    return out


def score_recs(recs: list[dict], plane, fsize, use_m1=False, fold_stat=None, u_pool=None, v_up=None,
               use_m5=False):
    pts = [{"frame": int(r["frame"]), "x": float(r["tailset"][0]), "y": float(r["tailset"][1])}
           for r in recs if r.get("tailset")]
    sel = m1.select_points(pts, "flight_run_drop", 20)
    if len(sel) < 3:
        return {"status": "failed", "distance_in": None}
    abc0 = m1.fit_prior_parabola(sel)
    base_res = {"status": "failed", "distance_in": None} if abc0 is None else m1.score_with_coeffs(
        sel, *abc0, plane, fsize)
    if not use_m1 and not use_m5:
        return base_res
    x_span = float(max(p["x"] for p in sel) - min(p["x"] for p in sel))
    is_sp = (len(sel) <= 10) or (x_span < 180.0) or (base_res["status"] != "ok")
    if use_m1 and is_sp:
        dt, ge = fold_stat
        # estimate theta_body & v0_x from sel + recs
        by_f = {int(f["frame"]): f for f in recs}
        ths = []
        for p in sel[:5]:
            rec = by_f.get(int(p["frame"]))
            if rec and rec.get("nose") and rec.get("tailset"):
                v = np.array([rec["nose"][0] - rec["tailset"][0], rec["nose"][1] - rec["tailset"][1]], float)
                if np.linalg.norm(v) > 1.0:
                    ths.append(float(np.arctan2(np.dot(v, v_up), np.dot(v, u_pool))))
        th_b = float(np.median(ths)) if ths else None
        s0 = m1.slope_from_theta(th_b + dt, u_pool, v_up, -1.0) if th_b is not None else None
        v0_x = abs(float(sel[min(4, len(sel)-1)]["x"] - sel[0]["x"])) / max(1, min(4, len(sel)-1))
        ap = (ge / (v0_x ** 2)) if v0_x > 1.0 else None
        abc = m1.fit_prior_parabola(sel, s0=s0, lam_slope=200.0, a_prior=ap, lam_a=1.0)
        if abc is not None:
            return m1.score_with_coeffs(sel, *abc, plane, fsize)
    if use_m5 and base_res["status"] != "ok":
        by_f = {int(f["frame"]): f for f in recs}
        abc = p2.fit_coupled_prior(sel, by_f, w_nose=0.5)
        if abc is not None:
            return m1.score_with_coeffs(sel, *abc, plane, fsize)
    return base_res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, planes, bases = m1.load_dataset()
    fold_of = {j: i % 5 for i, j in enumerate(sorted({r["jump"] for r in rows}))}
    fold_stats = {}
    for f in range(5):
        tr = [r for r in rows if fold_of[r["jump"]] != f]
        fold_stats[f] = {}
        for cam in ("camera0", "camera1"):
            u_pool, v_up = bases[cam]
            dt_l, g_l = [], []
            for r in tr:
                if r["base"]["status"] == "ok" and r["cam"] == cam and len(r["sel"]) >= 12:
                    c = r["base"]["fit"]["coeffs"]
                    if c["a"] > 0:
                        if r["v0_x"] and r["v0_x"] > 1.0:
                            g_l.append(float(c["a"]) * (r["v0_x"] ** 2))
                        if r["theta_body"] is not None:
                            x0 = float(r["sel"][0]["x"])
                            dydx = 2.0 * c["a"] * x0 + c["b"]
                            tv = np.array([1.0, dydx]) * (-1.0 if r["sel"][-1]["x"] < x0 else 1.0)
                            dt_l.append(float(np.arctan2(np.dot(tv, v_up), np.dot(tv, u_pool))) - r["theta_body"])
            fold_stats[f][cam] = (float(np.median(dt_l)) if dt_l else 0.0, float(np.median(g_l)) if g_l else 0.0)

    base_preds = {r["clip"]: r["base"] for r in rows}
    multi_cand_frames = 0
    total_cand2_frames = 0
    preds = {k: {} for k in ["cand2_base", "cand2_bv_hpl", "cand2_bv_hpl_m1", "cand2_bv_hpl_m5", "nose_recover_base", "nose_recover_m1"]}
    for r in rows:
        c = r["clip"]
        u_pool, v_up = bases[r["cam"]]
        fs = fold_stats[fold_of[r["jump"]]][r["cam"]]
        pl, fsz = planes[r["cam"]], r["fsize"]
        c2 = load_recs(REPO / "out" / "cand2", c)
        total_cand2_frames += len(c2)
        multi_cand_frames += sum(1 for rec in c2 if len(rec.get("candidates") or []) > 1)
        c2_bv = select_cand_bv(c2, u_pool, v_up, "heading_pitch_len")
        preds["cand2_base"][c] = score_recs(c2, pl, fsz)
        preds["cand2_bv_hpl"][c] = score_recs(c2_bv, pl, fsz)
        preds["cand2_bv_hpl_m1"][c] = score_recs(c2_bv, pl, fsz, use_m1=True, fold_stat=fs, u_pool=u_pool, v_up=v_up)
        preds["cand2_bv_hpl_m5"][c] = score_recs(c2_bv, pl, fsz, use_m5=True)
        nr = load_recs(REPO / "out" / "nose_recover", c)
        preds["nose_recover_base"][c] = score_recs(nr, pl, fsz)
        preds["nose_recover_m1"][c] = score_recs(nr, pl, fsz, use_m1=True, fold_stat=fs, u_pool=u_pool, v_up=v_up)

    res = {
        "cand2_total_frames": total_cand2_frames,
        "cand2_multi_cand_frames": multi_cand_frames,
        "baseline": m1.summarize_preds(rows, base_preds),
    }
    for k, p in preds.items():
        res[k] = m1.summarize_preds(rows, p)

    # track_v1 (5 clips)
    tv1 = {}
    for p in sorted((REPO / "out" / "track_v1").iterdir()):
        if p.is_dir():
            d = json.loads((p / "tracks.json").read_text(encoding="utf-8"))
            tv1[p.name] = {"entries": len(d.get("entries", [])), "base_ok": base_preds[p.name]["status"] == "ok", "base_d": base_preds[p.name].get("distance_in")}
    res["track_v1"] = tv1
    (OUT_DIR / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict) and "mean_abs_gt_in" in v:
            print(f"{k:22s}: ok={v['ok']}/83 mean={v['mean_abs_gt_in']:.4f} med={v['median_abs_gt_in']:.4f} <=5={v['le_5_in']} lost<=5={v['lost_le5']} new_dead={v['new_dead']}")


if __name__ == "__main__":
    main()
