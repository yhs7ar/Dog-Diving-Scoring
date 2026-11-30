"""P0 — Read-only physics & observability audit for nose detection in test-bench-11-7."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving import trajectory as Tmod          # noqa: E402
from dog_diving.pool import calib as Cmod          # noqa: E402
from dog_diving.pool import homography as Hmod     # noqa: E402
from dog_diving.pool import lens as Lmod           # noqa: E402
from test_bench import manifest as Mmod            # noqa: E402
from test_bench.scoring import registry        # noqa: E402
from test_bench.scoring.arc_2d import _select as select_points  # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "nose_physics" / "p0"


def cam_of(cid: str) -> str:
    return "camera0" if cid.endswith("_camera0") else "camera1"


def pool_basis(plane_doc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return unit (u_pool, v_up) in raw image space along dock->pool (+X) and image-up."""
    H = np.asarray(plane_doc["homography"], dtype=float).reshape(3, 3)
    lens = Cmod.lens_from_document(plane_doc)
    yc = 10.5
    pts_u = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]], dtype=float))
    pts_r = Lmod.distort_points(pts_u, lens) if lens is not None else pts_u
    u = pts_r[1] - pts_r[0]
    u = u / np.linalg.norm(u)
    # Orthogonal vector pointing UP in image (negative image y)
    v = np.array([-u[1], u[0]], dtype=float)
    if v[1] > 0:
        v = -v
    return u, v


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 4:
        return None
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 4:
        return None
    rx = np.argsort(np.argsort(np.asarray(xs, dtype=float))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(ys, dtype=float))).astype(float)
    return pearson_r(rx.tolist(), ry.tolist())


def load_clips() -> tuple[list[str], dict[str, dict], dict[str, tuple[np.ndarray, np.ndarray]]]:
    cids = sorted({r["clip"] for r in csv.DictReader((REPO / "out/prebake/ab/e5_ctl.csv").open(encoding="utf-8"))})
    planes = {
        "camera0": json.loads((REPO / "planes/camera0_2026-11-20_01-44-19.pool.json").read_text(encoding="utf-8")),
        "camera1": json.loads((REPO / "planes/camera1_2026-11-20_01-48-37.pool.json").read_text(encoding="utf-8")),
    }
    bases = {cam: pool_basis(doc) for cam, doc in planes.items()}
    return cids, planes, bases


def angle_diff_deg(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cids, planes, bases = load_clips()
    row_feats: list[dict] = []
    clip_rows: list[dict] = []
    align_ok = 0

    for cid in cids:
        cdir = REPO / "analyzed-clips" / cid
        cam = cam_of(cid)
        u_pool, v_up = bases[cam]
        man = Mmod.read_manifest(cdir)
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        dets = json.loads((cdir / "detections.json").read_text(encoding="utf-8"))
        recs = dets if isinstance(dets, list) else dets.get("records", [])
        fsize = [int(man["meta"]["width"]), int(man["meta"]["height"])]

        pts = Tmod.assemble(recs)
        res = registry.run("traj_1_2", pts, planes[cam],
                           {"selection": "flight_run_drop", "n_points": 20, "frame_size": fsize})
        sel = select_points(pts, "flight_run_drop", 20)
        sel_frames = {int(p["frame"]) for p in sel}
        if len(sel) >= 2:
            disp = np.array([sel[-1]["x"] - sel[0]["x"], sel[-1]["y"] - sel[0]["y"]], dtype=float)
            if float(np.dot(disp, u_pool)) > 0:
                align_ok += 1

        det_rows = []
        for r in recs:
            n, t = r.get("nose"), r.get("tailset")
            if not n or not t:
                continue
            b = np.array([float(n[0]) - float(t[0]), float(n[1]) - float(t[1])], dtype=float)
            L = float(np.linalg.norm(b))
            bu, bv = float(np.dot(b, u_pool)), float(np.dot(b, v_up))
            theta = math.degrees(math.atan2(bv, bu))
            det_rows.append({
                "clip": cid, "cam": cam, "frame": int(r["frame"]),
                "accepted": bool(r.get("accepted")), "deselected": bool(r.get("deselected")),
                "in_sel": int(r["frame"]) in sel_frames,
                "L": L, "theta": theta, "heading_fwd": bu > 0.0,
                "tail_lower": float(t[1]) > float(n[1]),
                "nose_conf": float(n[2]), "tail_conf": float(t[2]),
            })
        for i, dr in enumerate(det_rows):
            if i > 0:
                dt = max(1, dr["frame"] - det_rows[i - 1]["frame"])
                dr["dtheta_df"] = abs(angle_diff_deg(dr["theta"], det_rows[i - 1]["theta"])) / dt
                dr["dL_df"] = abs(dr["L"] - det_rows[i - 1]["L"]) / dt
            else:
                dr["dtheta_df"] = dr["dL_df"] = None
            win_L = [det_rows[j]["L"] for j in range(max(0, i - 1), min(len(det_rows), i + 2))]
            med_L = float(np.median(win_L))
            dr["L_rel_resid"] = abs(dr["L"] - med_L) / max(1.0, med_L)
        row_feats.extend(det_rows)

        srows = [r for r in det_rows if r["in_sel"]]
        gt_in = gt.get("gt_in")
        judge_in = gt.get("judge_in")
        d_in = res.get("distance_in") if res["status"] == "ok" else None
        clip_rows.append({
            "clip": cid, "cam": cam, "status": res["status"],
            "d_in": d_in, "gt_in": gt_in, "judge_in": judge_in,
            "err_gt": (d_in - gt_in) if (d_in is not None and gt_in is not None) else None,
            "abs_gt": abs(d_in - gt_in) if (d_in is not None and gt_in is not None) else None,
            "abs_judge": abs(d_in - judge_in) if (d_in is not None and judge_in is not None) else None,
            "theta_takeoff": float(np.median([r["theta"] for r in srows[:2]])) if srows else None,
            "theta_entry": float(np.median([r["theta"] for r in srows[-2:]])) if srows else None,
            "L_med": float(np.median([r["L"] for r in srows])) if srows else None,
            "tail_first_entry": bool(srows[-1]["tail_lower"]) if srows else None,
            "nose_conf_med": float(np.median([r["nose_conf"] for r in srows])) if srows else None,
        })
    summarize_and_write(cids, bases, align_ok, row_feats, clip_rows)


def summarize_and_write(cids, bases, align_ok, row_feats, clip_rows) -> None:
    ok_clips = [c for c in clip_rows if c["abs_gt"] is not None]
    abs_gts = [c["abs_gt"] for c in ok_clips]
    acc = [r for r in row_feats if r["accepted"] and not r["deselected"]]
    des = [r for r in row_feats if r["deselected"]]

    def _sep(name: str, pred) -> dict:
        da = sum(1 for r in acc if pred(r))
        dd = sum(1 for r in des if pred(r))
        prec = dd / (dd + da) if (dd + da) else 0.0
        rec = dd / len(des) if des else 0.0
        return {"des_hits": dd, "des_n": len(des), "acc_hits": da, "acc_n": len(acc),
                "precision": round(prec, 4), "recall": round(rec, 4)}

    separability = {
        "heading_reversed": _sep("heading_reversed", lambda r: not r["heading_fwd"]),
        "dtheta_gt_20": _sep("dtheta_gt_20", lambda r: r["dtheta_df"] is not None and r["dtheta_df"] > 20.0),
        "dtheta_gt_35": _sep("dtheta_gt_35", lambda r: r["dtheta_df"] is not None and r["dtheta_df"] > 35.0),
        "dtheta_gt_50": _sep("dtheta_gt_50", lambda r: r["dtheta_df"] is not None and r["dtheta_df"] > 50.0),
        "L_rel_resid_gt_25pct": _sep("L_rel_resid_gt_25pct", lambda r: r["L_rel_resid"] > 0.25),
        "L_rel_resid_gt_40pct": _sep("L_rel_resid_gt_40pct", lambda r: r["L_rel_resid"] > 0.40),
        "nose_conf_lt_0p30": _sep("nose_conf_lt_0p30", lambda r: r["nose_conf"] < 0.30),
    }

    def _corr_pair(xk: str, yk: str, cam_filter: str | None = None) -> dict:
        sub = [c for c in ok_clips if c[xk] is not None and c[yk] is not None
               and (cam_filter is None or c["cam"] == cam_filter)]
        xs, ys = [c[xk] for c in sub], [c[yk] for c in sub]
        return {"n": len(sub), "r": pearson_r(xs, ys), "rho": spearman_rho(xs, ys)}

    correlations = {
        "theta_takeoff_vs_gt_in": _corr_pair("theta_takeoff", "gt_in"),
        "theta_takeoff_vs_err_gt": _corr_pair("theta_takeoff", "err_gt"),
        "theta_takeoff_vs_abs_gt": _corr_pair("theta_takeoff", "abs_gt"),
        "theta_entry_vs_gt_in": _corr_pair("theta_entry", "gt_in"),
        "theta_entry_vs_err_gt": _corr_pair("theta_entry", "err_gt"),
        "theta_entry_vs_abs_gt": _corr_pair("theta_entry", "abs_gt"),
        "L_med_vs_gt_in_cam0": _corr_pair("L_med", "gt_in", "camera0"),
        "L_med_vs_gt_in_cam1": _corr_pair("L_med", "gt_in", "camera1"),
        "L_med_vs_err_gt_cam0": _corr_pair("L_med", "err_gt", "camera0"),
        "L_med_vs_err_gt_cam1": _corr_pair("L_med", "err_gt", "camera1"),
    }

    tail_first = [c for c in ok_clips if c["tail_first_entry"] is True]
    nose_first = [c for c in ok_clips if c["tail_first_entry"] is False]
    metrics = {
        "n_clips": len(cids), "n_rows": len(row_feats),
        "n_accepted": len(acc), "n_deselected": len(des),
        "basis_align_ok": align_ok,
        "u_pool": {k: [round(float(x), 4) for x in v[0]] for k, v in bases.items()},
        "baseline_check": {
            "n_ok": len(ok_clips),
            "mean_abs_gt_in": round(float(np.mean(abs_gts)), 4),
            "median_abs_gt_in": round(float(np.median(abs_gts)), 4),
            "le_6_in": int(sum(1 for v in abs_gts if v <= 6.0)),
            "le_5_in": int(sum(1 for v in abs_gts if v <= 5.0)),
        },
        "entry_regime": {
            "tailset_first_n": len(tail_first),
            "tailset_first_mean_abs_gt": round(float(np.mean([c["abs_gt"] for c in tail_first])), 4) if tail_first else None,
            "nose_first_n": len(nose_first),
            "nose_first_mean_abs_gt": round(float(np.mean([c["abs_gt"] for c in nose_first])), 4) if nose_first else None,
        },
        "theta_takeoff_deg_p10_p50_p90": [round(float(x), 2) for x in np.percentile([c["theta_takeoff"] for c in ok_clips], [10, 50, 90])],
        "theta_entry_deg_p10_p50_p90": [round(float(x), 2) for x in np.percentile([c["theta_entry"] for c in ok_clips], [10, 50, 90])],
        "L_px_acc_p10_p50_p90": [round(float(x), 2) for x in np.percentile([r["L"] for r in acc], [10, 50, 90])],
        "separability": separability,
        "correlations": correlations,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
