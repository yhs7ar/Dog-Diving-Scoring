"""X1 — Camera1 (and Camera0) implied-focal H/K re-solve falsification probe.

Re-solves H and K at the implied focal length (f=446.3 / 446.14 px for camera1,
f=361.7 / 362.22 px for camera0) via:
  1. Decompose H_orig at K(f) -> (R, t) -> H_pose = homography_from_pose(K, R, t)
  2. Route A' (pose_from_vps_and_points) from the 2 marks + quad edge VPs at K(f)
  3. Joint 7-DOF (f, rvec, tvec) nonlinear least squares on the 4 quad corners

Recomputes window='all' scores via test_bench.scoring.registry.run('traj_1_2', ...)
across all 83 clips and evaluates the X1 gate:
  - far-rung 5 ft spacing re-projects within 1%
  - |d - gt| drops >= 5 in on >= 20/34 camera1 clips (vs < 2 in -> I2 dead)
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7")
sys.path.insert(0, str(REPO / "src"))

from dog_diving import trajectory as traj_mod  # noqa: E402
from dog_diving.pool import calib as Cmod      # noqa: E402
from dog_diving.pool import homography as Hmod # noqa: E402
from dog_diving.pool import lens as Lmod       # noqa: E402
from dog_diving.pool import vanishing as Vmod  # noqa: E402
from test_bench import manifest as Mmod        # noqa: E402
from test_bench.scoring import registry        # noqa: E402

OUT_DIR = REPO / "out" / "prebake" / "pareto" / "x1"


def find_best_f(H: np.ndarray, cx: float, cy: float) -> float:
    fs = np.geomspace(150.0, 3000.0, 2000)
    vals = [
        Hmod.decompose_plane_homography(
            H, np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        ).info["orthonormality"]
        for f in fs
    ]
    i = int(np.argmin(vals))
    lo, hi = fs[max(0, i - 2)], fs[min(len(fs) - 1, i + 2)]
    best_f, best_v = float(fs[i]), vals[i]
    for f in np.linspace(lo, hi, 2000):
        v = Hmod.decompose_plane_homography(
            H, np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        ).info["orthonormality"]
        if v < best_v:
            best_v, best_f = v, float(f)
    return best_f


def quad_correspondences(doc: dict) -> tuple[np.ndarray, np.ndarray]:
    pl = doc["plane"]
    off, L, Wd = float(pl["dock_offset_ft"]), float(pl["length_ft"]), float(pl["width_ft"])
    tags = ("00", "10", "11", "01")
    W = np.array([[off + int(t[0]) * L, int(t[1]) * Wd] for t in tags], dtype=float)
    I = np.array([pl["corners"][t] for t in tags], dtype=float)
    return W, I


def solve_joint_frt(W: np.ndarray, I: np.ndarray, f0: float, cx: float, cy: float,
                    R0: np.ndarray, t0: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Coordinate/Gauss-Newton polish of (f, rvec, tvec) minimizing corner px RMS."""
    rvec0, _ = cv2.Rodrigues(R0)
    x = np.concatenate([[f0], rvec0.ravel(), t0.ravel()])

    def proj(params: np.ndarray) -> np.ndarray:
        f = float(params[0])
        R, _ = cv2.Rodrigues(params[1:4].reshape(3, 1))
        t = params[4:7]
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        H = Hmod.homography_from_pose(K, R, t)
        return (Hmod.apply_homography(H, W) - I).ravel()

    res = Lmod._least_squares(proj, x, max_iter=200)
    p = np.asarray(res.x, dtype=float)
    R_opt, _ = cv2.Rodrigues(p[1:4].reshape(3, 1))
    return float(p[0]), R_opt, p[4:7]


def make_plane_variant(orig: dict, f_new: float, H_new: np.ndarray,
                       R_new: np.ndarray, t_new: np.ndarray, ortho: float,
                       source_tag: str, W: np.ndarray, I: np.ndarray) -> dict:
    doc = json.loads(json.dumps(orig))
    cx, cy = doc["lens"]["K"][0][2], doc["lens"]["K"][1][2]
    w_img = int(doc["image_size"][0])
    K_new = np.array([[f_new, 0.0, cx], [0.0, f_new, cy], [0.0, 0.0, 1.0]])
    doc["lens"]["K"] = K_new.tolist()
    doc["lens"]["focal_ratio"] = float(f_new / w_img)
    doc["lens"]["source"] = source_tag
    doc["homography"] = H_new.tolist()
    doc["homography_info"]["residual"] = Hmod.homography_residual_ft(H_new, W, I)
    doc["pose"]["R"] = R_new.tolist()
    doc["pose"]["t"] = [float(v) for v in t_new]
    doc["pose"]["orthonormality"] = float(ortho)
    C = -(R_new.T @ np.asarray(t_new, float))
    doc["pose"]["camera_centre_ft"] = [float(v) for v in C]
    doc["pose"]["camera_height_ft"] = float(C[2])
    doc["gates"] = Cmod.validate_gates(doc)
    return doc


def plane_diagnostics(doc: dict, W: np.ndarray, I: np.ndarray, marks_span_ft: float) -> dict:
    H = Hmod.normalise_homography(np.array(doc["homography"], float))
    rec = Hmod.apply_homography_inv(H, I)
    rep = Hmod.apply_homography(H, W)
    dx_far = float(rec[1, 0] - rec[0, 0])
    dx_err_pct = 100.0 * abs(dx_far - marks_span_ft) / marks_span_ft
    px_res = np.linalg.norm(rep - I, axis=1)
    ft_res = np.linalg.norm(rec - W, axis=1)
    # 5 ft spacing along Y=10.5 from X=25 to X=30 (camera1) or 0 to 35
    return {
        "f_px": float(doc["lens"]["K"][0][0]),
        "focal_ratio": float(doc["lens"]["focal_ratio"]),
        "ortho": float(doc["pose"]["orthonormality"]),
        "W3_pass": bool(doc["gates"]["W3"]["pass"]),
        "W4_pass": bool(doc["gates"]["W4"]["pass"]),
        "camera_centre_ft": [round(float(v), 4) for v in doc["pose"]["camera_centre_ft"]],
        "far_rung_span_true_ft": float(marks_span_ft),
        "far_rung_reproj_ft": float(dx_far),
        "far_rung_err_pct": float(dx_err_pct),
        "corner_rms_px": float(np.sqrt(np.mean(px_res ** 2))),
        "corner_rms_ft": float(np.sqrt(np.mean(ft_res ** 2))),
    }


def summarize_scores(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    abs_gt = [abs(r["d"] - r["gt"]) for r in ok if r["gt"] is not None]
    sgn_gt = [r["d"] - r["gt"] for r in ok if r["gt"] is not None]
    abs_j = [abs(r["d"] - r["judge"]) for r in ok if r["judge"] is not None]
    sgn_j = [r["d"] - r["judge"] for r in ok if r["judge"] is not None]
    return {
        "n_clips": len(rows),
        "n_ok": len(ok),
        "mean_abs_gt_in": float(np.mean(abs_gt)) if abs_gt else None,
        "median_abs_gt_in": float(np.median(abs_gt)) if abs_gt else None,
        "mean_signed_gt_in": float(np.mean(sgn_gt)) if sgn_gt else None,
        "le_3_gt": int(sum(1 for v in abs_gt if v <= 3.0)),
        "le_6_gt": int(sum(1 for v in abs_gt if v <= 6.0)),
        "mean_abs_judge_in": float(np.mean(abs_j)) if abs_j else None,
        "median_abs_judge_in": float(np.median(abs_j)) if abs_j else None,
        "mean_signed_judge_in": float(np.mean(sgn_j)) if sgn_j else None,
        "le_6_judge": int(sum(1 for v in abs_j if v <= 6.0)),
    }


def cross_at_y(H: np.ndarray, coeffs: dict, yc: float) -> float | None:
    p = Hmod.apply_homography(H, np.array([[0.0, yc], [35.0, yc]]))
    line = np.cross([p[0, 0], p[0, 1], 1.0], [p[1, 0], p[1, 1], 1.0])
    a, b, c = coeffs["a"], coeffs["b"], coeffs["c"]
    A, B, C = a * line[1], b * line[1] + line[0], c * line[1] + line[2]
    disc = B * B - 4 * A * C
    if abs(A) < 1e-12 or disc < 0:
        return None
    sq = math.sqrt(disc)
    best = None
    for xr in [(-B + sq) / (2 * A), (-B - sq) / (2 * A)]:
        yr = a * xr * xr + b * xr + c
        Xw = float(Hmod.apply_homography_inv(H, [[xr, yr]])[0, 0])
        if -5.0 <= Xw <= 40.0 and (best is None or Xw > best):
            best = Xw
    return None if best is None else best * 12.0


def compute_bias_decomposition(res_doc: dict, planes: dict, clips_data: dict) -> dict:
    out = {}
    for cam in ("camera0", "camera1"):
        H = np.array(planes[cam]["orig"]["homography"], float)
        d_gt, y_gt_l, term_y, term_p = [], [], [], []
        for row in res_doc["rows"]:
            cid = row["clip_id"]
            if not cid.endswith("_" + cam):
                continue
            r_all = [r for r in row["runs"] if str(r["n_points"]) == "all"][0]
            sc = r_all["score"]
            if sc["status"] != "ok":
                continue
            gt = clips_data[cid]["gt"]
            y_gt = float(Hmod.apply_homography_inv(H, [[gt["x_px"], gt["y_px"]]])[0, 1])
            y_gt_l.append(y_gt)
            d0 = float(sc["distance_in"])
            d_gt.append(d0 - gt["gt_in"])
            dy_d = cross_at_y(H, sc["fit"]["coeffs"], y_gt)
            if dy_d is not None:
                term_y.append(d0 - dy_d)
                term_p.append(dy_d - gt["gt_in"])
        out[cam] = {
            "n_ok": len(d_gt),
            "gt_y_ft_mean": float(np.mean(y_gt_l)),
            "gt_y_ft_median": float(np.median(y_gt_l)),
            "signed_d_minus_gt_mean_in": float(np.mean(d_gt)),
            "y_assumption_term_mean_in": float(np.mean(term_y)),
            "y_assumption_term_median_in": float(np.median(term_y)),
            "parabola_contact_term_mean_in": float(np.mean(term_p)),
            "parabola_contact_term_abs_mean_in": float(np.mean(np.abs(term_p))),
        }
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_path = next((REPO / "out/prebake/copies").glob("*/results/*.json"))
    res_doc = json.loads(res_path.read_text(encoding="utf-8"))
    clip_ids = [r["clip_id"] for r in res_doc["rows"]]

    specs = {
        "camera0": ("planes/camera0_2026-11-20_01-44-19.pool.json", 361.7, 35.0),
        "camera1": ("planes/camera1_2026-11-20_01-48-37.pool.json", 446.3, 5.0),
    }
    planes: dict[str, dict[str, dict]] = {}
    plane_diag: dict[str, dict[str, dict]] = {}

    for cam, (rel_p, f_e1, span_ft) in specs.items():
        orig = json.loads((REPO / rel_p).read_text(encoding="utf-8"))
        H0 = Hmod.normalise_homography(np.array(orig["homography"], float))
        cx, cy = orig["lens"]["K"][0][2], orig["lens"]["K"][1][2]
        W, I = quad_correspondences(orig)

        f_opt = find_best_f(H0, cx, cy)
        variants = {"orig": orig}
        for tag, f_val in [("e1_f", f_e1), ("opt_f", f_opt)]:
            K = np.array([[f_val, 0.0, cx], [0.0, f_val, cy], [0.0, 0.0, 1.0]])
            p = Hmod.decompose_plane_homography(H0, K)
            Hp = Hmod.homography_from_pose(K, p.R, p.t)
            variants[tag] = make_plane_variant(orig, f_val, Hp, p.R, p.t, p.info["orthonormality"], tag, W, I)

        # Route A' from quad edges + far marks at f_e1 (use 4 corners to fix Y-axis sign)
        vp_a = np.cross(Vmod.line_from_points(I[0], I[1]), Vmod.line_from_points(I[3], I[2]))
        vp_t = np.cross(Vmod.line_from_points(I[0], I[3]), Vmod.line_from_points(I[1], I[2]))
        K_e1 = np.array([[f_e1, 0.0, cx], [0.0, f_e1, cy], [0.0, 0.0, 1.0]])
        Rap, tap, iap = Hmod.pose_from_vps_and_points(K_e1, vp_a, vp_t, W, I)
        Hap = Hmod.homography_from_pose(K_e1, Rap, tap)
        pap = Hmod.decompose_plane_homography(Hap, K_e1)
        variants["route_ap"] = make_plane_variant(orig, f_e1, Hap, Rap, tap, pap.info["orthonormality"], "route_ap", W, I)

        # Joint 7-DOF (f, rvec, tvec) polish
        p_init = Hmod.decompose_plane_homography(H0, np.array([[f_opt, 0.0, cx], [0.0, f_opt, cy], [0.0, 0.0, 1.0]]))
        fj, Rj, tj = solve_joint_frt(W, I, f_opt, cx, cy, p_init.R, p_init.t)
        Kj = np.array([[fj, 0.0, cx], [0.0, fj, cy], [0.0, 0.0, 1.0]])
        Hj = Hmod.homography_from_pose(Kj, Rj, tj)
        pj = Hmod.decompose_plane_homography(Hj, Kj)
        variants["joint_frt"] = make_plane_variant(orig, fj, Hj, Rj, tj, pj.info["orthonormality"], "joint_frt", W, I)

        planes[cam] = variants
        plane_diag[cam] = {k: plane_diagnostics(v, W, I, span_ft) for k, v in variants.items()}

    # Score all 83 clips on window='all' across variants
    clips_data = {}
    for cid in clip_ids:
        cd = REPO / "analyzed-clips" / cid
        man = Mmod.read_manifest(cd)
        recs = Mmod.read_json(cd / "detections.json")
        gt = Mmod.read_json(cd / "ground_truth.json")
        meta = man["meta"]
        clips_data[cid] = {
            "cam": "camera" + cid.split("_camera")[1],
            "points": traj_mod.assemble(recs),
            "gt": gt,
            "frame_size": [int(meta["width"]), int(meta["height"])],
        }

    results_by_var: dict[str, dict[str, list[dict]]] = {}
    for vtag in ("orig", "e1_f", "opt_f", "route_ap", "joint_frt"):
        results_by_var[vtag] = {"camera0": [], "camera1": [], "all": []}
        for cid, cinfo in clips_data.items():
            cam = cinfo["cam"]
            cfg = {"selection": "last_n", "n_points": "all", "frame_size": cinfo["frame_size"]}
            sc = registry.run("traj_1_2", cinfo["points"], planes[cam][vtag], cfg)
            gt = cinfo["gt"]
            row = {
                "clip": cid, "cam": cam, "status": sc["status"],
                "d": sc["distance_in"] if sc["status"] == "ok" else None,
                "gt": gt.get("gt_in"),
                "judge": gt.get("judge_in") if gt.get("judge_present") else None,
            }
            results_by_var[vtag][cam].append(row)
            results_by_var[vtag]["all"].append(row)

    summary = {v: {s: summarize_scores(results_by_var[v][s]) for s in ("camera0", "camera1", "all")}
               for v in results_by_var}

    # Gate comparisons vs orig for camera1 (and camera0) on e1_f, opt_f, route_ap, joint_frt
    gate = {}
    for cam in ("camera1", "camera0"):
        orig_rows = {r["clip"]: r for r in results_by_var["orig"][cam]}
        gate[cam] = {}
        for vtag in ("e1_f", "opt_f", "route_ap", "joint_frt"):
            deltas_d, drops_gt = [], []
            for r in results_by_var[vtag][cam]:
                r0 = orig_rows[r["clip"]]
                if r["status"] == "ok" and r0["status"] == "ok" and r["gt"] is not None:
                    deltas_d.append(r["d"] - r0["d"])
                    drops_gt.append(abs(r0["d"] - r["gt"]) - abs(r["d"] - r["gt"]))
            gate[cam][vtag] = {
                "n_paired_ok": len(deltas_d),
                "mean_d_shift_in": float(np.mean(deltas_d)),
                "max_abs_d_shift_in": float(np.max(np.abs(deltas_d))),
                "mean_abs_gt_drop_in": float(np.mean(drops_gt)),
                "median_abs_gt_drop_in": float(np.median(drops_gt)),
                "n_drop_ge_5_in": int(sum(1 for v in drops_gt if v >= 5.0)),
                "n_drop_ge_2_in": int(sum(1 for v in drops_gt if v >= 2.0)),
                "n_worse_ge_2_in": int(sum(1 for v in drops_gt if v <= -2.0)),
            }

    # Verify orig matches standing results JSON 0/83
    max_ctl_diff = 0.0
    for row in res_doc["rows"]:
        cid = row["clip_id"]
        cam = "camera" + cid.split("_camera")[1]
        r_ctl = [r for r in row["runs"] if str(r["n_points"]) == "all"][0]
        r_our = next(r for r in results_by_var["orig"][cam] if r["clip"] == cid)
        assert r_ctl["score"]["status"] == r_our["status"], f"status mismatch {cid}"
        if r_our["status"] == "ok":
            max_ctl_diff = max(max_ctl_diff, abs(r_ctl["score"]["distance_in"] - r_our["d"]))

    bias_decomp = compute_bias_decomposition(res_doc, planes, clips_data)
    out = {
        "control_max_abs_diff_in": max_ctl_diff,
        "plane_diagnostics": plane_diag,
        "summary_by_variant": summary,
        "gate_vs_orig": gate,
        "bias_decomposition": bias_decomp,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"control_max_abs_diff_in": max_ctl_diff, "gate_cam1": gate["camera1"], "gate_cam0": gate["camera0"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
