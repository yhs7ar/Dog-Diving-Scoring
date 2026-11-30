#!/usr/bin/env python
"""E1 — audit x_ft: plane docs/extents per camera vs the [-1, 18] ft corridor.

Read-only.  Recomputes every number quoted in ``out/prebake/E1_projection.md``
and writes ``out/prebake/E1_metrics.json``.

Run with the bench interpreter::

    ..\test-bench\.venv\Scripts\python.exe out/prebake/e1_projection.py

No writes outside ``out/prebake/**``.  Imports the same modules the feature
dump used, so the projection path (undistort -> H^-1) is identical.
"""
from __future__ import annotations

import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from test_bench import manifest as M            # noqa: E402
from test_bench.deselection import features as F  # noqa: E402

FEAT = REPO / "out" / "prebake" / "features"
OUT = REPO / "out" / "prebake" / "E1_metrics.json"
CORRIDOR = (-1.0, 18.0)
POOL_Y = (0.0, 21.0)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def horizon(H: np.ndarray) -> np.ndarray:
    """Image of the world line at infinity: ``l = H^-T (0,0,1)``, normalised."""
    l = np.linalg.inv(H).T @ np.array([0.0, 0.0, 1.0])
    return l / np.linalg.norm(l[:2])


def py_on(l: np.ndarray, px: float) -> float:
    """The horizon's y at image column ``px``."""
    return float(-(l[0] * px + l[2]) / l[1])


def best_f(H: np.ndarray, cx: float, cy: float):
    """The focal length (px) at which ``K^-1 H`` is closest to two orthonormal columns."""
    best = None
    for f in np.geomspace(150.0, 60000.0, 600):
        A = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]]) @ H
        a1, a2 = A[:, 0], A[:, 1]
        orth = abs(float((a1 / np.linalg.norm(a1)) @ (a2 / np.linalg.norm(a2))))
        ratio = abs(np.linalg.norm(a1) / np.linalg.norm(a2) - 1.0)
        if best is None or orth + ratio < best[0]:
            best = (orth + ratio, float(f), orth, ratio)
    return best


def decompose(H: np.ndarray, f: float, cx: float, cy: float):
    """H = K [r1 r2 t] with K = diag(f, f, 1) at (cx, cy) -> camera centre in feet."""
    A = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]]) @ H
    s = 1.0 / (0.5 * (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])))
    r1, r2, t = s * A[:, 0], s * A[:, 1], s * A[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    C = -R.T @ t
    return [float(C[0]), float(C[1]), float(C[2])]


def load_rows():
    rows = []
    for p in sorted(FEAT.glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def main() -> int:
    # ---- plane resolution for all 83 clips ---------------------------------
    clips = {}
    for p in sorted(FEAT.glob("*.csv")):
        cid = p.stem
        man_path = REPO / "analyzed-clips" / cid / "manifest.json"
        man = M.read_json(man_path)
        info = M.plane_resolution(man)
        doc = info.get("doc") or {}
        clips[cid] = {
            "requested": info.get("requested_id"),
            "resolved": info.get("setup_id"),
            "source": info.get("source"),
            "doc_size": doc.get("image_size"),
            "extent": doc.get("extent"),
        }

    # ---- per-document audit -----------------------------------------------
    docs = {}
    for name, path in (("camera0_2026-11-20_01-44-19", "planes/camera0_2026-11-20_01-44-19.pool.json"),
                       ("camera1_2026-11-20_01-48-37", "planes/camera1_2026-11-20_01-48-37.pool.json")):
        d = json.loads((REPO / path).read_text(encoding="utf-8"))
        H = np.asarray(d["homography"], float)
        cx, cy = d["lens"]["K"][0][2], d["lens"]["K"][1][2]
        w, h = d["image_size"]
        err, f_best, orth, ratio = best_f(H, cx, cy)
        C = decompose(H, f_best, cx, cy)
        l = horizon(H)
        Cdoc = decompose(H, float(d["lens"]["K"][0][0]), cx, cy)
        px_per_ft = []
        for X in (2.0, 10.0, 18.0):
            p0 = H @ np.array([X, 10.5, 1.0]); p1 = H @ np.array([X + 1.0, 10.5, 1.0])
            p0, p1 = p0[:2] / p0[2], p1[:2] / p1[2]
            px_per_ft.append(float(np.linalg.norm(p1 - p0)))
        docs[name] = {
            "file": path,
            "image_size": [w, h],
            "lens_f_assumed": float(d["lens"]["K"][0][0]),
            "focal_ratio": d["lens"].get("focal_ratio"),
            "lens_source": d["lens"].get("source"),
            "extent": d.get("extent"),
            "marks": [(m["ft"], round(m["x_px"], 1), round(m["y_px"], 1)) for m in d.get("marks", [])],
            "mark_baseline_ft": abs(d["marks"][1]["ft"] - d["marks"][0]["ft"]),
            "mark_baseline_px": round(abs(d["marks"][1]["x_px"] - d["marks"][0]["x_px"]), 1),
            "f_best_px": round(f_best, 1),
            "f_best_ratio": round(f_best / w, 3),
            "orth_residual_at_best": round(orth, 5),
            "len_ratio_residual_at_best": round(ratio, 5),
            "orth_residual_at_assumed_f": round(best_f_at_assumed(H, cx, cy), 5),
            "camera_centre_ft_at_best_f": [round(v, 2) for v in C],
            "camera_height_ft_at_best_f": round(C[2], 2),
            "camera_height_ft_doc_pose": round(Cdoc[2], 2),
            "pose_gate_W3": (d.get("gates") or {}).get("W3"),
            "horizon_py": {str(px): round(py_on(l, px), 1) for px in (0, 240, 480, 720, 959)},
            "px_per_ft_along_at_y10.5": [round(v, 1) for v in px_per_ft],
        }

    # ---- corridor + horizon decomposition ---------------------------------
    rows = load_rows()
    acc = [r for r in rows if r.get("accepted") == "True"]
    out = {"corridor_ft": CORRIDOR, "n_rows": len(rows), "n_accepted": len(acc),
           "clips": clips, "docs": docs, "per_camera": {}, "per_clip": {},
           "examples": [], "classes": {}}

    cls_tot = {"above_horizon": 0, "below_horizon_far": 0, "below_horizon_near": 0,
               "in_pool_width_out_of_x": 0, "in_corridor": 0}
    for cam, tag in (("camera0", "camera0"), ("camera1", "camera1")):
        d = docs.get(f"{cam}_2026-11-20_01-44-19" if cam == "camera0" else f"{cam}_2026-11-20_01-48-37")
        if d is None:
            continue
        doc = json.loads((REPO / d["file"]).read_text(encoding="utf-8"))
        l = horizon(np.asarray(doc["homography"], float))
        sub = [r for r in acc if r.get("camera") == cam]
        xin = yin = above = 0
        xs = []
        absx = []
        for r in sub:
            x, y = num(r["x_ft"]), num(r["y_ft"])
            if x is None:
                continue
            xs.append(x)
            absx.append(abs(x))
            if CORRIDOR[0] <= x <= CORRIDOR[1]:
                xin += 1
            if POOL_Y[0] <= y <= POOL_Y[1]:
                yin += 1
            above += int(num(r["py"]) < py_on(l, num(r["px"])))
        out["per_camera"][cam] = {
            "doc": d["file"],
            "n": len(sub),
            "n_x_in_corridor": xin,
            "n_x_out": len(xs) - xin,
            "frac_out": round((len(xs) - xin) / max(1, len(xs)), 4),
            "n_y_in_pool_width": yin,
            "frac_y_out": round(1 - yin / max(1, len(xs)), 4),
            "n_py_above_horizon": above,
            "frac_py_above_horizon": round(above / max(1, len(xs)), 4),
            "x_p50": round(st.median(xs), 2),
            "x_p95": round(sorted(xs)[int(0.95 * len(xs))], 2),
            "absx_gt_100": sum(1 for a in absx if a > 100),
            "absx_gt_1000": sum(1 for a in absx if a > 1000),
            "x_min": round(min(xs), 1), "x_max": round(max(xs), 1),
            "horizon_py": round(py_on(l, 480), 1),
        }

    # exhaustive classes over the out-of-corridor rows
    for r in acc:
        cam = r.get("camera")
        d = next(v for k, v in docs.items() if k.startswith(cam))
        doc = json.loads((REPO / d["file"]).read_text(encoding="utf-8"))
        l = horizon(np.asarray(doc["homography"], float))
        x, y = num(r["x_ft"]), num(r["y_ft"])
        if x is None:
            cls_tot["above_horizon"] += 1 if num(r["py"]) < py_on(l, num(r["px"])) else 0
            continue
        inx = CORRIDOR[0] <= x <= CORRIDOR[1]
        if num(r["py"]) < py_on(l, num(r["px"])):
            cls_tot["above_horizon"] += 1
        elif y < POOL_Y[0]:
            cls_tot["below_horizon_far"] += 1
        elif y > POOL_Y[1]:
            cls_tot["below_horizon_near"] += 1
        elif not inx:
            cls_tot["in_pool_width_out_of_x"] += 1
        else:
            cls_tot["in_corridor"] += 1
    out["classes"] = cls_tot

    # x-out / x-in cross-tabulated against the same three physical classes
    cross = {"x_out": {"above_horizon": 0, "below_far": 0, "below_near": 0, "in_pool_out_x": 0},
             "x_in": {"above_horizon": 0, "below_far": 0, "below_near": 0, "in_pool_in_x": 0}}
    for r in acc:
        cam = r.get("camera")
        d = next(v for k, v in docs.items() if k.startswith(cam))
        doc = json.loads((REPO / d["file"]).read_text(encoding="utf-8"))
        l = horizon(np.asarray(doc["homography"], float))
        x, y = num(r["x_ft"]), num(r["y_ft"])
        if x is None:
            continue
        side = "x_in" if CORRIDOR[0] <= x <= CORRIDOR[1] else "x_out"
        if num(r["py"]) < py_on(l, num(r["px"])):
            cross[side]["above_horizon"] += 1
        elif y < POOL_Y[0]:
            cross[side]["below_far"] += 1
        elif y > POOL_Y[1]:
            cross[side]["below_near"] += 1
        else:
            cross[side]["in_pool_in_x" if side == "x_in" else "in_pool_out_x"] += 1
    out["cross_tab"] = cross

    # named worked examples (frame-by-frame, with the horizon at each row)
    ex = {}
    for cid, f0, f1 in (("190746_camera1", 75, 82), ("190401_camera0", 5, 12)):
        cam = cid.rsplit("_", 1)[1]
        d = next(v for k, v in docs.items() if k.startswith(cam))
        doc = json.loads((REPO / d["file"]).read_text(encoding="utf-8"))
        l = horizon(np.asarray(doc["homography"], float))
        rs = [r for r in acc if r["clip"] == cid and f0 <= int(r["frame"]) <= f1]
        rs.sort(key=lambda r: int(r["frame"]))
        ex[cid] = [{"frame": int(r["frame"]), "px": round(num(r["px"]), 1), "py": round(num(r["py"]), 1),
                    "py_horizon": round(py_on(l, num(r["px"])), 1),
                    "x_ft": round(num(r["x_ft"]), 2) if num(r["x_ft"]) is not None else None,
                    "y_ft": round(num(r["y_ft"]), 2) if num(r["y_ft"]) is not None else None}
                   for r in rs]
    out["examples"] = ex

    # per-clip table
    per = {}
    for r in acc:
        per.setdefault(r["clip"], []).append(r)
    for cid, rs in sorted(per.items()):
        cam = rs[0]["camera"]
        d = next(v for k, v in docs.items() if k.startswith(cam))
        doc = json.loads((REPO / d["file"]).read_text(encoding="utf-8"))
        l = horizon(np.asarray(doc["homography"], float))
        xs = [num(r["x_ft"]) for r in rs if num(r["x_ft"]) is not None]
        ys = [num(r["y_ft"]) for r in rs if num(r["y_ft"]) is not None]
        out["per_clip"][cid] = {
            "camera": cam, "n": len(rs),
            "n_x_in": sum(1 for x in xs if CORRIDOR[0] <= x <= CORRIDOR[1]),
            "n_y_in": sum(1 for y in ys if POOL_Y[0] <= y <= POOL_Y[1]),
            "x_p50": round(st.median(xs), 1) if xs else None,
            "y_p50": round(st.median(ys), 1) if ys else None,
            "frac_above_horizon": round(sum(1 for r in rs if num(r["py"]) < py_on(l, num(r["px"]))) / len(rs), 3),
        }

    # trajectories that cross the horizon with a smooth image path (sign flips)
    flips = []
    for cid, rs in per.items():
        rs = sorted(rs, key=lambda r: int(r["frame"]))
        for a, b in zip(rs, rs[1:]):
            xa, xb = num(a["x_ft"]), num(b["x_ft"])
            if xa is None or xb is None:
                continue
            dpx = abs(num(b["px"]) - num(a["px"]))
            if xa * xb < 0 and abs(xb - xa) > 5.0 and dpx < 25.0:
                flips.append((cid, int(a["frame"]), int(b["frame"]),
                              round(xa, 1), round(xb, 1), round(num(a["px"]), 0),
                              round(num(b["px"]), 0), round(num(a["py"]), 0), round(num(b["py"]), 0)))
    out["horizon_sign_flips"] = {"n": len(flips), "pairs": flips[:40]}

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    # ---- compact stdout ----------------------------------------------------
    print("clips 83: resolved", sum(1 for c in clips.values() if c["resolved"]),
          "| by manifest id", sum(1 for c in clips.values() if c["source"] == "manifest"),
          "| by camera fallback", sum(1 for c in clips.values() if c["source"] == "camera-auto"))
    for cam, v in out["per_camera"].items():
        print(f"{cam}: n={v['n']} x_in={v['n_x_in_corridor']} out={v['n_x_out']} "
              f"({v['frac_out']:.2%}) | y_in_pool={v['n_y_in_pool_width']} | "
              f"py>horizon={v['n_py_above_horizon']} ({v['frac_py_above_horizon']:.1%}) | "
              f"|x|>100={v['absx_gt_100']} |x|>1000={v['absx_gt_1000']} | x[{v['x_min']},{v['x_max']}]")
    print("classes:", cls_tot, "sum", sum(cls_tot.values()), "accepted", len(acc))
    print("horizon sign flips:", len(flips))
    for f in flips[:6]:
        print("   ", f)
    for k, d in docs.items():
        print(k, "f_assumed", d["lens_f_assumed"], "f_best", d["f_best_px"],
              "orth@assumed", d["orth_residual_at_assumed_f"], "C", d["camera_centre_ft_at_best_f"],
              "horizon@480", d["horizon_py"]["480"], "W3", (d["pose_gate_W3"] or {}).get("detail"))
    return 0


def best_f_at_assumed(H, cx, cy):
    f = 960.0
    A = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]]) @ H
    a1, a2 = A[:, 0], A[:, 1]
    return abs(float((a1 / np.linalg.norm(a1)) @ (a2 / np.linalg.norm(a2))))


if __name__ == "__main__":
    raise SystemExit(main())
