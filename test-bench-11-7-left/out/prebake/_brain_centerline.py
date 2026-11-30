"""Desk-only probe: how sensitive is the reported jump distance to the pool
centerline assumption in ``arc_2d_centerline``?

Reads (no writes outside out/prebake):
  * ``out/prebake/copies/*/results/*.json`` — per-cell ``distance_in`` + fit ``coeffs``
  * ``planes/camera{0,1}_*.pool.json`` — the world<-pixel homography
  * ``out/prebake/ab/e5_ctl.csv`` — cell universe (window=all)

Method: rebuild the centerline crossing in UNDISTORTED pixel space (the parabola
coeffs are in raw space; distortion is a low-order correction and is reported as
a reproduction residual, so it cannot be silently absorbed), then repeat it with
the assumed landing line moved to Y = 10.5 +/- 3 ft.  The spread of the reported
distance over that band is the sensitivity of the score to the assumption.

Writes: out/prebake/_brain_centerline.json
"""
import glob
import json
import math
import os

ROOT = r"C:/Users/harri/Documents/GitHub/Dog-Diving-Scoring/test-bench-11-7"
OUT = os.path.join(ROOT, "out/prebake/_brain_centerline.json")
SPLASH_MARGIN_FT = 5.0

res = json.load(open(glob.glob(os.path.join(ROOT, "out/prebake/copies/*/results/*.json"))[0]))
plane_of = {c: p["plane_setup_id"] for c, p in res["provenance"].items()}
planes = {}
for f in glob.glob(os.path.join(ROOT, "planes/*.pool.json")):
    d = json.load(open(f))
    planes[d["setup_id"]] = d


def world_to_px(H, X, Y):
    den = H[2][0] * X + H[2][1] * Y + H[2][2]
    u = (H[0][0] * X + H[0][1] * Y + H[0][2]) / den
    v = (H[1][0] * X + H[1][1] * Y + H[1][2]) / den
    return u, v


def roots(a, b, c):
    if abs(a) < 1e-12:
        return [] if abs(b) < 1e-12 else [-c / b]
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    s = math.sqrt(disc)
    return [(-b + s) / (2 * a), (-b - s) / (2 * a)]


def crossing_x_ft(plane, coeffs, yc):
    """World X (ft) where the fitted parabola crosses world Y = yc."""
    H = plane["homography"]
    # the centerline's image: two world points on it -> pixel points -> line
    (u0, v0), (u1, v1) = world_to_px(H, 0.0, yc), world_to_px(H, 35.0, yc)
    m = (v1 - v0) / (u1 - u0)
    k = v0 - m * u0
    a, b, c = coeffs["a"], coeffs["b"], coeffs["c"]
    cand = roots(a, b - m, c - k)
    best = None
    for x in cand:
        wx, _ = px_to_world(H, x, a * x * x + b * x + c)
        if wx is None:
            continue
        if wx < -1.0 or wx > 35.0 + SPLASH_MARGIN_FT:
            continue
        if best is None or wx > best:
            best = wx
    return best


def px_to_world(H, u, v):
    # invert the 3x3 (numpy-free, 3x3 adjugate)
    a, b, c = H[0]
    d, e, f = H[1]
    g, h, i = H[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None, None
    inv = [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
           [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
           [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]
    den = inv[2][0] * u + inv[2][1] * v + inv[2][2]
    return ((inv[0][0] * u + inv[0][1] * v + inv[0][2]) / den,
            (inv[1][0] * u + inv[1][1] * v + inv[1][2]) / den)


cells = []
for row in res["rows"]:
    cid = row["clip_id"]
    plane = planes.get(plane_of.get(cid))
    if plane is None:
        continue
    yc = (plane["extent"]["y_min"] + plane["extent"]["y_max"]) / 2.0
    # window = 'all' only (the policy-free rung)
    run = [r for r in row["runs"] if str(r["n_points"]) == "all"]
    if not run:
        continue
    run = run[0]
    s = run["score"]
    if s["status"] != "ok" or "a" not in (s.get("fit") or {}).get("coeffs", {}):
        continue
    cfs = s["fit"]["coeffs"]
    rec = dict(clip=cid, cam="camera" + cid.split("_camera")[1], yc=yc,
               stored_in=s["distance_in"], gt=row["gt"]["gt_in"], judge=row["gt"]["judge_in"])
    x05 = crossing_x_ft(plane, cfs, yc)
    rec["repro_in"] = None if x05 is None else x05 * 12.0
    for dy, tag in ((-3.0, "m3"), (3.0, "p3"), (-6.0, "m6"), (6.0, "p6")):
        x = crossing_x_ft(plane, cfs, yc + dy)
        rec[tag + "_in"] = None if x is None else x * 12.0
    cells.append(rec)

json.dump(cells, open(OUT, "w"), indent=1)
print("cells:", len(cells), "->", OUT)
