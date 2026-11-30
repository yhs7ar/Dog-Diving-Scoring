"""Diagnostic: show WHY "outside the accepted fit's x-span" is a problem.

For each selected clip the figure has two panels:

  A  a real video frame with the accepted points, the fitted parabola drawn SOLID only
     over the x-span the fit was actually computed on, and DASHED where it would be
     extrapolation; every raw-only detection (conf 0.03 re-detect) is drawn green when
     it is inside that span and red when it is outside.  Ringed = still recoverable by
     the time-domain bracket rule (C1), i.e. it sits between two accepted frames.
  B  the same points in image space with the span band shaded, so the 71% that live
     outside it are visible as a region where the parabola is not evidence.

Read-only with respect to the repo: writes only under out/prebake_probe/xspan/.

Run:  ../test-bench/.venv/Scripts/python.exe out/prebake_probe_xspan.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from test_bench import manifest as M  # noqa: E402

RAW = Path(os.environ.get(
    "RAW_DIR",
    r"G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging/out"))
ROOT = REPO / "analyzed-clips"
OUT = REPO / "out" / "prebake_probe" / "xspan"
N_CLIPS = 5
BRACKET_GAP = 8          # frames, the C1 bracket window the plan keeps
NICE = dict(blue="#1f77b4", green="#2ca02c", red="#d62728", grey="#888888", cyan="#17becf")


def _fit(pts):
    """Unweighted y(x) parabola through the accepted points (the probe's stand-in for
    dog_diving's fit_centerline; same domain, so the span argument is identical)."""
    if len(pts) < 4:
        return None
    x = np.array([p[1] for p in pts], float)
    y = np.array([p[2] for p in pts], float)
    if x.max() - x.min() < 30.0:
        return None
    c = np.polyfit(x, y, 2)
    rms = float(np.sqrt(np.mean((np.polyval(c, x) - y) ** 2)))
    return c, rms, float(x.min()), float(x.max())


def _bracketed(fs, f):
    i = int(np.searchsorted(fs, f))
    return 0 < i < len(fs) and (fs[i] - fs[i - 1]) <= BRACKET_GAP


def _pool_polygon(plane, w, h):
    """Pool rectangle in pixels from the plane doc's extent (world -> pixel)."""
    try:
        H = np.asarray(plane["homography"], float).reshape(3, 3)
        ext = plane.get("extent") or {}
        y0, y1 = float(ext["y_min"]), float(ext["y_max"])
        x1 = float(ext.get("x_max") or (plane.get("plane") or {}).get("length_ft") or 0.0)
        if not x1:
            return None
        Hi = np.linalg.inv(H)
        world = [(0.0, y0), (x1, y0), (x1, y1), (0.0, y1)]
        px = []
        for X, Y in world:
            v = Hi @ np.array([X, Y, 1.0])
            px.append((v[0] / v[2], v[1] / v[2]))
        if not all(np.isfinite(v) for p in px for v in p):
            return None
        if max(abs(p[0]) for p in px) > 8 * w or max(abs(p[1]) for p in px) > 8 * h:
            return None
        return px
    except Exception:
        return None


def _frame(video, idx):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    idx = max(0, int(idx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load(cid):
    cdir = ROOT / cid
    rp = RAW / f"{cid}.raw.json"
    if not (rp.is_file() and (cdir / "detections.json").is_file()):
        return None
    man = M.read_manifest(cdir)
    old = M.read_json(cdir / "detections.json")
    raw = json.loads(rp.read_text(encoding="utf-8"))
    acc = sorted([(r["frame"], r["tailset"][0], r["tailset"][1])
                  for r in old if r.get("accepted") and r.get("tailset")])
    fit = _fit(acc)
    if fit is None:
        return None
    coeffs, rms, x0, x1 = fit
    have = {r["frame"] for r in old if r.get("tailset")}
    human = {r["frame"] for r in old if r.get("deselected")}
    new = [(r["frame"], r["tailset"][0], r["tailset"][1])
           for r in raw["records"]
           if r.get("tailset") and r["frame"] not in have and r["frame"] not in human]
    new.sort()
    fs = [p[0] for p in acc]
    inside = [p for p in new if x0 <= p[1] <= x1]
    outside = [p for p in new if not (x0 <= p[1] <= x1)]
    bracketed = [p for p in new if _bracketed(fs, p[0])]
    brk_out = [p for p in bracketed if not (x0 <= p[1] <= x1)]
    # what the two keep gates would admit, so the figure shows the trade directly
    keep1, keep2 = [], []
    for f, px, py in new:
        i = int(np.searchsorted(fs, f))
        if 0 < i < len(fs) and (fs[i] - fs[i - 1]) <= BRACKET_GAP:
            wgt = (f - fs[i - 1]) / (fs[i] - fs[i - 1])
            ix = acc[i - 1][1] + wgt * (acc[i][1] - acc[i - 1][1])
            iy = acc[i - 1][2] + wgt * (acc[i][2] - acc[i - 1][2])
            if float(np.hypot(px - ix, py - iy)) <= 20.0:
                keep1.append((f, px, py))
        if x0 <= px <= x1 and abs(float(np.polyval(coeffs, px)) - py) <= 20.0:
            keep2.append((f, px, py))
    return {"cid": cid, "man": man, "plane": M.clip_plane(man), "acc": acc, "new": new,
            "coeffs": coeffs, "rms": rms, "x0": x0, "x1": x1,
            "inside": inside, "outside": outside, "bracketed": bracketed,
            "brk_out": brk_out, "keep1": keep1, "keep2": keep2,
            "desel": [(r["frame"], r["tailset"][0], r["tailset"][1])
                      for r in old if r.get("deselected") and r.get("tailset")]}


def _agg(pts, tol=4):
    """Collapse points that land on the same spot; returns [(x, y, n)].

    Needed because the junk this figure is about is *stacked*: in one clip 45 of 59
    out-of-span rows are the identical position repeated frame after frame.  Drawing 45
    copies of one dot would hide the very thing being shown.
    """
    bins = {}
    for f, x, y in pts:
        k = (int(round(x / tol)), int(round(y / tol)))
        bins.setdefault(k, []).append((x, y))
    return [(sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v), len(v))
            for v in bins.values()]


def _scatter(ax, pts, color, label, marker="s", size=42, z=6, faceonly=True):
    agg = _agg(pts)
    ax.scatter([a[0] for a in agg], [a[1] for a in agg],
               s=[size * (1.0 if a[2] == 1 else min(4.0, 1.0 + 0.55 * a[2])) for a in agg],
               c=color, marker=marker, edgecolors="white", linewidths=0.9, zorder=z, label=label)
    for a in agg:
        if a[2] >= 3:
            ax.annotate(f"×{a[2]}", xy=(a[0], a[1]), xytext=(5, -5), textcoords="offset points",
                        fontsize=8.5, fontweight="bold", color=color, zorder=z + 1,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))


def draw(c, path):
    w = int(c["man"]["meta"]["width"]); h = int(c["man"]["meta"]["height"])
    img = _frame(M.clip_video_path(c["man"]), min(c["acc"], key=lambda p: p[2])[0])
    if img is None:
        img = np.full((h, w, 3), 245, np.uint8)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(21, 7.4), dpi=110)
    fig.patch.set_facecolor("white")

    for ax in (axA, axB):
        ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
    axA.imshow(img); axA.set_title(f"A — frame {min(c['acc'], key=lambda p: p[2])[0]}: "
                                  f"solid = fitted domain, dashed = extrapolation", fontsize=11)
    axB.set_facecolor("#f7f7f7")
    axB.set_title("B — same points, span band shaded", fontsize=11)
    axB.set_xlabel("x (px)"); axB.set_ylabel("y (px)")

    poly = _pool_polygon(c["plane"], w, h)
    if poly:
        for ax, alpha in ((axA, 0.55), (axB, 0.9)):
            ax.add_patch(MplPolygon(poly, closed=True, fill=False, ec=NICE["cyan"],
                                    lw=1.2, ls="--", alpha=alpha))
        axA.annotate("pool rectangle (plane doc extent)", xy=poly[0], xytext=(poly[0][0] + 6, poly[0][1] - 8),
                     fontsize=8, color=NICE["cyan"])

    xs = np.linspace(0, w, 400)
    ys = np.polyval(c["coeffs"], xs)
    inb = (xs >= c["x0"]) & (xs <= c["x1"])
    for ax in (axA, axB):
        ax.plot(xs[inb], ys[inb], color="k", lw=2.4, solid_capstyle="round", zorder=4,
                label=f"fit (domain {c['x0']:.0f}–{c['x1']:.0f} px)")
        ax.plot(xs[~inb], ys[~inb], color="k", lw=1.3, ls=(0, (6, 5)), alpha=0.55, zorder=3,
                label="same parabola extrapolated (not evidence)")
        ax.axvspan(c["x0"], c["x1"], color="k", alpha=0.055, zorder=1)

    for ax in (axA, axB):
        ax.scatter([p[1] for p in c["acc"]], [p[2] for p in c["acc"]], s=46, c=NICE["blue"],
                   edgecolors="white", linewidths=1.1, zorder=6, label=f"accepted ({len(c['acc'])})")
        if c["inside"]:
            _scatter(ax, c["inside"], NICE["green"],
                     f"new, in-span → residual measurable ({len(c['inside'])})")
        if c["outside"]:
            _scatter(ax, c["outside"], NICE["red"],
                     f"new, out-of-span → no evidence ({len(c['outside'])})", z=6)
        if c["bracketed"]:
            ax.scatter([p[1] for p in c["bracketed"]], [p[2] for p in c["bracketed"]], s=150,
                       facecolors="none", edgecolors=NICE["blue"], linewidths=1.4, zorder=7,
                       label=f"time-bracketed by accepted frames (C1 can judge) ({len(c['bracketed'])})")
        if c["desel"]:
            ax.scatter([p[1] for p in c["desel"]], [p[2] for p in c["desel"]], s=26, c="#bbb",
                       marker="x", zorder=5, label=f"manual deselection ({len(c['desel'])})")

    # residual bars only where the fit is defined
    for p in c["inside"]:
        axB.plot([p[1], p[1]], [p[2], np.polyval(c["coeffs"], p[1])], color=NICE["green"],
                 lw=0.8, alpha=0.7, zorder=5)

    n_out = len(c["outside"]); n_all = len(c["new"]) or 1
    axB.annotate(f"{n_out}/{n_all} new points ({100 * n_out / n_all:.0f}%) sit outside the span\n"
                 f"— a residual there is extrapolation, not a measurement.\n"
                 f"C1 (time bracket, 20 px) would keep {len(c['keep1'])} of {n_all};\n"
                 f"C2 (in-span arc, 20 px) would keep {len(c['keep2'])} — but also passes\n"
                 f"19% of the technician's deselections corpus-wide.",
                 xy=(0.02, 0.04), xycoords="axes fraction", fontsize=9.5,
                 bbox=dict(fc="white", ec="#999", alpha=0.95, boxstyle="round,pad=0.45"))
    hA, lA = axA.get_legend_handles_labels()
    axA.legend(hA, lA, loc="lower left", fontsize=7.4, framealpha=0.92)
    cam = c["cid"].rsplit("_", 1)[-1]
    fig.suptitle(f"{c['cid']}  ·  {cam}  ·  fit RMS {c['rms']:.1f} px  ·  "
                 f"span width {c['x1'] - c['x0']:.0f} px  ·  new detections {n_all}",
                 fontsize=13, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def pick(rows):
    """Deterministic, no clip_id literals: require a visible contrast, then spread the
    choice across jump timestamps and cameras, filling from the remaining pool as needed."""
    ok = [r for r in rows if r["inside"] and len(r["outside"]) >= 5
          and len(r["acc"]) >= 4 and r["rms"] < 30]
    ok.sort(key=lambda r: (r["cid"].rsplit("_", 1)[0], r["cid"]))
    chosen, seen_ts = [], set()
    for want_cam1 in (True, False, True, False, True):
        for r in ok:
            ts, cam = r["cid"].rsplit("_", 1)
            if ts in seen_ts or r in chosen:
                continue
            if (cam == "camera1") != want_cam1:
                continue
            chosen.append(r); seen_ts.add(ts)
            break
    for r in ok:                      # fallback: distinct jumps, any camera
        if len(chosen) >= N_CLIPS:
            break
        ts = r["cid"].rsplit("_", 1)[0]
        if r not in chosen and ts not in seen_ts:
            chosen.append(r); seen_ts.add(ts)
    for r in ok:                      # last resort: any remaining qualifying clip
        if len(chosen) >= N_CLIPS:
            break
        if r not in chosen:
            chosen.append(r)
    return chosen[:N_CLIPS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    suite = json.loads((REPO / "out" / "suite_traj_1_2.json").read_text())["clips"]
    rows = [r for r in (load(cid) for cid in suite) if r]
    print(f"clips with raw+fit: {len(rows)}")
    chosen = pick(rows)
    files = []
    for c in chosen:
        p = OUT / f"{c['cid']}.xspan.png"
        draw(c, p)
        files.append(p)
        print(f"  {c['cid']}: accepted {len(c['acc'])}  new {len(c['new'])}  "
              f"in-span {len(c['inside'])}  out-of-span {len(c['outside'])}  "
              f"bracketed-out {len(c['brk_out'])}  rms {c['rms']:.1f}")

    with open(OUT / "xspan_summary.csv", "w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow(["clip", "camera", "n_accepted", "fit_rms_px", "span_px", "n_new",
                      "n_in_span", "n_out_of_span", "pct_out_of_span",
                      "n_bracketed", "n_bracketed_out_of_span",
                      "n_keep_c1", "n_keep_c2", "n_manual_deselected"])
        for c in chosen:
            n = len(c["new"]) or 1
            wtr.writerow([c["cid"], c["cid"].rsplit("_", 1)[-1], len(c["acc"]), round(c["rms"], 2),
                          round(c["x1"] - c["x0"], 1), len(c["new"]), len(c["inside"]),
                          len(c["outside"]), round(100 * len(c["outside"]) / n, 1),
                          len(c["bracketed"]), len(c["brk_out"]),
                          len(c["keep1"]), len(c["keep2"]), len(c["desel"])])

    # contact sheet
    ims = [plt.imread(p) for p in files]
    if ims:
        ims = [(im[..., :3] * 255).astype(np.uint8) if im.dtype != np.uint8 else im[..., :3]
               for im in ims]
        hh = max(i.shape[0] for i in ims); ww = max(i.shape[1] for i in ims)
        sheet = np.full((hh * len(ims) + 10 * (len(ims) - 1), ww, 3), 255, np.uint8)
        y = 0
        for im in ims:
            sheet[y:y + im.shape[0], :im.shape[1]] = im; y += im.shape[0] + 10
        plt.imsave(OUT / "xspan_contact_sheet.png", sheet)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
