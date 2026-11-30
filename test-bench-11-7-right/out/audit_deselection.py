#!/usr/bin/env python
"""M0 — Deselection audit (ROADMAP-v2 D1).

Tags every deselected detection in analyzed-clips/ with a geometric `phase`
(position vs flight), `region` (dock vs water), and `cause` (noise vs
legitimate), WITHOUT inspecting any frame image. The classifier is deliberately
simple and thresholded so a human can reproduce it from the CSV alone.

Cause taxonomy:
  - null_detection : nose AND tailset keypoints are null (frame excluded but
                     never carried a detection).
  - low_conf       : tailset kp_conf < 0.5 (the effective quality bar; the
                     acceptance gate is 0.3 but everything accepted is ~0.9).
  - detector_noise : isolated / incoherent AND far from any accepted detection
                     or coherent deselected track — a wrong object, handler, or
                     splash box.
  - legit_near_path : too short (< 3 pts) or jittery to form its own coherent
                     run, but within 40 px of the accepted trajectory or a
                     coherent deselected run — a brief correct detection of the
                     dog.
  - legit_stationary : a coherent run (n >= 3, track RMS <= 20 px) with no
                     sustained displacement (x & y span < 20 px) — dog standing
                     still on dock or in water.
  - legit_motion   : a coherent run with sustained motion — dock run-up, the
                     jump, or post-entry swim.

Runs are chained in time (frame gap <= 10) AND space (inter-frame jump <= 40 px)
so a detector switch between two different objects never merges into one run.

phase is frame position vs trajectory.json `airborne_frame_range` [t0, t1]:
  pre_flight (f < t0) / in_flight (t0 <= f <= t1) / post_flight (f > t1) /
  no_flight_run (no accepted flight in the clip).

region: dock (mean_y <= 0.5*H, upper half of frame) vs water (mean_y > 0.5*H).

Output: out/deselected_audit.csv plus a count table printed to stdout.
"""
import csv
import json
import os
from collections import Counter

import numpy as np

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from test_bench.deselection import runs as _runs  # noqa: E402  (M0 logic, single home)

CLIPS_DIR = os.path.join(ROOT, "analyzed-clips")
OUT = os.path.join(ROOT, "out", "deselected_audit.csv")

LOW_CONF = 0.5        # tailset kp_conf below which we flag 'low_conf'
NEAR_PX = 40.0        # px — 'near the dog's path' threshold for isolated points

# The run-chaining/classification constants and functions now live in
# ``test_bench.deselection.runs``; these aliases keep this script's body untouched so the
# CSV stays byte-identical to the M0 artifact (PLAN-autodeselection.md D1 gate).
_kp = lambda rec, key: (rec.get(key) if isinstance(rec.get(key), (list, tuple))
                        and len(rec.get(key)) >= 3 else None)
_track_rms = _runs.track_rms
_group_runs = _runs.group_runs
classify_run = _runs.classify_run


def _nearest_dist(px, py, others):
    if not others:
        return float("inf")
    ox = np.asarray([o[0] for o in others], float)
    oy = np.asarray([o[1] for o in others], float)
    d = np.hypot(ox - px, oy - py)
    return float(d.min())


def main():
    rows = []
    for clip in sorted(os.listdir(CLIPS_DIR)):
        ddir = os.path.join(CLIPS_DIR, clip)
        det_p = os.path.join(ddir, "detections.json")
        traj_p = os.path.join(ddir, "trajectory.json")
        meta_p = os.path.join(ddir, "meta.json")
        if not os.path.exists(det_p):
            continue
        recs = json.load(open(det_p))
        traj = json.load(open(traj_p)) if os.path.exists(traj_p) else {}
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        H = meta.get("height", 600)
        fr = traj.get("airborne_frame_range")
        t0, t1 = (fr[0], fr[1]) if fr else (None, None)
        cam = clip.split("_camera")[1] if "_camera" in clip else ""

        # accepted detections = the dog's reference path
        accepted_pts = []
        des = []
        for r in recs:
            t = _kp(r, "tailset")
            n = _kp(r, "nose")
            if r.get("accepted") and t is not None:
                accepted_pts.append((t[0], t[1]))
            if r.get("deselected"):
                des.append(dict(frame=r["frame"], tx=t, nx=n,
                                tconf=t[2] if t else None,
                                nconf=n[2] if n else None,
                                box=r.get("box_conf")))
        if not des:
            continue
        des.sort(key=lambda d: d["frame"])
        pts = []
        for d in des:
            k = d["tx"] if d["tx"] is not None else d["nx"]
            x, y = (k[0], k[1]) if k is not None else (None, None)
            pts.append((d["frame"], x, y, d["tconf"]))
        runs = _group_runs([p for p in pts if p[1] is not None])
        frame_to_run = {}
        coherent_pts = []   # (x, y) of every point in a coherent run
        for i, run in enumerate(runs):
            coh, _, _, _ = classify_run(run, H)
            for (f, x, y, conf) in run:
                frame_to_run[f] = i
            if coh == "coherent":
                coherent_pts.extend((x, y) for (f, x, y, conf) in run)

        for d in des:
            f = d["frame"]
            t = d["tx"]
            n = d["nx"]
            if t0 is None:
                phase = "no_flight_run"
            elif f < t0:
                phase = "pre_flight"
            elif f <= t1:
                phase = "in_flight"
            else:
                phase = "post_flight"

            if t is None and n is None:
                cause = "null_detection"
                coherence, motion, region, rstat = "na", "na", "na", {}
            elif d["tconf"] is not None and d["tconf"] < LOW_CONF:
                cause = "low_conf"
                coherence, motion, region, rstat = "na", "na", "na", {}
            else:
                k = t if t is not None else n
                px, py = k[0], k[1]
                ri = frame_to_run.get(f)
                if ri is None:
                    coherence, motion, region, rstat = "scattered", "isolated", "na", {}
                else:
                    coherence, motion, region, rstat = classify_run(runs[ri], H)
                if coherence == "coherent":
                    if motion == "stationary":
                        cause = "legit_stationary"
                    else:
                        cause = "legit_motion"
                else:
                    # short / jittery run: legit if near the dog's accepted path
                    # or a coherent deselected run, else noise
                    near = min(_nearest_dist(px, py, accepted_pts),
                               _nearest_dist(px, py, coherent_pts))
                    cause = "legit_near_path" if near <= NEAR_PX else "detector_noise"

            rows.append(dict(
                clip=clip, camera=cam, frame=f,
                tailset_x=round(t[0], 1) if t else "",
                tailset_y=round(t[1], 1) if t else "",
                tailset_kp_conf=round(t[2], 3) if t else "",
                nose_kp_conf=round(n[2], 3) if n else "",
                box_conf=round(d["box"], 3) if d["box"] is not None else "",
                phase=phase, region=region, coherence=coherence, motion=motion,
                run_n=rstat.get("n", ""), run_rms_px=rstat.get("rms_px", ""),
                run_x_span=rstat.get("x_span", ""), run_y_span=rstat.get("y_span", ""),
                cause=cause,
            ))

    cols = ["clip", "camera", "frame", "tailset_x", "tailset_y",
            "tailset_kp_conf", "nose_kp_conf", "box_conf", "phase", "region",
            "coherence", "motion", "run_n", "run_rms_px", "run_x_span",
            "run_y_span", "cause"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    by_cause = Counter(r["cause"] for r in rows)
    by_phase = Counter(r["phase"] for r in rows)
    by_cam = Counter(r["camera"] for r in rows)
    noise = by_cause["detector_noise"] + by_cause["null_detection"] + by_cause["low_conf"]
    legit = n - noise
    print(f"total deselected points: {n}")
    print(f"clips with deselections: {len(set(r['clip'] for r in rows))}")
    print(f"  noise (detector_noise + null + low_conf): {noise}  ({100*noise/n:.0f}%)")
    print(f"  legitimate (near_path + stationary + motion): {legit}  ({100*legit/n:.0f}%)")
    print()
    print("== by cause ==")
    for k, v in by_cause.most_common():
        print(f"  {k:20s} {v:4d}")
    print()
    print("== by phase ==")
    for k in ["pre_flight", "in_flight", "post_flight", "no_flight_run"]:
        if by_phase.get(k):
            print(f"  {k:20s} {by_phase[k]:4d}")
    print()
    print("== by camera ==")
    for k, v in sorted(by_cam.items()):
        print(f"  camera{k or '?'}  {v:4d}")
    print()
    print("== cause x phase ==")
    phases = ["pre_flight", "in_flight", "post_flight", "no_flight_run"]
    causes = sorted(by_cause.keys())
    print("  " + "".join(f"{p:>14s}" for p in phases) + "  total")
    for c in causes:
        line = f"  {c:20s}"
        for p in phases:
            line += f"{sum(1 for r in rows if r['cause']==c and r['phase']==p):>14d}"
        line += f"  {by_cause[c]:>5d}"
        print(line)
    print()
    lm = [r for r in rows if r["cause"] == "legit_motion"]
    print("== legit_motion by region ==", dict(Counter(r["region"] for r in lm)))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
