"""E2 — robust image-space trajectory model + R1/R2 statistics (no rule writes).

Read-only over out/prebake/features/*.csv and out/deselected_audit.csv.
Writes only out/prebake/E2_model.md + out/prebake/E2_metrics.json.

Model (per clip, image frame, px, time in frames @30 fps):
    px(t) = x0 + vx * t                       (constant horizontal image velocity)
    py(t) = y0 + vy * t + 0.5 * a * t^2       (image projection of ballistic y,
                                               small-angle / short flight approx)
RANSAC: minimal sample = 3 distinct-frame rows, inlier = |rx| <= 12 px AND
|ry| <= 12 px, 600 iterations, seed = crc32(clip), then 2 LS refits on inliers.
Apex t* = -vy/a  (a > 0 in image coords: y decreases then increases).

Rules are evaluated on every consecutive PAIR of rows in the clip (all 1999 rows,
accepted and deselected alike), normalised to px per frame (dt in frames).

R1  (forward-only):  step i fires if
        sign(v_i) != sign(clip trend)  AND  |v_i| > T      (T = 15 px/frame)
    clip trend = sign(median v over ACCEPTED steps of the clip). Declared primary.
R1w (sensitivity):   same but v_i replaced by v_i - median(v over 5-step window,
    the row's own step excluded); magnitude test also > T.
R1m (sensitivity):   |px_i - model px(t_i)| > T  (model residual, not pair-based).

R2  (downward-only): step i fires if
        t_mid <  t_apex and vy_i > +Ty     (rises/falls the wrong way before apex)
        t_mid >= t_apex and vy_i < -Ty     (climbs after apex instead of descending)
    Ty = 10 px/frame.
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import math
import os
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRE = os.path.join(ROOT, "out", "prebake")
FEAT = os.path.join(PRE, "features")
AUDIT = os.path.join(ROOT, "out", "deselected_audit.csv")

TOL_PX = 12.0
ITERS = 600
T_R1 = 15.0
T_Y = 10.0


# ---------------------------------------------------------------- loading
def load_rows():
    rows = []
    for p in sorted(glob.glob(os.path.join(FEAT, "*.csv"))):
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append(dict(
                    clip=r["clip"], camera=r["camera"], frame=int(r["frame"]),
                    source=r["source"], px=float(r["px"]), py=float(r["py"]),
                    accepted=r["accepted"] == "True",
                    deselected=r["deselected"] == "True",
                    region=r["region"], phase=r["phase"],
                    run_motion=r["run_motion"],
                ))
    return rows


def load_cause():
    out = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[(r["clip"], int(r["frame"]))] = r["cause"]
    return out


# ---------------------------------------------------------------- RANSAC
def _ls_x(t, px):
    A = np.column_stack([np.ones_like(t), t])
    coef, *_ = np.linalg.lstsq(A, px, rcond=None)
    return coef


def _ls_y(t, py):
    if len(t) >= 3 and np.ptp(t) > 0 and len(set(np.round(t, 6))) >= 3:
        A = np.column_stack([np.ones_like(t), t, 0.5 * t * t])
        coef, *_ = np.linalg.lstsq(A, py, rcond=None)
        return coef
    A = np.column_stack([np.ones_like(t), t])
    coef, *_ = np.linalg.lstsq(A, py, rcond=None)
    return np.array([coef[0], coef[1], 0.0])


def predict(coef_x, coef_y, t):
    xh = coef_x[0] + coef_x[1] * t
    yh = coef_y[0] + coef_y[1] * t + 0.5 * coef_y[2] * t * t
    return xh, yh


def fit_clip(t, px, py, clip):
    n = len(t)
    if n < 4:
        cx, cy = _ls_x(t, px), _ls_y(t, py)
        xh, yh = predict(cx, cy, t)
        return dict(cx=cx, cy=cy, inl=np.ones(n, bool), method="ls_all",
                    rms_x=float(np.sqrt(np.mean((px - xh) ** 2))),
                    rms_y=float(np.sqrt(np.mean((py - yh) ** 2))))
    rng = np.random.default_rng(zlib.crc32(clip.encode()))
    best = None
    best_key = (-1, 1e18)
    for _ in range(ITERS):
        idx = rng.choice(n, size=3, replace=False)
        tt, xx, yy = t[idx], px[idx], py[idx]
        if len(set(tt)) < 3:
            continue
        try:
            cx, cy = _ls_x(tt, xx), _ls_y(tt, yy)
        except np.linalg.LinAlgError:
            continue
        xh, yh = predict(cx, cy, t)
        rx, ry = np.abs(px - xh), np.abs(py - yh)
        inl = (rx <= TOL_PX) & (ry <= TOL_PX)
        k = int(inl.sum())
        rms = float(np.sqrt(np.mean(rx[inl] ** 2 + ry[inl] ** 2))) if k else 1e18
        if (k, -rms) > best_key:
            best_key = (k, -rms)
            best = inl
    if best is None:
        best = np.ones(n, bool)
    inl = best
    method = "ransac"
    for _ in range(2):
        if inl.sum() < 4:
            break
        cx, cy = _ls_x(t[inl], px[inl]), _ls_y(t[inl], py[inl])
        xh, yh = predict(cx, cy, t)
        rx, ry = np.abs(px - xh), np.abs(py - yh)
        inl2 = (rx <= TOL_PX) & (ry <= TOL_PX)
        if inl2.sum() < 4:
            break
        inl = inl2
    cx, cy = _ls_x(t[inl], px[inl]), _ls_y(t[inl], py[inl])
    xh, yh = predict(cx, cy, t)
    return dict(cx=cx, cy=cy, inl=inl, method=method,
                rms_x=float(np.sqrt(np.mean((px[inl] - xh[inl]) ** 2))),
                rms_y=float(np.sqrt(np.mean((py[inl] - yh[inl]) ** 2))))


def apex_t(coef_y, t, py):
    a = coef_y[2]
    if a > 1e-9:
        return float(-coef_y[1] / a), "quadratic"
    return float(t[int(np.argmin(py))]), "argmin_fallback"


# ---------------------------------------------------------------- main
def _jsonable(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o).__name__)


def main():
    rows = load_rows()
    cause = load_cause()
    by_clip = collections.defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r)

    clips = {}
    per_row = {}          # (clip, frame) -> dict of rule flags
    pairs = []
    dir_disagree = 0
    dir_votes = collections.Counter()

    for clip, rs in sorted(by_clip.items()):
        rs.sort(key=lambda r: r["frame"])
        f0 = rs[0]["frame"]
        t = np.array([r["frame"] - f0 for r in rs], float)
        px = np.array([r["px"] for r in rs])
        py = np.array([r["py"] for r in rs])
        fit = fit_clip(t, px, py, clip)
        cx, cy = fit["cx"], fit["cy"]
        xh, yh = predict(cx, cy, t)
        ta, apex_method = apex_t(cy, t, py)

        # clip trend from ACCEPTED steps only
        acc = np.array([r["accepted"] for r in rs])
        dt = np.diff(t)
        vx = np.diff(px) / dt
        vy = np.diff(py) / dt
        accstep = acc[1:] & acc[:-1] & (dt > 0)
        trend = float(np.median(vx[accstep])) if accstep.any() else float(np.median(vx))
        sgn = 1.0 if trend >= 0 else -1.0
        dir_votes["right" if sgn > 0 else "left"] += 1
        # anchor: 82/83 move right->left
        if sgn > 0:
            dir_disagree += 1

        # windowed median velocity (5 steps, own step excluded)
        vw = np.full(len(vx), np.nan)
        for i in range(len(vx)):
            lo, hi = max(0, i - 2), min(len(vx) - 1, i + 2)
            others = [vx[j] for j in range(lo, hi + 1) if j != i]
            vw[i] = float(np.median(others)) if others else trend

        clips[clip] = dict(camera=rs[0]["camera"], n=len(rs), n_acc=int(acc.sum()),
                           trend_px_per_frame=round(trend, 3),
                           dir=("right" if sgn > 0 else "left"),
                           apex_t=round(ta, 2), apex_method=apex_method,
                           a_px=round(float(cy[2]), 5), vy0=round(float(cy[1]), 3),
                           n_inliers=int(fit["inl"].sum()), method=fit["method"],
                           rms_x=round(fit["rms_x"], 3), rms_y=round(fit["rms_y"], 3),
                           rms_model=round(float(np.sqrt(np.mean((px - xh) ** 2
                                                                + (py - yh) ** 2))), 3),
                           median_step_dt=float(np.median(dt)) if len(dt) else 0.0)

        # per-row model residual (R1m); rows carry the step INTO them for R1/R1w
        for i, r in enumerate(rs):
            key = (r["clip"], r["frame"])
            per_row.setdefault(key, {})
            per_row[key]["res_px"] = float(math.hypot(px[i] - xh[i], py[i] - yh[i]))

        for i in range(len(vx)):
            mid = (t[i] + t[i + 1]) / 2.0
            vi, vyi = float(vx[i]), float(vy[i])
            r1 = (np.sign(vi) != sgn) and (abs(vi) > T_R1)
            dev = vi - vw[i]
            r1w = (np.sign(dev) != sgn) and (abs(dev) > T_R1)
            if mid < ta:
                r2 = vyi > T_Y
                r2_side = "pre_apex_rising"
            else:
                r2 = vyi < -T_Y
                r2_side = "post_apex_descending"
            pairs.append(dict(clip=clip, f0=int(rs[i]["frame"]), f1=int(rs[i + 1]["frame"]),
                              dt=float(dt[i]), vx=vi, vy=vyi, trend=trend,
                              acc0=bool(acc[i]), acc1=bool(acc[i + 1]),
                              r1=bool(r1), r1w=bool(r1w), r2=bool(r2), r2_side=r2_side))

    # map each row to the step arriving at it (for per-class firing)
    step_into = {(p["clip"], p["f1"]): p for p in pairs}

    def flags(r):
        p = step_into.get((r["clip"], r["frame"]))
        m = per_row[(r["clip"], r["frame"])].get("res_px", float("nan"))
        return dict(r1=p["r1"] if p else False, r1w=p["r1w"] if p else False,
                    r2=p["r2"] if p else False, res=m, vx=p["vx"] if p else float("nan"),
                    vy=p["vy"] if p else float("nan"))

    F = {(r["clip"], r["frame"]): flags(r) for r in rows}

    # -------------------------------------------------- per-class table
    def bucket(pred):
        sel = [r for r in rows if pred(r)]
        n = len(sel)
        f = [F[(r["clip"], r["frame"])] for r in sel]
        res = [x["res"] for x in f if not math.isnan(x["res"])]
        return dict(n=n,
                    r1=sum(1 for x in f if x["r1"]),
                    r1w=sum(1 for x in f if x["r1w"]),
                    r2=sum(1 for x in f if x["r2"]),
                    either=sum(1 for x in f if x["r1"] or x["r2"]),
                    med_res_px=round(float(np.median(res)), 1) if res else None,
                    p95_res_px=round(float(np.percentile(res, 95)), 1) if res else None,
                    frac_res_gt20=round(sum(1 for v in res if v > 20) / len(res), 3) if res else None)

    table = {}
    # must-not-remove class measured FIRST: accepted run-up (phase=pre)
    for ph in ("pre", "in", "post", "no_ref"):
        table[f"accepted::{ph}"] = bucket(lambda r, ph=ph: r["accepted"] and r["phase"] == ph)
    for m in ("stationary", "descending", "horizontal", "slow"):
        table[f"accepted::run_motion={m}"] = bucket(
            lambda r, m=m: r["accepted"] and r["run_motion"] == m)
    table["accepted::ALL"] = bucket(lambda r: r["accepted"])

    for c in ("legit_stationary", "legit_motion", "detector_noise",
              "legit_near_path", "null_detection"):
        table[f"des::{c}"] = bucket(lambda r, c=c: r["deselected"] and cause.get(
            (r["clip"], r["frame"])) == c)
    for ph in ("pre", "in", "post", "no_ref"):
        table[f"des::phase={ph}"] = bucket(
            lambda r, ph=ph: r["deselected"] and r["phase"] == ph)
    table["des::ALL"] = bucket(lambda r: r["deselected"])

    # deselected x mechanical cause x image region
    des_by_cause_region = collections.Counter()
    for r in rows:
        if r["deselected"]:
            c = cause.get((r["clip"], r["frame"]), "unlabelled")
            des_by_cause_region[(c, r["region"])] += 1

    # -------------------------------------------------- run-level (R1 on runs)
    # The operator's sentence is about the dog's PATH reversing and then going
    # forward again -> a contiguous stretch, not a single pair (skill trap:
    # "a pair test is not a trend test"). Chain same-flag rows with the M0
    # convention (frame gap <= 10, inter-row jump <= 40 px).
    runs_out = []
    for clip, rs in sorted(by_clip.items()):
        trend = clips[clip]["trend_px_per_frame"]
        s = 1.0 if trend >= 0 else -1.0
        cur = []
        for r in rs:
            if cur and r["accepted"] == cur[-1]["accepted"] \
                    and r["frame"] - cur[-1]["frame"] <= 10 \
                    and math.hypot(r["px"] - cur[-1]["px"], r["py"] - cur[-1]["py"]) <= 40:
                cur.append(r)
            else:
                if cur:
                    runs_out.append((clip, s, cur))
                cur = [r]
        if cur:
            runs_out.append((clip, s, cur))

    def run_row(clip, s, cur):
        f0, f1 = cur[0]["frame"], cur[-1]["frame"]
        dx = cur[-1]["px"] - cur[0]["px"]
        dy = cur[-1]["py"] - cur[0]["py"]
        dur = max(1, f1 - f0)
        return dict(clip=clip, n=len(cur), f0=f0, f1=f1, dur=dur,
                    accepted=cur[0]["accepted"],
                    dx=dx, dy=dy,
                    vx=dx / dur, vy=dy / dur,
                    span_px=float(math.hypot(dx, dy)),
                    backward=bool(np.sign(dx) != s and abs(dx / dur) > T_R1))

    rrows = [run_row(*a) for a in runs_out]
    run_stats = {}
    for label, pred in (("accepted_runs", lambda r: r["accepted"]),
                        ("deselected_runs", lambda r: not r["accepted"])):
        sel = [r for r in rrows if pred(r)]
        for min_n in (1, 2, 3):
            s2 = [r for r in sel if r["n"] >= min_n]
            b = [r for r in s2 if r["backward"]]
            run_stats[f"{label}_n>={min_n}"] = dict(
                n=len(s2), backward=len(b),
                rate=round(len(b) / len(s2), 4) if s2 else None,
                median_span_px=round(float(np.median([r["span_px"] for r in s2])), 1) if s2 else None)
    # bracketing: deselected run with accepted rows on BOTH sides in the clip
    bracketed = 0
    des_runs = [r for r in rrows if not r["accepted"]]
    for r in des_runs:
        rs = by_clip[r["clip"]]
        before = any(x["accepted"] and x["frame"] < r["f0"] for x in rs)
        after = any(x["accepted"] and x["frame"] > r["f1"] for x in rs)
        r["bracketed"] = before and after
        bracketed += bool(r["bracketed"])

    # -------------------------------------------------- threshold sweep
    sweep = []
    for T in (5, 10, 15, 20, 30, 45, 60, 120, 250):
        accp = accall = desp = desall = 0
        for p in pairs:
            vi = p["vx"]
            s = 1.0 if p["trend"] >= 0 else -1.0
            fire = (np.sign(vi) != s) and (abs(vi) > T)
            # row-level attribution: the arriving row
            key_to = (p["clip"], p["f1"])
            arr_des = not p["acc1"]
            arr_pre = p["acc1"]
            if arr_pre:
                accall += 1
                accp += fire
            if arr_des:
                desall += 1
                desp += fire
        sweep.append(dict(T_px_per_frame=T, fires_on_accepted=accp, of_accepted=accall,
                          fires_on_deselected=desp, of_deselected=desall,
                          rate_accepted=round(accp / accall, 4) if accall else None,
                          rate_deselected=round(desp / desall, 4) if desall else None))

    # -------------------------------------------------- pair-reversal sanity
    n_pairs = len(pairs)
    rev_pairs = sum(1 for p in pairs if (np.sign(p["vx"]) != (1.0 if p["trend"] >= 0 else -1.0)))
    rev_big = sum(1 for p in pairs if (np.sign(p["vx"]) != (1.0 if p["trend"] >= 0 else -1.0))
                  and abs(p["vx"]) > T_R1)
    acc_rev_big = sum(1 for p in pairs if p["acc0"] and p["acc1"]
                      and (np.sign(p["vx"]) != (1.0 if p["trend"] >= 0 else -1.0))
                      and abs(p["vx"]) > T_R1)
    acc_pairs = sum(1 for p in pairs if p["acc0"] and p["acc1"])
    dt_gt1 = sum(1 for p in pairs if p["dt"] > 1)

    # speed percentiles (px/frame) by class
    def pct(vals):
        if not vals:
            return None
        a = np.array(vals, float)
        return [round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)]

    spd = dict(
        accepted_in=pct([p["vx"] for p in pairs if p["acc0"] and p["acc1"]]),
        deselected_into=pct([p["vx"] for p in pairs if not p["acc1"]]),
        vy_accepted=pct([p["vy"] for p in pairs if p["acc0"] and p["acc1"]]),
        vy_deselected=pct([p["vy"] for p in pairs if not p["acc1"]]),
    )

    # -------------------------------------------------- duplicate diagnostic
    dup3 = 0
    for r in rows:
        if not r["deselected"]:
            continue
        for o in by_clip[r["clip"]]:
            if o["accepted"] and math.hypot(o["px"] - r["px"], o["py"] - r["py"]) <= 3.0:
                dup3 += 1
                break
    des_n = sum(1 for r in rows if r["deselected"])

    # model fit summary
    inl_frac = [c["n_inliers"] / c["n"] for c in clips.values()]
    metrics = dict(
        scope=dict(clips=len(clips), rows=len(rows),
                   accepted=sum(1 for r in rows if r["accepted"]),
                   deselected=sum(1 for r in rows if r["deselected"]),
                   pairs=n_pairs, pairs_dt_gt1=dt_gt1,
                   labelled_deselected=sum(1 for r in rows if r["deselected"]
                                           and (r["clip"], r["frame"]) in cause)),
        model=dict(tol_px=TOL_PX, iters=ITERS,
                   clips_ransac=sum(1 for c in clips.values() if c["method"] == "ransac"),
                   inlier_frac_p50=round(float(np.median(inl_frac)), 4),
                   inlier_frac_min=round(float(min(inl_frac)), 4),
                   inlier_frac_max=round(float(max(inl_frac)), 4),
                   rms_model_px_p50=round(float(np.median(
                       [c["rms_model"] for c in clips.values()])), 2),
                   apex_quadratic=sum(1 for c in clips.values()
                                      if c["apex_method"] == "quadratic"),
                   apex_fallback=sum(1 for c in clips.values()
                                     if c["apex_method"] == "argmin_fallback")),
        direction=dict(votes=dict(dir_votes), clips_disagreeing_with_right_to_left=dir_disagree),
        pair_reversal=dict(pairs=n_pairs, sign_opposed=rev_pairs,
                           sign_opposed_and_gt15px=rev_big,
                           accepted_pairs=acc_pairs,
                           accepted_pairs_opposed_gt15px=acc_rev_big),
        table=table, sweep=sweep, speed_px_per_frame=spd,
        run_level=dict(stats=run_stats, deselected_runs=len(des_runs),
                       bracketed=bracketed,
                       bracketed_frac=round(bracketed / len(des_runs), 4) if des_runs else None,
                       rows=[{k: (round(v, 2) if isinstance(v, float) else v)
                              for k, v in r.items()} for r in rrows]),
        duplicate_diag=dict(deselected=des_n, within_3px_of_accepted=dup3,
                            frac=round(dup3 / des_n, 4) if des_n else None),
        des_by_cause_region={f"{k[0]}|{k[1]}": v for k, v in sorted(des_by_cause_region.items())},
        clips=clips, pairs=[{k: (round(v, 3) if isinstance(v, float) else v)
                             for k, v in p.items()} for p in pairs],
    )
    with open(os.path.join(PRE, "E2_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=1, default=_jsonable)

    # -------------------------------------------------- console trace
    print(f"rows {len(rows)} accepted {metrics['scope']['accepted']} "
          f"deselected {metrics['scope']['deselected']} pairs {n_pairs} "
          f"(dt>1: {dt_gt1})")
    print(f"model: ransac {metrics['model']['clips_ransac']}/{len(clips)}, "
          f"inlier frac p50 {metrics['model']['inlier_frac_p50']} "
          f"min {metrics['model']['inlier_frac_min']}, "
          f"rms_model p50 {metrics['model']['rms_model_px_p50']} px, "
          f"apex quad {metrics['model']['apex_quadratic']} "
          f"fallback {metrics['model']['apex_fallback']}")
    print(f"direction votes {dict(dir_votes)} disagree_right_to_left {dir_disagree}")
    print(f"pairs sign-opposed {rev_pairs}/{n_pairs} = {rev_pairs/n_pairs:.1%}; "
          f"opposed & >15px/frame {rev_big}/{n_pairs} = {rev_big/n_pairs:.1%}; "
          f"accepted pairs opposed>15 {acc_rev_big}/{acc_pairs} = {acc_rev_big/acc_pairs:.1%}")
    print("\n%-28s %5s %6s %6s %6s %7s %8s" % ("class", "n", "R1", "R1w", "R2", "either", "medRes"))
    for k, v in table.items():
        print("%-28s %5d %6d %6d %6d %7d %8s" % (k, v["n"], v["r1"], v["r1w"], v["r2"],
                                                 v["either"], v["med_res_px"]))
    print("\nsweep (row-attributed on the arriving row):")
    for s in sweep:
        print("  T=%6.1f  accepted %4d/%-4d %6s   deselected %4d/%-4d %6s" % (
            s["T_px_per_frame"], s["fires_on_accepted"], s["of_accepted"],
            s["rate_accepted"], s["fires_on_deselected"], s["of_deselected"],
            s["rate_deselected"]))
    print("\nspeed px/frame p50/p95/p99:", spd)
    print("deselected cause x region:", metrics["des_by_cause_region"])
    print("\nrun-level (R1 on contiguous runs, M0 chaining gap<=10/jump<=40):")
    for k, v in run_stats.items():
        print(f"  {k:26s} n={v['n']:4d} backward={v['backward']:3d} "
              f"rate={v['rate']} med_span={v['median_span_px']} px")
    print(f"  deselected runs {len(des_runs)}, bracketed by accepted rows both sides "
          f"{bracketed}/{len(des_runs)} = {metrics['run_level']['bracketed_frac']}")
    print(f"duplicate diag: deselected within 3 px of an accepted row "
          f"{dup3}/{des_n} = {metrics['duplicate_diag']['frac']}")
    print("\nclass residual tail:")
    for k, v in table.items():
        if v["n"]:
            print(f"  {k:28s} n={v['n']:4d} med={v['med_res_px']:6} p95={v['p95_res_px']:7} "
                  f">20px {v['frac_res_gt20']}")
    print("wrote out/prebake/E2_metrics.json")


if __name__ == "__main__":
    main()
