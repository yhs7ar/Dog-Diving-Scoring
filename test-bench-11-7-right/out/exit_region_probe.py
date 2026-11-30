#!/usr/bin/env python
"""Does a declared exit corridor separate good flights from bad ones?  Read-only.

The operator declared the camera0 launch corridor (``EXIT_REGION``).  For every camera0 clip this
prints, from the D0 baseline results and the shipped trajectories: how many accepted points fall
in the corridor, whether the *first* one does (the flight must start there), where the apex and the
entry are, and the clip's signed score error.  No files are written; nothing is scored again.

    python out/exit_region_probe.py [--camera camera0] [--split all]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parent
sys.path.insert(0, str(REPO / "src"))

CLIPS = REPO / "analyzed-clips"
BASE = OUT / "prebake" / "copies" / "2026-11-25T03-47-16Z"
SPLIT = OUT / "holdout_split.json"

#: Declared by the operator 2026-11-25: the union launch corridor in camera0 native pixels.
EXIT_REGION = {"x0": 750.0, "x1": 850.0, "y0": 100.0, "y1": 300.0}


def in_region(x: float, y: float, r: dict) -> bool:
    return r["x0"] <= x <= r["x1"] and r["y0"] <= y <= r["y1"]


def _errs(results: dict) -> dict:
    """``{clip_id: [score_error_in per scored run]}`` and ``{clip_id: [curve points]}``."""
    errs: dict[str, list] = {}
    curves: dict[str, list] = {}
    for r in results.get("rows", []):
        cid = r.get("clip_id")
        for run in r.get("runs", []):
            e = run.get("score_error_in")
            if e is not None:
                errs.setdefault(cid, []).append(float(e))
            fit = (run.get("score") or {}).get("fit") or {}
            cv = fit.get("curve")
            if cv and run.get("n_points") == 4:      # the shipped knife-edge config
                curves[cid] = cv
    return errs, curves


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="camera0")
    ap.add_argument("--split", default="all", choices=("all", "train", "holdout"))
    a = ap.parse_args(argv)

    res_files = sorted((BASE / "results").glob("*.json"))
    results = json.load(open(res_files[-1])) if res_files else {}
    errs, curves = _errs(results)
    split = json.load(open(SPLIT)) if SPLIT.is_file() else {}
    want = set(split.get("train" if a.split == "train" else "holdout", [])) if a.split != "all" else None

    rows = []
    for cdir in sorted(CLIPS.glob(f"*_{a.camera}")):
        cid = cdir.name
        if want is not None and cid not in want:
            continue
        t = cdir / "trajectory.json"
        m = cdir / "manifest.json"
        if not t.is_file() or not m.is_file():
            continue
        tr = json.load(open(t))
        man = json.load(open(m))
        judge = (man.get("labels") or {}).get("judge_score_in")
        e_list = errs.get(cid) or []
        best = None if not e_list else float(sorted([x for x in e_list], key=abs)[0])
        cv = curves.get(cid) or []
        arc_hit = any(in_region(float(p[0]), float(p[1]), EXIT_REGION) for p in cv)
        pts = sorted(tr.get("points") or [], key=lambda p: p["frame"])
        if not pts:
            rows.append({"clip": cid, "n": 0})
            continue
        hit = [p for p in pts if in_region(p["x"], p["y"], EXIT_REGION)]
        apex = min(pts, key=lambda p: p["y"])
        entry = max(pts, key=lambda p: p["y"])
        err = best
        rows.append({"clip": cid, "n": len(pts), "in_box": len(hit),
                     "first_in": in_region(pts[0]["x"], pts[0]["y"], EXIT_REGION),
                     "arc_hit": arc_hit,
                     "first": (round(pts[0]["x"]), round(pts[0]["y"])),
                     "apex_y": round(apex["y"]), "entry": (round(entry["x"]), round(entry["y"])),
                     "best": best, "judge": judge, "err": err})

    with_err = [r for r in rows if r.get("err") is not None]
    nz = [r for r in with_err if r["in_box"]]
    none_ = [r for r in with_err if not r["in_box"]]
    def stats(g):
        if not g:
            return (0, None, None, None)
        e = [abs(r["err"]) for r in g]
        return (len(g), sum(e) / len(e), max(e), sum(1 for x in e if x <= 5.0) / len(e) * 100)
    print(f"EXIT_REGION {EXIT_REGION}  camera={a.camera}  split={a.split}  clips={len(rows)}")
    for label, g in (("any accepted point in corridor", nz), ("no accepted point in corridor", none_)):
        n, mae, worst, pct5 = stats(g)
        print(f"  {label}: n={n}  mean|err|={mae if mae is None else round(mae, 3)}  "
              f"max|err|={worst if worst is None else round(worst, 3)}  within5in={None if pct5 is None else round(pct5, 1)}%")
    first_in = [r for r in with_err if r.get("first_in")]
    print(f"  first accepted point inside corridor: {len(first_in)}/{len(with_err)}")
    for label, g in (("arc passes corridor (curve, n=4)", [r for r in with_err if r.get("arc_hit")]),
                     ("arc misses corridor", [r for r in with_err if not r.get("arc_hit")])):
        n, mae, worst, pct5 = stats(g)
        print(f"  {label}: n={n}  mean|err|={mae if mae is None else round(mae, 3)}  "
              f"max|err|={worst if worst is None else round(worst, 3)}  within5in={None if pct5 is None else round(pct5, 1)}%")
    print("\n  clip                n  in_box first_in  first      apex_y entry      best  judge   err")
    for r in sorted(with_err, key=lambda r: -(abs(r["err"]) if r["err"] is not None else 0))[:14]:
        print(f"  {r['clip']:<18}{r['n']:>3}{r['in_box']:>7} {str(r['first_in']):>7}  "
              f"{str(r['first']):<11}{r['apex_y']:>5} {str(r['entry']):<10}"
              f"{r['best']:>6.2f}{r['judge']:>7.1f}{r['err']:>8.2f}")
    miss = [r for r in with_err if not r["in_box"]]
    if miss:
        print("\n  no corridor contact (would be discarded):")
        for r in sorted(miss, key=lambda r: -abs(r["err"]))[:20]:
            print(f"  {r['clip']:<18} err={r['err']:>7.2f}  n={r['n']:>3}  first={r['first']}")
    Path(OUT / "exit_region" / f"probe_{a.camera}.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "exit_region" / f"probe_{a.camera}.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
