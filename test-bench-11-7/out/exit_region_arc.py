#!/usr/bin/env python
"""Does the *fitted trajectory* pass through the declared exit corridor?  Read-only.

The rule as stated is about the parabola, not about detections: if a dog really left the dock, the
arc it was fit with must pass through the launch corridor.  For every clip this evaluates the
scored fit's own coefficients (``fit.coeffs`` on the shipped ``n_points=4`` run, pixel space,
flip-aware) over the corridor's x-range and asks whether any sampled point lands inside the box.
It also reports the arc's closest approach to the box, so a near miss is visible as a number rather
than as a guess about edges.

    python out/exit_region_arc.py [--camera camera0]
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

#: Declared by the operator 2026-11-25 (camera0 native px).  x1 is provisional: 850 excludes the
#: corpus' best clip, so 870 is measured alongside it.
CORRIDORS = {"declared_850": {"x0": 750.0, "x1": 850.0, "y0": 100.0, "y1": 300.0},
             "wide_870": {"x0": 750.0, "x1": 870.0, "y0": 100.0, "y1": 300.0}}


def arc_y(coeffs: dict, x: float, flipped: bool) -> float | None:
    a, b, c = coeffs.get("a"), coeffs.get("b"), coeffs.get("c")
    if None in (a, b, c) or flipped:
        return None
    return float(a) * x * x + float(b) * x + float(c)


def arc_x(coeffs: dict, y: float) -> float | None:
    a, b, c = coeffs.get("a"), coeffs.get("b"), coeffs.get("c")
    if None in (a, b, c):
        return None
    return float(a) * y * y + float(b) * y + float(c)


def probe(coeffs: dict, flipped: bool, r: dict, step: float = 0.5) -> dict:
    """Sample the arc across the corridor's x-range; report hits and the closest approach."""
    hits, best = 0, None
    x = r["x0"]
    while x <= r["x1"] + 1e-9:
        y = arc_y(coeffs, x, flipped) if not flipped else None
        if y is not None:
            inside = r["y0"] <= y <= r["y1"]
            hits += 1 if inside else 0
            dy = 0.0 if inside else min(abs(y - r["y0"]), abs(y - r["y1"]))
            d = dy
            best = d if best is None else min(best, d)
        x += step
    if flipped:                     # x as a function of y: sample the corridor's y-range instead
        y = r["y0"]
        while y <= r["y1"] + 1e-9:
            xx = arc_x(coeffs, y)
            if xx is not None:
                inside = r["x0"] <= xx <= r["x1"]
                hits += 1 if inside else 0
                dx = 0.0 if inside else min(abs(xx - r["x0"]), abs(xx - r["x1"]))
                best = dx if best is None else min(best, dx)
            y += step
    return {"hits": hits, "closest_px": None if best is None else round(best, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="camera0")
    a = ap.parse_args(argv)

    res_files = sorted((BASE / "results").glob("*.json"))
    results = json.load(open(res_files[-1])) if res_files else {}

    rows = []
    for row in results.get("rows", []):
        cid = row.get("clip_id", "")
        if not cid.endswith(a.camera):
            continue
        run = next((r for r in row.get("runs", []) if r.get("n_points") == 4), None)
        if run is None:
            continue
        score = run.get("score") or {}
        fit = score.get("fit") or {}
        coeffs = fit.get("coeffs") or {}
        err = run.get("score_error_in")
        rec = {"clip": cid, "err": None if err is None else round(float(err), 2),
               "status": score.get("status"), "flipped": bool(fit.get("parabola_flipped")),
               "linear": bool(fit.get("parabola_linear")), "n_used": fit.get("n_points_used")}
        for name, r in CORRIDORS.items():
            rec[name] = probe(coeffs, rec["flipped"], r)
        rows.append(rec)

    scored = [r for r in rows if r["err"] is not None]
    print(f"camera={a.camera}  clips={len(rows)}  scored(n=4)={len(scored)}")
    for name in CORRIDORS:
        hit = [r for r in scored if r[name]["hits"] > 0]
        miss = [r for r in scored if r[name]["hits"] == 0]
        def st(g):
            if not g:
                return "n=0"
            e = [abs(r["err"]) for r in g]
            return (f"n={len(g):>2}  mean|err|={sum(e)/len(e):7.3f}  max={max(e):7.2f}  "
                    f"within5in={100*sum(1 for x in e if x <= 5)/len(e):5.1f}%")
        print(f"\n  {name} {CORRIDORS[name]}")
        print(f"    arc intersects : {st(hit)}")
        print(f"    arc misses     : {st(miss)}")
    print("\n  clip                err   status        hits850 near850  hits870 near870")
    for r in sorted(rows, key=lambda r: -abs(r["err"] or 0)):
        print(f"  {r['clip']:<18}{str(r['err']):>7}  {str(r['status']):<13}"
              f"{r['declared_850']['hits']:>7}{str(r['declared_850']['closest_px']):>8}"
              f"{r['wide_870']['hits']:>8}{str(r['wide_870']['closest_px']):>8}")
    p = OUT / "exit_region" / f"arc_{a.camera}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows, indent=1))
    print(f"\n{p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
