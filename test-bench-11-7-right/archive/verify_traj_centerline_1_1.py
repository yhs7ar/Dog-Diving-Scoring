"""Verify traj_centerline_1.1 over every saved trajectory in this bench.

Per clip with a saved parabola:
  * 1.0 (traj_centerline_1.0) reproduces the stored coefficients -> the old algorithm is untouched;
  * 1.1's drawn parabola never opens upward: a > 0 (mirrored) or a == 0 (linear fallback), so the
    open ends always point at the bottom edge;
  * no clip that 1.0 could draw loses its arc, and the empty ones it left behind are counted;
  * the flipped clips' entry displacement is reported, so the visual change is quantified.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from dog_diving import trajectory as T  # noqa: E402
from dog_diving import traj_centerline_1_1 as V11  # noqa: E402

ROOT = os.path.join(HERE, "analyzed-clips")
rows, bad_1_0, up_after, lost, gained = [], [], [], [], []

for path in sorted(glob.glob(os.path.join(ROOT, "*", "trajectory.json"))):
    clip = os.path.basename(os.path.dirname(path))
    d = json.load(open(path))
    win, par = d.get("fit_points") or [], d.get("parabola")
    if not win or not par:
        continue
    meta_p = os.path.join(os.path.dirname(path), "meta.json")
    meta = json.load(open(meta_p)) if os.path.isfile(meta_p) else {}
    w, h = int(meta.get("width", 1280)), int(meta.get("height", 720))
    x_end = float(win[-1]["x"])

    old = T.fit_centerline(win, w, h, version="traj_centerline_1.0", x_end=x_end)
    new = T.fit_centerline(win, w, h, version=V11.VERSION, x_end=x_end)
    assert old["coeffs"] is not None and new["coeffs"] is not None, clip

    if not all(abs(old["coeffs"][k] - float(par[k])) <= 1e-6 * max(1.0, abs(float(par[k])))
               for k in "abc"):
        bad_1_0.append(clip)
    if new["opens_toward"] == "top":
        up_after.append(clip)

    e_old = old["curve"][-1] if old["curve"] else None
    e_new = new["curve"][-1] if new["curve"] else None
    n_old, n_new = len(old["curve"] or []), len(new["curve"] or [])
    if n_old >= 2 and n_new < 2:
        lost.append(clip)
    if n_old < 2 <= n_new:
        gained.append(clip)
    rows.append({"clip": clip, "a_old": old["coeffs"]["a"], "a_new": new["coeffs"]["a"],
                 "flipped": new["flipped"], "linear": new["linear_fallback"],
                 "entry_dy_px": (None if not (e_old and e_new)
                                 else float(e_new[1]) - float(e_old[1])),
                 "n_curve_old": n_old, "n_curve_new": n_new})

flipped = [r for r in rows if r["flipped"]]
print(f"clips checked             : {len(rows)}")
print(f"1.0 != stored coeffs      : {len(bad_1_0)}  {bad_1_0[:5]}")
print(f"1.1 still opens upward    : {len(up_after)}  {up_after[:5]}")
print(f"arcs lost vs 1.0          : {len(lost)}  {lost[:5]}")
print(f"arcs 1.0 left empty, drawn: {len(gained)}  {gained}")
print(f"mirrored for display      : {len(flipped)}  (linear fallback: "
      f"{sum(1 for r in flipped if r['linear'])})")
print("\nclip                    a(1.0)        a(1.1)      entry dy px  curve pts")
for r in flipped:
    dy = "     n/a" if r["entry_dy_px"] is None else f"{r['entry_dy_px']:+8.1f}"
    print(f"{r['clip']:<22} {r['a_old']:+.6f}   {r['a_new']:+.6f}   {dy}"
          f"     {r['n_curve_old']} -> {r['n_curve_new']}")

json.dump(rows, open(os.path.join(HERE, "out", "traj_centerline_1_1_check.json"), "w"), indent=1)
print("\nwrote out/traj_centerline_1_1_check.json")
