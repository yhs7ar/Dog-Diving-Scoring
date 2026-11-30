"""M4 (D3) probe: understand the flight-run geometry across clips with >1 temporal run.

For every clip whose trajectory.json has >1 run, print each run's geometry
(frame span, n, first/last y, Δy = y_last - y_first, y-slope) and which run each
candidate selector would pick:
  * longest   = max n                    (current flight_run_only)
  * drop      = max Δy = y_last-y_first  (largest downward displacement)
  * slope     = most-negative y-slope    (fastest descent)
  * nearest   = run with the largest end_frame, n>=3  (jump near clip end)
Read-only.
"""
import json
import os

SRC = "analyzed-clips"


def runs_of(cid):
    p = os.path.join(SRC, cid, "trajectory.json")
    if not os.path.isfile(p):
        return None
    d = json.load(open(p))
    pts = d.get("points", [])
    runs = d.get("runs", [])
    return pts, runs


def main():
    clips = sorted(os.listdir(SRC))
    print(f"{'clip':22s} | run  frames      n   y_first  y_last   dy     slope   selector-picks")
    for cid in clips:
        r = runs_of(cid)
        if r is None:
            continue
        pts, runs = r
        if len(runs) <= 1:
            continue
        print(f"{cid:22s}")
        candidates = {}
        for j, rn in enumerate(runs):
            i0, i1 = rn["i0"], rn["i1"]
            sub = pts[i0:i1]
            y0 = sub[0]["y"]
            y1 = sub[-1]["y"]
            frames = [p["frame"] for p in sub]
            dy = y1 - y0
            slope = dy / max(1, (frames[-1] - frames[0]))
            candidates[f"run{j}"] = dict(i0=i0, i1=i1, n=len(sub),
                                         end_frame=frames[-1], dy=dy, slope=slope)
            print(f"    run{j}: frames {frames[0]:>4}-{frames[-1]:<4} n={len(sub):>2}"
                  f"  y {y0:6.1f}->{y1:6.1f}  dy={dy:+7.1f}  slope={slope:+7.3f}")
        longest = max(candidates, key=lambda k: candidates[k]["n"])
        drop = max(candidates, key=lambda k: candidates[k]["dy"])
        slope = min(candidates, key=lambda k: candidates[k]["slope"])
        near = max((k for k in candidates if candidates[k]["n"] >= 3),
                   key=lambda k: candidates[k]["end_frame"], default="(none)")
        print(f"    -> longest={longest}  drop={drop}  slope={slope}  nearest={near}")


if __name__ == "__main__":
    main()
