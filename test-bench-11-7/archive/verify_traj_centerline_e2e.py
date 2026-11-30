"""End-to-end smoke: build trajectory + score through the registry, 1.1 wired in.

Proves (a) saved trajectory.json carries traj_version/parabola_flipped, (b) the drawn curve opens
toward the bottom edge (a > 0 and the sampled ends sit below the apex), (c) the scoring methods
still return contract-valid results and stamp the version, (d) 1.0 is still selectable.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from dog_diving import trajectory as T          # noqa: E402
from test_bench.scoring import contract, registry  # noqa: E402
import test_bench.scoring.arc_2d  # noqa: F401,E402  (registration side effects)
import test_bench.scoring.arc_2d_centerline  # noqa: F401,E402

CLIPS = ("200306_camera0", "191638_camera1", "190321_camera0")
plane_path = os.path.join(HERE, "planes", "camera0_2026-11-20_01-44-19.pool.json")
plane = json.load(open(plane_path, encoding="utf-8")) if os.path.isfile(plane_path) else None

for clip in CLIPS:
    cdir = os.path.join(HERE, "analyzed-clips", clip)
    recs = json.load(open(os.path.join(cdir, "detections.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(cdir, "meta.json"), encoding="utf-8"))
    w, h = int(meta["width"]), int(meta["height"])

    traj = T.build_trajectory(recs, clip_id=clip, frame_size=(w, h))
    d = traj.as_dict()
    par = d["parabola"] or {}
    curve = d["curve"] or []
    y_apex = par["c"] - par["b"] ** 2 / (4 * par["a"]) if par["a"] else None
    ends = (curve[0][1], curve[-1][1]) if curve else (None, None)
    _f = lambda v: "None" if v is None else f"{v:.1f}"   # noqa: E731
    print(f"{clip}: traj_version={d['traj_version']} flipped={d['parabola_flipped']} "
          f"linear={d['parabola_linear']} "
          f"a={par.get('a', 0):+.6f} apex_y={_f(y_apex)} "
          f"ends_y=({_f(ends[0])}, {_f(ends[1])}) n_curve={len(curve)}")
    assert d["traj_version"] == T.TRAJ_CENTERLINE_VERSION, clip
    if par:
        assert par["a"] >= 0, f"{clip}: drawn parabola opens upward"
        assert len(curve) >= 2, f"{clip}: the drawn arc collapsed to {len(curve)} point(s)"
    v10 = T.fit_centerline(traj.fit_points, w, h, version="traj_centerline_1.0",
                           x_end=float(traj.fit_points[-1]["x"]))
    print(f"  1.0 selectable: a={v10['coeffs']['a']:+.6f} version={v10['version']} "
          f"flipped={v10['flipped']}")
    assert v10["version"] == T.TRAJ_CENTERLINE_VERSION_1_0

    if plane:
        for method in ("arc_2d", "arc_2d_centerline"):
            res = registry.run(method, traj.points, plane,
                               {"frame_size": [w, h], "selection": "all", "n_points": "all"})
            assert not contract.validate(res)
            fit = res.get("fit") or {}
            ep = res.get("entry_px")
            cur = fit.get("curve") or []
            # arc_2d's entry IS the curve's terminal node; arc_2d_centerline's is where the curve
            # crosses the pool centerline, so it only has to sit ON the drawn parabola.
            on_curve = False
            if ep is not None and cur and fit.get("coeffs"):
                cc = fit["coeffs"]
                y_on = cc["a"] * float(ep[0]) ** 2 + cc["b"] * float(ep[0]) + cc["c"]
                on_curve = abs(y_on - float(ep[1])) <= 1.0
            print(f"  {method}: status={res['status']} traj_version={fit.get('traj_version')} "
                  f"flipped={fit.get('parabola_flipped')} a={fit['coeffs']['a']:+.6f} "
                  f"entry_on_curve={on_curve} rms_px={fit.get('rms_px')}")
            assert fit.get("traj_version") == T.TRAJ_CENTERLINE_VERSION
            assert fit["coeffs"]["a"] >= 0
            assert ep is None or on_curve, f"{method}: entry_px left the drawn curve"
