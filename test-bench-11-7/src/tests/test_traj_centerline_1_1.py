"""traj_centerline_1.1 — the trajectory parabola always opens toward the bottom edge.

Pinned here:
  * 1.0 is untouched and still selectable (same numbers, upward opening included);
  * 1.1 mirrors an upward-opening fit about its own apex — apex and curvature magnitude preserved,
    ``a > 0`` afterwards, so the drawn arc's open ends point at the bottom edge;
  * 1.1 draws an arc where 1.0 walked nothing (first point exactly on the right edge);
  * when the raw apex is off-frame and the mirror is undrawable, 1.1 falls back to the linear
    least-squares line (``a == 0``) instead of flinging the entry across the picture.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from dog_diving import traj_centerline_1_1 as V11  # noqa: E402
from dog_diving import trajectory as T  # noqa: E402

W, H = 960, 600


def _pts(pairs):
    return [{"frame": i, "x": float(x), "y": float(y), "kp_conf": 0.9}
            for i, (x, y) in enumerate(pairs)]


def _concave_up():
    """y = a x^2 + b x + c with a < 0 — the arc 1.0 draws curling toward the sky."""
    return _pts([(x, 0.0012 * (x - 400) ** 2 * -1 + 260 + x * 0.05)
                 for x in (300, 340, 380, 420, 460, 500)])


def test_1_0_is_unchanged_and_selectable():
    pts = _concave_up()
    old = T.fit_centerline(pts, W, H, version="traj_centerline_1.0", x_end=500.0)
    raw = T.fit_parabolic_trajectory(pts, W, H, x_end=500.0)
    assert old["version"] == T.TRAJ_CENTERLINE_VERSION_1_0
    assert old["coeffs"] == raw[2]
    assert old["curve"] == raw[0]
    assert old["coeffs"]["a"] < 0            # the wart 1.0 keeps, on purpose
    assert old["opens_toward"] == "top"
    assert old["flipped"] is False


def test_1_1_mirrors_about_the_apex():
    pts = _concave_up()
    old = T.fit_centerline(pts, W, H, version="traj_centerline_1.0", x_end=500.0)
    new = T.fit_centerline(pts, W, H, x_end=500.0)
    assert new["version"] == T.TRAJ_CENTERLINE_VERSION
    assert new["flipped"] is True
    assert new["opens_toward"] == "bottom"
    assert new["coeffs"]["a"] == pytest.approx(-old["coeffs"]["a"])
    xv_old, yv_old = V11.apex(old["coeffs"])
    xv_new, yv_new = V11.apex(new["coeffs"])
    assert xv_new == pytest.approx(xv_old, abs=1e-9)
    assert yv_new == pytest.approx(yv_old, abs=1e-9)
    # residual evidence is still against the RAW fit, not the prettied one
    assert new["raw_coeffs"] == old["coeffs"]


def test_drawn_curve_opens_down_for_every_sign():
    for pairs in (_concave_up(),
                  _pts([(x, 0.0012 * (x - 400) ** 2 + 260) for x in (300, 340, 380, 420, 460, 500)]),
                  _pts([(x, 260 + 0.4 * x) for x in (300, 340, 380, 420, 460, 500)])):
        fit = T.fit_centerline(pairs, W, H, x_end=500.0)
        assert fit["opens_toward"] != "top"
        a = fit["coeffs"]["a"]
        assert a >= 0.0
        if a > 0:                                   # a real parabola: both ends fall below the apex
            _xv, yv = V11.apex(fit["coeffs"])
            for px, py in (fit["curve"][0], fit["curve"][-1]):
                assert py >= yv - 1e-6 or abs(px - _xv) < 3


def test_1_1_draws_an_arc_1_0_drops_at_the_right_edge():
    """First fitted point exactly on the right edge: 1.0's walk never starts, 1.1's does."""
    pairs = _pts([(960.0, 300.0), (930.0, 296.0), (900.0, 300.0),
                  (870.0, 308.0), (840.0, 320.0), (810.0, 336.0)])
    old = T.fit_centerline(pairs, W, H, version="traj_centerline_1.0", x_end=810.0)
    new = T.fit_centerline(pairs, W, H, x_end=810.0)
    assert old["curve"] in (None, [])
    assert len(new["curve"]) >= 2
    assert new["opens_toward"] != "top"


def test_off_frame_apex_falls_back_to_the_line():
    """A long near-collinear window: the mirror drops out of the picture at the first sample."""
    pairs = _pts([(x, 300.0 + 0.42 * (x - 500) - 0.00023 * (x - 500) ** 2)
                  for x in (120, 300, 480, 660, 840, 900)])
    old = T.fit_centerline(pairs, W, H, version="traj_centerline_1.0", x_end=900.0)
    new = T.fit_centerline(pairs, W, H, x_end=900.0)
    assert old["coeffs"]["a"] < 0
    assert new["opens_toward"] != "top"
    assert new["coeffs"]["a"] == 0.0
    assert new["linear_fallback"] is True
    assert len(new["curve"]) >= 2
    # the drawn line stays near the points rather than hundreds of pixels away
    assert abs(new["curve"][-1][1] - 300.0) < 400


def test_unknown_version_is_refused_not_guessed():
    with pytest.raises(ValueError):
        V11.canonical_version("traj_centerline_9.9")
    assert V11.canonical_version("1.0") == V11.VERSION_1_0
    assert V11.canonical_version("1.1") == V11.VERSION
    assert V11.canonical_version(None) == V11.VERSION


def test_trajectory_json_stamps_the_version(monkeypatch):
    """build_trajectory writes traj_version/parabola_flipped next to the parabola."""
    recs = [{"frame": i, "accepted": True, "tailset": [float(x), float(y), 0.95]}
            for i, (x, y) in enumerate([(p["x"], p["y"]) for p in _concave_up()])]
    traj = T.build_trajectory(recs, clip_id="synthetic", frame_size=(W, H))
    doc = json.loads(json.dumps(traj.as_dict()))
    if doc["parabola"] is None:                     # gates (rare on 6 synthetic points) — nothing to claim
        return
    assert doc["traj_version"] == T.TRAJ_CENTERLINE_VERSION
    assert doc["parabola"]["a"] >= 0.0
    if doc["parabola_flipped"]:
        assert "bottom edge" in (doc["fit_note"] or "")
