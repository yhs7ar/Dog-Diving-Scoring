"""M5 — scoring registry contract + arc_2d.

Covers the standardized-contract deliverable: every method's ``ScoreResult``
validates against one schema, methods register/unregister through the registry,
and the v1 ``arc_2d`` method runs deterministically on the parent's cached seg01
detections with each axis behaving as documented.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SRC))

from test_bench.scoring import contract, registry  # noqa: E402
from test_bench.scoring.arc_2d import DEFAULT_N_POINTS, DEFAULT_SELECTION, arc_2d, _select  # noqa: E402
from test_bench.scoring.arc_2d_centerline import arc_2d_centerline  # noqa: E402

CLIP_DIR = REPO / "end-to-end-app" / "out" / "video004_right-00.00.36.812-00.00.38.328-seg01"
PLANE = REPO / "end-to-end-app" / "planes" / "plane_test-clip-video004_right.pool.json"
MODEL_SHA = "bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4"


# --- contract ---------------------------------------------------------------

def test_new_result_is_valid():
    assert contract.validate(contract.new_result("arc_2d", {"n_points": 8})) == []


def test_validate_catches_problems():
    r = contract.new_result("arc_2d", {})
    del r["entry_px"]
    assert "entry_px" in " ".join(contract.validate(r))
    r2 = contract.new_result("arc_2d", {})
    r2["method"] = "bogus"
    assert contract.validate(r2)
    r3 = contract.new_result("arc_2d", {})
    r3["status"] = "weird"
    assert contract.validate(r3)
    r4 = contract.new_result("arc_2d", {})
    r4["entry_px"] = [1, 2, 3]
    assert contract.validate(r4)


def test_validate_failure_metadata():
    # Legacy results without "failure" key remain valid
    legacy = contract.new_result("traj_1_2", {})
    del legacy["failure"]
    assert contract.validate(legacy) == []

    # Valid failure dict at top level and inside fit passes
    info = contract.failure_info("thin_chain", "too few points", "use partner camera")
    ok = contract.new_result("traj_1_2", {}, failure=info)
    ok["fit"]["failure"] = dict(info)
    assert contract.validate(ok) == []

    # Malformed failure dicts are caught
    bad = contract.new_result("traj_1_2", {}, failure={"code": "thin_chain"})
    assert contract.validate(bad)
    bad_fit = contract.new_result("traj_1_2", {})
    bad_fit["fit"]["failure"] = "not-a-dict"
    assert contract.validate(bad_fit)


# --- registry ---------------------------------------------------------------

def test_registry():
    assert "arc_2d" in registry.list_methods()
    assert registry.get("arc_2d") is arc_2d
    with pytest.raises(KeyError):
        registry.get("arc_3d")  # reserved slot, not yet implemented
    with pytest.raises(ValueError):
        registry.register("not_a_method", arc_2d)
    with pytest.raises(ValueError):
        registry.register("arc_2d", arc_2d)


# --- selection rules --------------------------------------------------------

def _pts(n=10):
    return [{"frame": i, "x": float(20 + i * 30), "y": float(400 - i * 5),
             "kp_conf": float((i % 3) + 1) / 4.0} for i in range(n)]


def test_select_rules():
    p = _pts(10)
    assert [q["frame"] for q in _select(p, "all", "all")] == list(range(10))
    assert [q["frame"] for q in _select(p, "last_n", 3)] == [7, 8, 9]
    assert len(_select(p, "top_kp_conf_n", 4)) == 4
    assert len(_select(p, "flight_run_only", "all")) == 10  # single run
    assert len(_select(p, "ransac_inliers", "all")) >= 5  # clean parabola -> mostly inliers


def test_flight_run_selectors_pick_the_descent():
    # Two runs: a long flat dock-hold (small dy) then a short steep flight (big dy).
    # The fork's longest-run rule takes the dock hold; the motion heuristics take
    # the flight.  Image y grows downward, so the jump is the +dy run.
    pts = [
        {"frame": 0, "x": 100.0, "y": 120.0, "kp_conf": 0.9},
        {"frame": 2, "x": 110.0, "y": 122.0, "kp_conf": 0.9},
        {"frame": 4, "x": 120.0, "y": 121.0, "kp_conf": 0.9},
        {"frame": 6, "x": 130.0, "y": 123.0, "kp_conf": 0.9},
        {"frame": 40, "x": 200.0, "y": 200.0, "kp_conf": 0.9},
        {"frame": 42, "x": 260.0, "y": 250.0, "kp_conf": 0.9},
        {"frame": 44, "x": 320.0, "y": 300.0, "kp_conf": 0.9},
        {"frame": 46, "x": 380.0, "y": 350.0, "kp_conf": 0.9},
    ]
    assert [q["frame"] for q in _select(pts, "flight_run_only", "all")] == [0, 2, 4, 6]
    flight = [40, 42, 44, 46]
    assert [q["frame"] for q in _select(pts, "flight_run_drop", "all")] == flight
    # n_points caps the *chosen run* from its end.
    assert [q["frame"] for q in _select(pts, "flight_run_drop", 3)] == [42, 44, 46]


def test_flight_run_heuristics_fall_back_to_all_points():
    # No run reaches MIN_POINTS -> the heuristic cannot decide and degrades to
    # all points (== last_n), never dropping the clip.
    pts = [
        {"frame": 0, "x": 100.0, "y": 120.0, "kp_conf": 0.9},
        {"frame": 10, "x": 110.0, "y": 121.0, "kp_conf": 0.9},
        {"frame": 20, "x": 120.0, "y": 122.0, "kp_conf": 0.9},
    ]
    assert len(_select(pts, "flight_run_drop", "all")) == 3


def test_default_selection_and_n_points_constants():
    assert DEFAULT_SELECTION == "flight_run_drop"
    assert DEFAULT_N_POINTS == 20


def test_flight_run_drop_n20_drops_clutter_and_caps_tail():
    # Pre-launch clutter run (small +dy) followed by a 25-point descent (+dy).
    clutter = [{"frame": i, "x": float(80 + i * 2), "y": float(110 + (i % 2)), "kp_conf": 0.9}
               for i in range(6)]
    flight = [{"frame": 30 + i, "x": float(200 + i * 15), "y": float(150 + i * 10), "kp_conf": 0.9}
              for i in range(25)]
    sel = _select(clutter + flight, DEFAULT_SELECTION, DEFAULT_N_POINTS)
    assert [p["frame"] for p in sel] == list(range(35, 55))
    assert len(sel) == 20


def test_omitted_selection_and_n_points_use_s1_defaults(seg01):
    points, plane = seg01
    r = registry.run("traj_1_2", points, plane, {"frame_size": [960, 600]})
    assert r["config"]["selection"] == "flight_run_drop"
    assert r["config"]["n_points"] == 20
    assert r["status"] == "ok"
    assert contract.validate(r) == []


# --- arc_2d on real seg01 data ----------------------------------------------

@pytest.fixture(scope="module")
def seg01():
    if not (CLIP_DIR / "tracks.json").is_file():
        pytest.skip("parent cached artifacts not present on this machine")
    from test_bench import analyze as A
    from dog_diving import trajectory
    records, _ = A.load_cached_records(CLIP_DIR / "tracks.json", model_sha=MODEL_SHA)
    points = trajectory.assemble(records)
    plane = json.loads(PLANE.read_text(encoding="utf-8"))
    return points, plane


def test_arc_2d_valid_and_deterministic(seg01):
    points, plane = seg01
    cfg = {"selection": "all", "n_points": "all", "frame_size": [960, 600]}
    r1 = registry.run("arc_2d", points, plane, cfg)
    r2 = registry.run("arc_2d", points, plane, cfg)
    assert r1["status"] == "ok"
    assert r1["distance_in"] > 0
    assert contract.validate(r1) == []
    assert r1 == r2


def test_arc_2d_sweep_n_points(seg01):
    points, plane = seg01
    for n in (4, 6, 8, 12, 20, "all"):
        r = registry.run("arc_2d", points, plane,
                         {"selection": "last_n", "n_points": n, "frame_size": [960, 600]})
        assert contract.validate(r) == []
        if n == "all":
            assert r["status"] == "ok"
        else:
            # a low n_points can legitimately fail the x-span gate (no_fit) — that
            # is a real finding the table reports, not an error.
            assert r["status"] in ("ok", "few_points", "no_fit")


def test_arc_2d_few_points(seg01):
    points, plane = seg01
    r = registry.run("arc_2d", points, plane,
                     {"selection": "last_n", "n_points": 2, "frame_size": [960, 600]})
    assert r["status"] == "few_points"


def test_arc_2d_no_calibration(seg01):
    points, _ = seg01
    r = registry.run("arc_2d", points, None,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    assert r["status"] == "no_calibration"


def test_arc_2d_emits_selected_px_and_curve_space(seg01):
    points, plane = seg01
    r = registry.run("arc_2d", points, plane,
                     {"selection": "last_n", "n_points": 8, "frame_size": [960, 600]})
    fit = r["fit"]
    assert fit["curve_space"] == "px"
    expected = [[float(p["x"]), float(p["y"])] for p in _select(points, "last_n", 8)]
    assert fit["selected_px"] == expected
    assert fit["selected_frames"] == [int(p["frame"]) for p in _select(points, "last_n", 8)]


# --- arc_2d_centerline -------------------------------------------------------

def test_arc_2d_centerline_registered():
    assert "arc_2d_centerline" in registry.list_methods()
    assert registry.get("arc_2d_centerline") is arc_2d_centerline


def test_arc_2d_centerline_valid_and_deterministic(seg01):
    points, plane = seg01
    cfg = {"selection": "all", "n_points": "all", "frame_size": [960, 600]}
    r1 = registry.run("arc_2d_centerline", points, plane, cfg)
    r2 = registry.run("arc_2d_centerline", points, plane, cfg)
    assert r1["status"] == "ok"
    assert r1["distance_in"] > 0
    assert contract.validate(r1) == []
    assert r1 == r2


def test_arc_2d_centerline_lands_on_centerline(seg01):
    """The method's promise: the scored entry sits on the pool centerline (Y == yc)."""
    import numpy as np
    from dog_diving.pool import calib, homography, lens as _lens
    points, plane = seg01
    r = registry.run("arc_2d_centerline", points, plane,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    yc = r["fit"]["centerline_yc_ft"]
    ln = calib.lens_from_document(plane)
    H = np.asarray(plane["homography"], float).reshape(3, 3)
    pxu = _lens.undistort_points(np.array([r["entry_px"]], float), ln)[0]
    XY = homography.apply_homography_inv(H, np.array([[pxu[0], pxu[1]]], float))
    assert abs(float(XY[0, 1]) - yc) < 1e-6


def test_arc_2d_centerline_differs_from_arc_2d(seg01):
    """The whole point: the centerline crossing is not the terminal point."""
    points, plane = seg01
    cfg = {"selection": "all", "n_points": "all", "frame_size": [960, 600]}
    a = registry.run("arc_2d", points, plane, cfg)
    c = registry.run("arc_2d_centerline", points, plane, cfg)
    assert a["status"] == "ok" and c["status"] == "ok"
    assert c["distance_in"] != a["distance_in"]


def test_arc_2d_centerline_few_points(seg01):
    points, plane = seg01
    r = registry.run("arc_2d_centerline", points, plane,
                     {"selection": "last_n", "n_points": 2, "frame_size": [960, 600]})
    assert r["status"] == "few_points"


def test_arc_2d_centerline_no_calibration(seg01):
    points, _ = seg01
    r = registry.run("arc_2d_centerline", points, None,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    assert r["status"] == "no_calibration"


def test_arc_2d_centerline_no_centerline_source(seg01):
    """No extent y-bounds and no corners -> the centerline is undefined -> error."""
    points, plane = seg01
    p = json.loads(json.dumps(plane))
    p["extent"] = {}
    p["plane"]["corners"] = {}
    p["plane"]["length_ft"] = None
    p["plane"]["width_ft"] = None
    r = registry.run("arc_2d_centerline", points, p,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    assert r["status"] == "error"


def test_arc_2d_centerline_centerline_from_corners(seg01):
    """Extent without y-bounds falls back to plane corners: yc == width/2."""
    points, plane = seg01
    p = json.loads(json.dumps(plane))
    p["extent"] = {"x_min": 0.0, "x_max": 35.0}  # no y bounds
    r = registry.run("arc_2d_centerline", points, p,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    assert r["status"] == "ok"
    assert abs(r["fit"]["centerline_yc_ft"] - plane["plane"]["width_ft"] / 2.0) < 1e-9


# --- traj_1_2 -----------------------------------------------------------------

def test_traj_1_2_registered():
    assert "traj_1_2" in registry.list_methods()


def test_traj_1_2_refuses_concave_up(monkeypatch):
    """The unconstrained 1.0 fit's concave-up (a < 0) parabolas never score."""
    import importlib
    mod = importlib.import_module("test_bench.scoring.traj_1_2")

    def fake(points, plane_doc, config):
        r = contract.new_result("arc_2d_centerline", config)
        r["status"] = "ok"
        r["entry_px"] = [10.0, 20.0]
        r["distance_in"] = 120.0
        r["fit"]["coeffs"] = {"a": -0.4, "b": 1.0, "c": 0.0}
        return r

    monkeypatch.setattr(mod, "arc_2d_centerline", fake)
    res = mod.traj_1_2([], None, {"n_points": 4, "selection": "last_n",
                                  "frame_size": [960, 600]})
    assert res["status"] == "no_fit"
    assert res["failure"]["code"] == "concave_up_short_arc"
    assert res["fit"]["failure"] == res["failure"]
    assert res["entry_px"] is None and res["distance_in"] is None
    assert res["method"] == "traj_1_2"
    assert contract.validate(res) == []

    legacy = mod.traj_1_2([], None, {"n_points": 4, "selection": "last_n",
                                     "frame_size": [960, 600],
                                     "fail_closed_routing": False})
    assert legacy["status"] == "no_crossing"
    assert legacy["failure"] is None
    assert "failure" not in legacy["fit"]


@pytest.mark.parametrize(
    ("n_selected", "frames", "raw_a", "expected_status", "expected_code"),
    [
        (4, [10, 11, 12, 13], -0.1, "few_points", "thin_chain"),
        (5, [20, 21, 22, 23, 24], 0.2, "few_points", "thin_chain"),
        (7, [10, 11, 12, 13, 19, 20, 21], -0.1, "few_points", "fragmented_chain"),
        (7, [1, 4, 7, 10, 13, 16, 19], 0.2, "few_points", "fragmented_chain"),
        (6, [30, 31, 32, 33, 34, 35], -0.05, "no_fit", "concave_up_short_arc"),
    ],
)
def test_traj_1_2_postfit_fail_closed_routing(
    monkeypatch, n_selected, frames, raw_a, expected_status, expected_code,
):
    """Post-fit routing classifies thin, fragmented, and concave-up failures."""
    import importlib
    mod = importlib.import_module("test_bench.scoring.traj_1_2")

    def fake(points, plane_doc, config):
        r = contract.new_result("arc_2d_centerline", config)
        r["status"] = "no_crossing"
        r["fit"]["n_selected"] = n_selected
        r["fit"]["selected_frames"] = list(frames)
        r["fit"]["coeffs"] = {"a": raw_a, "b": 1.0, "c": 0.0}
        return r

    monkeypatch.setattr(mod, "arc_2d_centerline", fake)
    res = mod.traj_1_2([], None, {"selection": "flight_run_drop", "n_points": 20,
                                  "frame_size": [960, 600]})
    assert res["status"] == expected_status
    failure = res["fit"]["failure"]
    assert res["failure"] == failure
    assert failure["code"] == expected_code
    assert failure["reason"] and failure["action"]
    assert any(failure["reason"] in w and failure["action"] in w for w in res["warnings"])
    assert contract.validate(res) == []


def test_traj_1_2_valid_sparse_n5_ok_not_blocked():
    """Valid n=5 downward-opening arc still scores ok (post-fit routing only)."""
    import numpy as np
    from dog_diving.pool import homography as _homography, lens as _lens
    from test_bench.scoring.arc_2d_centerline import _centerline_ft

    plane_path = REPO / "test-bench-11-7" / "planes" / "camera0_2026-11-20_01-44-19.pool.json"
    plane = json.loads(plane_path.read_text(encoding="utf-8"))
    yc = _centerline_ft(plane)[2]
    H = np.asarray(plane["homography"], dtype=float).reshape(3, 3)
    lens = __import__("dog_diving.pool.calib", fromlist=["lens_from_document"]).lens_from_document(plane)
    px_raw = _lens.distort_points(
        _homography.apply_homography(H, np.array([[4.0, yc], [14.0, yc]], dtype=float)), lens,
    )
    x_left, x_land = float(px_raw[0, 0]), float(px_raw[1, 0])
    line = np.cross(np.array([px_raw[0, 0], px_raw[0, 1], 1.0]),
                    np.array([px_raw[1, 0], px_raw[1, 1], 1.0]))
    xs = [x_left + t * (x_land - x_left) for t in (0.55, 0.65, 0.75, 0.85, 0.95)]
    pts = [
        {
            "frame": 10 + i,
            "x": float(x),
            "y": float(-(line[0] * x + line[2]) / line[1] + 0.002 * (x - x_land) * (x - x_left)),
            "kp_conf": 0.95,
        }
        for i, x in enumerate(xs)
    ]
    res = registry.run("traj_1_2", pts, plane,
                       {"selection": "flight_run_drop", "n_points": 20, "frame_size": [960, 600]})
    assert res["status"] == "ok"
    assert res["distance_in"] == pytest.approx(168.0, abs=0.5)
    assert res["failure"] is None
    assert "failure" not in res["fit"]
    assert contract.validate(res) == []


def test_traj_1_2_scores_down_opening_parabola(monkeypatch):
    """a > 0 (opens toward the water) keeps its score; only the label changes."""
    import importlib
    mod = importlib.import_module("test_bench.scoring.traj_1_2")

    def fake(points, plane_doc, config):
        r = contract.new_result("arc_2d_centerline", config)
        r["status"] = "ok"
        r["entry_px"] = [10.0, 20.0]
        r["distance_in"] = 120.0
        r["fit"]["coeffs"] = {"a": 0.4, "b": 1.0, "c": 0.0}
        return r

    monkeypatch.setattr(mod, "arc_2d_centerline", fake)
    res = mod.traj_1_2([], None, {"n_points": 4, "selection": "last_n",
                                  "frame_size": [960, 600]})
    assert res["status"] == "ok"
    assert res["distance_in"] == 120.0
    assert res["method"] == "traj_1_2"


def test_traj_1_2_residual_reject_opt_in(monkeypatch):
    """``resid_reject_px`` (M3/T5) rejects high-RMS fits, but only when set.

    The knob is off by default (rejected for traj_1_2 — see ROADMAP-v2.progress.md M3);
    this locks the documented behaviour so it cannot silently change.
    """
    import importlib
    mod = importlib.import_module("test_bench.scoring.traj_1_2")

    def fake(points, plane_doc, config):
        r = contract.new_result("arc_2d_centerline", config)
        r["status"] = "ok"
        r["entry_px"] = [10.0, 20.0]
        r["distance_in"] = 120.0
        r["fit"]["coeffs"] = {"a": 0.4, "b": 1.0, "c": 0.0}
        r["fit"]["rms_px"] = 30.0
        return r

    monkeypatch.setattr(mod, "arc_2d_centerline", fake)
    # default (no knob): high rms does NOT reject
    res = mod.traj_1_2([], None, {"n_points": 4, "selection": "last_n",
                                  "frame_size": [960, 600]})
    assert res["status"] == "ok"
    # knob set below rms: rejects
    res = mod.traj_1_2([], None, {"n_points": 4, "selection": "last_n",
                                  "frame_size": [960, 600], "resid_reject_px": 10})
    assert res["status"] == "no_crossing"
    assert res["distance_in"] is None
    # knob set above rms: keeps
    res = mod.traj_1_2([], None, {"n_points": 4, "selection": "last_n",
                                  "frame_size": [960, 600], "resid_reject_px": 50})
    assert res["status"] == "ok"
    assert res["distance_in"] == 120.0


# --- traj_time_2d (M6 / T3) --------------------------------------------------

def test_traj_time_2d_registered():
    assert "traj_time_2d" in registry.list_methods()
    assert registry.get("traj_time_2d").__name__ == "traj_time_2d"


def test_traj_time_2d_valid_and_deterministic(seg01):
    points, plane = seg01
    cfg = {"selection": "all", "n_points": "all", "frame_size": [960, 600]}
    r1 = registry.run("traj_time_2d", points, plane, cfg)
    r2 = registry.run("traj_time_2d", points, plane, cfg)
    assert r1["status"] == "ok"
    assert r1["distance_in"] > 0
    assert contract.validate(r1) == []
    assert r1 == r2


def test_traj_time_2d_lands_on_centerline(seg01):
    """The method's promise: the scored entry sits on the pool centerline (Y == yc)."""
    import numpy as np
    from dog_diving.pool import calib, homography, lens as _lens
    points, plane = seg01
    r = registry.run("traj_time_2d", points, plane,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    assert r["status"] == "ok"
    yc = r["fit"]["centerline_yc_ft"]
    ln = calib.lens_from_document(plane)
    H = np.asarray(plane["homography"], float).reshape(3, 3)
    pxu = _lens.undistort_points(np.array([r["entry_px"]], float), ln)[0]
    XY = homography.apply_homography_inv(H, np.array([[pxu[0], pxu[1]]], float))
    assert abs(float(XY[0, 1]) - yc) < 1e-6


def test_traj_time_2d_few_points(seg01):
    points, plane = seg01
    r = registry.run("traj_time_2d", points, plane,
                     {"selection": "last_n", "n_points": 2, "frame_size": [960, 600]})
    assert r["status"] == "few_points"


def test_traj_time_2d_no_calibration(seg01):
    points, _ = seg01
    r = registry.run("traj_time_2d", points, None,
                     {"selection": "all", "n_points": "all", "frame_size": [960, 600]})
    assert r["status"] == "no_calibration"


def test_traj_time_2d_emits_selected_px_and_curve_space(seg01):
    points, plane = seg01
    r = registry.run("traj_time_2d", points, plane,
                     {"selection": "last_n", "n_points": 8, "frame_size": [960, 600]})
    fit = r["fit"]
    assert fit["curve_space"] == "px"
    expected = [[float(p["x"]), float(p["y"])] for p in _select(points, "last_n", 8)]
    assert fit["selected_px"] == expected
    assert fit["selected_frames"] == [int(p["frame"]) for p in _select(points, "last_n", 8)]
    # the time-domain fit coefficients are x(t), y(t) quadratics, not a y(x) parabola
    assert set(fit["coeffs"]) == {"t_ref", "x", "y"}
