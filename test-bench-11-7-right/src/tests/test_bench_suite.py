"""M6 — metrics arithmetic + suite runner.

Hand-computed fixtures for the three errors (pixel / score / judge) and the
averages, including a judge-absent clip that contributes to pixel/score but is
excluded from the judge average.  Plus a structural check that ``run_suite``
dispatches ``arc_2d`` through the registry over the real seg01 data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SRC))

from test_bench import metrics, suite  # noqa: E402

CLIP_DIR = REPO / "end-to-end-app" / "out" / "video004_right-00.00.36.812-00.00.38.328-seg01"
PLANE = REPO / "end-to-end-app" / "planes" / "plane_test-clip-video004_right.pool.json"
MODEL_SHA = "bdb7688775ee39201d4a77ef0041c7c3e9eb9202f7a5df287a11c98e80ef82e4"


# --- metric arithmetic (hand-computed) ---------------------------------------

def test_pixel_score_judge_errors():
    gt = {"x_px": 100.0, "y_px": 200.0, "gt_in": 98.0, "judge_in": 96.5, "judge_present": True}
    score = {"entry_px": [103.0, 204.0], "distance_in": 99.1}
    e = metrics.compute_errors(score, gt)
    assert e["pixel_error_px"] == pytest.approx(5.0)      # hypot(3, 4)
    assert e["score_error_in"] == pytest.approx(1.1)      # |99.1 - 98.0|
    assert e["judge_error_in"] == pytest.approx(1.5)      # |96.5 - 98.0|
    assert e["accuracy_pct"] == pytest.approx(100.0 * (1.0 - 1.1 / 98.0))


def test_score_accuracy_pct_clamps_and_nulls():
    gt = {"gt_in": 98.0}
    assert metrics.score_accuracy_pct({"distance_in": 98.0}, gt) == 100.0
    assert metrics.score_accuracy_pct({"distance_in": 49.0}, gt) == 50.0
    assert metrics.score_accuracy_pct({"distance_in": 0.0}, gt) == 0.0      # clamped
    assert metrics.score_accuracy_pct({"distance_in": 196.0}, gt) == 0.0    # clamped
    assert metrics.score_accuracy_pct({"distance_in": None}, gt) is None
    assert metrics.score_accuracy_pct({"distance_in": 98.0}, {}) is None
    assert metrics.score_accuracy_pct({"distance_in": 98.0}, {"gt_in": 0.0}) is None


def test_judge_absent_is_null_and_still_comparable():
    gt = {"x_px": 100.0, "y_px": 200.0, "gt_in": 98.0, "judge_present": False}
    score = {"entry_px": [100.0, 200.0], "distance_in": 98.0}
    e = metrics.compute_errors(score, gt)
    assert e["pixel_error_px"] == 0.0
    assert e["score_error_in"] == 0.0
    assert e["judge_error_in"] is None
    assert e["accuracy_pct"] == 100.0


def test_mean_ignores_none():
    assert metrics.mean([2.0, 4.0, None]) == pytest.approx(3.0)
    assert metrics.mean([None, None]) is None
    assert metrics.mean([]) is None


# --- suite -------------------------------------------------------------------

def test_default_config():
    assert suite.default_config() == {
        "method": "traj_1_2",
        "selection": "poly_t_inliers",
        "n_points": 20,
        "takeoff_prior": True,
        "fail_closed_routing": True,
    }
    assert suite.default_config("arc_2d")["method"] == "arc_2d"


def test_grid_configs():
    cfgs = suite.grid_configs([4, 8], ["last_n", "all"])
    assert len(cfgs) == 4
    assert {c["n_points"] for c in cfgs} == {4, 8}
    assert {c["selection"] for c in cfgs} == {"last_n", "all"}
    assert {c["method"] for c in cfgs} == {"arc_2d"}


def test_grid_configs_multi_method():
    cfgs = suite.grid_configs([4], ["all"], methods=["arc_2d", "arc_3d"])
    assert len(cfgs) == 2
    assert {c["method"] for c in cfgs} == {"arc_2d", "arc_3d"}
    # a lone string is accepted too
    assert suite.grid_configs([4], ["all"], methods="arc_2d")[0]["method"] == "arc_2d"


@pytest.fixture(scope="module")
def seg01():
    if not (CLIP_DIR / "tracks.json").is_file():
        pytest.skip("parent cached artifacts not present on this machine")
    from test_bench import analyze as A
    from dog_diving import trajectory
    records, _ = A.load_cached_records(CLIP_DIR / "tracks.json", model_sha=MODEL_SHA)
    return trajectory.assemble(records), json.loads(PLANE.read_text(encoding="utf-8"))


def test_run_suite_dispatch_and_average(seg01):
    points, plane = seg01
    gt = {"x_px": 532.8985, "y_px": 311.032, "gt_in": 98.0, "judge_in": 96.5, "judge_present": True}
    clips = [{"clip_id": "seg01", "points": points, "plane_doc": plane,
              "gt": gt, "frame_size": [960, 600]}]
    res = suite.run_suite(clips, [{"method": "arc_2d", "n_points": "all", "selection": "all"}])
    assert len(res["rows"]) == 1
    run = res["rows"][0]["runs"][0]
    assert run["score"]["status"] == "ok"
    assert isinstance(run["pixel_error_px"], float)
    assert isinstance(run["score_error_in"], float)
    assert isinstance(run["judge_error_in"], float)
    assert isinstance(run["accuracy_pct"], float)
    assert res["averages"]["per_method"]["arc_2d"]["pixel_error_px"] == pytest.approx(run["pixel_error_px"])
    assert res["averages"]["overall"]["judge_error_in"] == pytest.approx(run["judge_error_in"])
    assert res["averages"]["overall"]["accuracy_pct"] == pytest.approx(run["accuracy_pct"])
    assert res["M1"]["vs_gt"]["label"] == "M1"
    assert res["M1"]["vs_judge"]["mean"] == pytest.approx(run["vs_judge_in"])
    assert res["M2"]["vs_gt"]["label"] == "M2"
    assert res["jump"]["vs_judge"]["label"] == "jump"


def test_run_suite_judge_absent_average(seg01):
    points, plane = seg01
    gt_no_judge = {"x_px": 532.8985, "y_px": 311.032, "gt_in": 98.0, "judge_present": False}
    clips = [{"clip_id": "seg01", "points": points, "plane_doc": plane,
              "gt": gt_no_judge, "frame_size": [960, 600]}]
    res = suite.run_suite(clips, [{"method": "arc_2d", "n_points": "all", "selection": "all"}])
    assert res["averages"]["overall"]["judge_error_in"] is None  # no judge anywhere
    assert res["averages"]["overall"]["score_error_in"] is not None


# --- provenance / invalidation (#1) ------------------------------------------

def test_clip_provenance_and_stale():
    man = {"detections": {"model_sha": "m1"}}
    plane = {"setup_id": "s1"}
    gt = {"updated": "t1"}
    prov = suite.clip_provenance(man, plane, gt)
    assert prov == {"model_sha": "m1", "plane_setup_id": "s1", "gt_updated": "t1",
                    "excluded_frames": []}
    # unchanged -> fresh
    assert suite.is_stale(prov, man, plane, gt) is False
    # re-place GT (new updated timestamp)
    assert suite.is_stale(prov, man, plane, {"updated": "t2"}) is True
    # re-assign plane (new setup_id)
    assert suite.is_stale(prov, man, {"setup_id": "s2"}, gt) is True
    # re-detect with a different model
    assert suite.is_stale(prov, {"detections": {"model_sha": "m2"}}, plane, gt) is True
    # deselect a detection (new excluded_frames)
    assert suite.is_stale(prov, {**man, "excluded_frames": [5]}, plane, gt) is True
    # missing / empty recorded provenance is conservatively stale
    assert suite.is_stale(None, man, plane, gt) is True
    assert suite.is_stale({}, man, plane, gt) is True


def test_provenance_nulls():
    man = {"detections": {}}
    prov = suite.clip_provenance(man, None, None)
    assert prov == {"model_sha": None, "plane_setup_id": None, "gt_updated": None,
                    "excluded_frames": []}


def test_model_sha_provenance_from_tracks_and_real_clip(tmp_path, monkeypatch):
    from test_bench import ingest, manifest

    out_root = tmp_path / "out"
    tdir = out_root / "live_jump_clipX"
    tdir.mkdir(parents=True)
    clip_sha = "ab" * 32
    model_sha = "cd" * 32
    (tdir / "tracks.json").write_text(json.dumps({
        "version": 4,
        "clip_id": "live_jump_clipX",
        "entries": {
            "e1": {
                "key": {"clip_sha": clip_sha, "model_sha": model_sha},
                "model_sha": model_sha,
                "records": [{"frame": 5, "tailset": [200.0, 300.0, 0.9], "accepted": True}],
            }
        },
    }), encoding="utf-8")

    monkeypatch.setattr(ingest, "_tracks_roots", lambda: (out_root,))
    ingest._TRACKS_CACHE.clear()
    try:
        man = manifest.new_manifest(
            "clipX",
            source={"sha256": clip_sha, "filename": "live_jump_clipX.mp4", "kind": "mp4"},
            meta={"width": 960, "height": 600},
        )
        cdir = tmp_path / "analyzed-clips" / "clipX"
        cdir.mkdir(parents=True)
        ingest.populate_detections_provenance(man, cdir)
        assert man["detections"]["model_sha"] == model_sha

        plane = {"setup_id": "cam0_setup"}
        gt = {"updated": "2026-11-26T00:00:00Z"}
        prov = suite.clip_provenance(man, plane, gt)
        assert prov["model_sha"] == model_sha
        assert suite.is_stale(prov, man, plane, gt) is False
    finally:
        ingest._TRACKS_CACHE.clear()


def test_real_clip_provenance_in_memory():
    from test_bench import ingest, manifest

    project_root = Path(__file__).resolve().parents[2]
    cdir = project_root / "analyzed-clips" / "190321_camera0"
    if not cdir.is_dir():
        pytest.skip("analyzed-clips not present on this host")
    man = manifest.read_manifest(cdir)
    ingest.populate_detections_provenance(man, cdir)
    assert man["detections"]["model_sha"] is not None
    plane = manifest.clip_plane(man)
    gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
    prov = suite.clip_provenance(man, plane, gt)
    assert prov["model_sha"] == man["detections"]["model_sha"]
    assert suite.is_stale(prov, man, plane, gt) is False


def test_dual_vs_gt_and_vs_judge_reporting():
    from test_bench.scoring import contract

    def _ok(d_in: float) -> dict:
        r = contract.new_result("traj_1_2", {"selection": "flight_run_drop", "n_points": 20})
        r["status"] = "ok"
        r["distance_in"] = d_in
        r["distance_ft"] = d_in / 12.0
        r["entry_px"] = [400.0, 300.0]
        return r

    def _fail() -> dict:
        r = contract.new_result("traj_1_2", {"selection": "flight_run_drop", "n_points": 20})
        r["status"] = "no_fit"
        return r

    rows = [
        {"clip_id": "j1_camera0", "gt": {"gt_in": 200.0, "judge_in": 205.0, "judge_present": True},
         "runs": [{"method": "traj_1_2", **metrics.compute_errors(_ok(202.0), {"gt_in": 200.0, "judge_in": 205.0, "judge_present": True}), "score": _ok(202.0)}]},
        {"clip_id": "j1_camera1", "gt": {"gt_in": 204.0, "judge_in": 205.0, "judge_present": True},
         "runs": [{"method": "traj_1_2", **metrics.compute_errors(_ok(220.0), {"gt_in": 204.0, "judge_in": 205.0, "judge_present": True}), "score": _ok(220.0)}]},
        {"clip_id": "j2_camera0", "gt": {"gt_in": 180.0, "judge_in": 181.0, "judge_present": True},
         "runs": [{"method": "traj_1_2", **metrics.compute_errors(_ok(185.0), {"gt_in": 180.0, "judge_in": 181.0, "judge_present": True}), "score": _ok(185.0)}]},
        {"clip_id": "j3_camera0", "gt": {"gt_in": 150.0, "judge_in": 150.0, "judge_present": True},
         "runs": [{"method": "traj_1_2", **metrics.compute_errors(_fail(), {"gt_in": 150.0, "judge_in": 150.0, "judge_present": True}), "score": _fail()}]},
    ]
    summ = suite.summarize_suite(rows)
    assert summ["M1"]["vs_gt"]["label"] == "M1"
    assert summ["M1"]["vs_gt"]["mean"] == pytest.approx((2.0 + 16.0 + 5.0) / 3.0)
    assert summ["M1"]["vs_gt"]["median"] == pytest.approx(5.0)
    assert summ["M1"]["vs_gt"]["<= 3 in"] == 1
    assert summ["M1"]["vs_gt"]["<= 6 in"] == 2
    assert summ["M1"]["vs_judge"]["mean"] == pytest.approx((3.0 + 15.0 + 4.0) / 3.0)
    assert summ["M1"]["vs_judge"]["le_3_in"] == 1
    assert summ["M1"]["vs_judge"]["le_6_in"] == 2
    assert summ["M2"]["vs_gt"]["label"] == "M2"
    assert summ["M2"]["vs_judge"]["label"] == "M2"
    assert summ["jump"]["label"] == "jump"
    assert summ["jump"]["vs_gt"]["mean"] == pytest.approx((2.0 + 5.0) / 2.0)
    assert summ["jump"]["vs_judge"]["mean"] == pytest.approx((3.0 + 4.0) / 2.0)
    assert summ["jump"]["vs_gt"]["<= 3 in"] == 1
    assert summ["jump"]["vs_gt"]["<= 6 in"] == 2
