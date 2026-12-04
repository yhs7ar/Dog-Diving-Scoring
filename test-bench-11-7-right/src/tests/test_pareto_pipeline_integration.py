"""S6 end-to-end 83-clip regression and Pareto gate test suite (read-only).

Verifies on the real 83-clip / 45-jump corpus:
1. Legacy ``last_n`` control invariance (0.0 in diff vs ``out/prebake/ab/e5_ctl.csv``).
2. Adopted ``flight_run_drop, n=20`` + ``I9`` fail-closed routing via ``configs/pipeline_v2.json``.
3. Two-view ``prefer_cam0`` handoff (I7) and opt-in ``X_0(Y)=X_1(Y)`` triangulation (I1).
4. Single-view review flagging (I15b) and in-memory ``model_sha`` provenance (I13).
"""
from __future__ import annotations

import copy
import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))

import cli_run  # noqa: E402
from dog_diving import trajectory  # noqa: E402
from test_bench import ingest, manifest, suite  # noqa: E402
from test_bench.deselection import features  # noqa: E402
from test_bench.scoring import contract, registry, two_view  # noqa: E402

ANALYZED_ROOT = PROJECT_ROOT / "analyzed-clips"
CTL_CSV = PROJECT_ROOT / "out" / "prebake" / "ab" / "e5_ctl.csv"
PIPELINE_V2_CFG = PROJECT_ROOT / "configs" / "pipeline_v2.json"
WINDOWS: tuple[int | str, ...] = (4, 6, 8, 12, 20, "all")
ZERO_SCORE_CLIPS = frozenset({
    "190832_camera1",
    "193524_camera0",
    "194259_camera1",
    "200306_camera0",
})


@pytest.fixture(scope="module")
def suite_83_corpus() -> dict:
    """Load the 83-clip suite corpus and e5_ctl baseline read-only."""
    if not ANALYZED_ROOT.is_dir() or not CTL_CSV.is_file():
        pytest.skip("analyzed-clips/ or out/prebake/ab/e5_ctl.csv not present")

    with CTL_CSV.open("r", encoding="utf-8", newline="") as fh:
        ctl_map = {(r["clip"], r["n_points"]): r for r in csv.DictReader(fh)}

    clip_ids = sorted({cid for cid, _ in ctl_map})
    assert len(clip_ids) == 83

    clips: list[dict] = []
    by_id: dict[str, dict] = {}
    planes_map: dict[str, dict] = {}
    for cid in clip_ids:
        cdir = ANALYZED_ROOT / cid
        man = manifest.read_manifest(cdir)
        records = manifest.read_json(cdir / "detections.json")
        gt = manifest.read_json(cdir / "ground_truth.json")
        plane_doc = manifest.clip_plane(man)
        assert plane_doc is not None, f"missing plane for {cid}"
        frame_size = [int(man["meta"]["width"]), int(man["meta"]["height"])]
        clip_entry = {
            "clip_id": cid,
            "points": trajectory.assemble(records),
            "plane_doc": plane_doc,
            "gt": gt,
            "frame_size": frame_size,
        }
        clips.append(clip_entry)
        planes_map[cid] = plane_doc
        by_id[cid] = {**clip_entry, "manifest": man, "records": records}

    return {
        "clip_ids": clip_ids,
        "clips": clips,
        "by_id": by_id,
        "ctl_map": ctl_map,
        "planes_map": planes_map,
    }


def test_legacy_last_n_control_invariance(suite_83_corpus: dict) -> None:
    """Explicit legacy last_n reproduces e5_ctl.csv with 0.0 in error and 378 ok cells."""
    ctl_map = suite_83_corpus["ctl_map"]
    max_abs_diff = 0.0
    ok_legacy = 0
    ok_routed = 0

    for clip in suite_83_corpus["clips"]:
        cid = clip["clip_id"]
        gt_in = float(clip["gt"]["gt_in"])
        for w in WINDOWS:
            ctl = ctl_map[(cid, str(w))]
            cfg_base = {"selection": "last_n", "n_points": w, "frame_size": clip["frame_size"]}
            res_ctl = registry.run(
                "traj_1_2", clip["points"], clip["plane_doc"], {**cfg_base, "fail_closed_routing": False},
            )
            res_rt = registry.run(
                "traj_1_2", clip["points"], clip["plane_doc"], {**cfg_base, "fail_closed_routing": True},
            )
            assert res_ctl["status"] == ctl["status"], f"{cid} w={w}: {res_ctl['status']} != {ctl['status']}"
            assert (res_rt["status"] == "ok") == (res_ctl["status"] == "ok")
            if res_ctl["status"] == "ok":
                ok_legacy += 1
                ok_routed += 1
                assert res_rt["distance_in"] == pytest.approx(res_ctl["distance_in"], abs=1e-12)
                abs_err = abs(float(res_ctl["distance_in"]) - gt_in)
                max_abs_diff = max(max_abs_diff, abs(abs_err - float(ctl["base_in"])))

    assert ok_legacy == 378
    assert ok_routed == 378
    assert max_abs_diff == pytest.approx(0.0, abs=1e-12)


def test_adopted_flight_run_drop_n20_and_i9_fail_closed(suite_83_corpus: dict) -> None:
    """pipeline_v2.json achieves S1 Pareto targets and I9 routes all 9 failures cleanly."""
    cfg = json.loads(PIPELINE_V2_CFG.read_text(encoding="utf-8"))
    assert cfg["method"] == "traj_1_2"
    assert cfg["selection"] == "flight_run_drop"
    assert cfg["n_points"] == 20
    assert cfg["two_view"] == "prefer_cam0"
    assert cfg["fail_closed_routing"] is True
    assert suite.default_config("traj_1_2") == {
        "method": "traj_1_2",
        "selection": "poly_t_inliers",
        "n_points": 20,
        "takeoff_prior": True,
        "fail_closed_routing": True,
    }

    res = suite.run_suite(suite_83_corpus["clips"], cfg["methods"])
    vs_gt = res["M1"]["vs_gt"]
    vs_judge = res["M1"]["vs_judge"]
    assert vs_gt["n_total"] == 83
    assert vs_gt["n_ok"] >= 74
    assert vs_gt["mean"] <= 14.20
    assert vs_gt["le_6_in"] >= 25
    assert vs_judge["mean"] <= 17.75

    silent_no_crossing = 0
    failed_ids: set[str] = set()
    for row in res["rows"]:
        score = row["runs"][0]["score"]
        assert contract.validate(score) == []
        if score["status"] == "no_crossing":
            silent_no_crossing += 1
        if score["status"] != "ok":
            failed_ids.add(row["clip_id"])
            assert score["status"] in ("few_points", "no_fit")
            assert score["distance_in"] is None
            failure = score.get("failure")
            assert isinstance(failure, dict) and score["fit"].get("failure") == failure
            assert failure["code"] in ("thin_chain", "fragmented_chain", "concave_up_short_arc")
            assert failure["reason"] and failure["action"]

    assert silent_no_crossing == 0
    assert len(failed_ids) == 83 - vs_gt["n_ok"]
    assert ZERO_SCORE_CLIPS <= failed_ids


def test_two_view_prefer_cam0_and_i1_triangulation(suite_83_corpus: dict) -> None:
    """Two-view prefer_cam0 and I1 triangulation pass Pareto error/coverage gates."""
    res = suite.run_suite(suite_83_corpus["clips"], [suite.default_config("traj_1_2")])
    jmp = res["jump"]
    assert jmp["n_jumps"] == 45
    assert jmp["n_ok"] >= 42
    assert jmp["n_both_ok"] == 32
    assert jmp["n_only_cam0_ok"] == 8
    assert jmp["n_only_cam1_ok"] == 2
    assert jmp["n_none_ok"] == 3
    assert jmp["vs_gt0"]["mean"] <= 8.95
    assert jmp["vs_gt0"]["le_6_in"] >= 23
    assert jmp["vs_judge"]["mean"] <= 16.35
    for j in jmp["jumps"]:
        if j["status"] != "ok":
            assert j["resolved_by"] == "fail_closed"
            assert j["distance_in"] is None
            assert isinstance(j["score"].get("failure"), dict)

    by_jump_ok: dict[str, set[str]] = {}
    for row in res["rows"]:
        if row["runs"][0]["score"]["status"] == "ok":
            by_jump_ok.setdefault(two_view.jump_id_of(row["clip_id"]), set()).add(
                two_view.camera_of(row["clip_id"])
            )
    both_ok_jids = {jid for jid, cams in by_jump_ok.items() if cams == {"camera0", "camera1"}}
    assert len(both_ok_jids) == 32

    jmp_i1 = suite.summarize_jumps(
        res["rows"], policy="prefer_cam0_or_i1_cam1",
        planes=suite_83_corpus["planes_map"], triangulate_y=True,
    )
    tri_errors = [
        j["gt0_error_in"] for j in jmp_i1["jumps"]
        if j["jump_id"] in both_ok_jids
        and j["resolved_by"] == "i1_triangulation"
        and (j["score"].get("triangulation") or {}).get("n_roots") == 1
    ]
    assert len(tri_errors) == 32
    assert sum(tri_errors) / len(tri_errors) <= 7.0


def test_i15b_single_view_flag_and_i13_provenance(suite_83_corpus: dict) -> None:
    """I15b flags >=75% of deselections in <=12% slots; I13 resolves all 83 model_sha."""
    by_jump: dict[str, dict[str, dict]] = {}
    for cid, clip in suite_83_corpus["by_id"].items():
        by_jump.setdefault(two_view.jump_id_of(cid), {})[two_view.camera_of(cid)] = clip

    assert len(by_jump) == 45
    paired = {jid: cams for jid, cams in by_jump.items() if "camera0" in cams and "camera1" in cams}
    assert len(paired) == 38

    total_slots, flagged_slots, flagged_desel = 0, 0, 0
    total_desel = sum(
        1 for c in suite_83_corpus["by_id"].values()
        for r in c["records"] if r.get("deselected") is True
    )
    for cams in paired.values():
        r0, r1 = cams["camera0"]["records"], cams["camera1"]["records"]
        sv = features.compute_single_view_flags(r0, r1)
        total_slots += sv["n_slots"]
        flagged_slots += sv["n_single_view"]
        for orig, ann in ((r0, sv["cam0_records"]), (r1, sv["cam1_records"])):
            assert [bool(x.get("accepted")) for x in orig] == [bool(x.get("accepted")) for x in ann]
            assert [bool(x.get("deselected")) for x in orig] == [bool(x.get("deselected")) for x in ann]
            flagged_desel += sum(
                1 for x in ann
                if x.get("single_view_flag") is True and x.get("tailset") is not None and x.get("deselected") is True
            )

    assert flagged_slots / total_slots <= 0.12
    assert flagged_desel / total_desel >= 0.75

    for cid, clip in suite_83_corpus["by_id"].items():
        man_copy = copy.deepcopy(clip["manifest"])
        ingest.populate_detections_provenance(man_copy, ANALYZED_ROOT / cid)
        assert man_copy["detections"].get("model_sha") is not None, f"null model_sha for {cid}"
        prov = suite.clip_provenance(man_copy, clip["plane_doc"], clip["gt"])
        assert prov["model_sha"] is not None
        assert suite.is_stale(prov, man_copy, clip["plane_doc"], clip["gt"]) is False


def test_cli_run_suite_pipeline_v2_dry_run(tmp_path: Path) -> None:
    """Headless CLI ``run-suite`` executes pipeline_v2 on a temporary clip copy."""
    if not ANALYZED_ROOT.is_dir():
        pytest.skip("analyzed-clips/ not present")

    sample_ids = ("190453_camera0", "190453_camera1", "190321_camera0", "190321_camera1")
    tmp_root = tmp_path / "analyzed-clips"
    for cid in sample_ids:
        src_dir = ANALYZED_ROOT / cid
        if not src_dir.is_dir():
            pytest.skip(f"{cid} not present under analyzed-clips/")
        dst_dir = tmp_root / cid
        dst_dir.mkdir(parents=True)
        for fname in ("manifest.json", "meta.json", "detections.json", "ground_truth.json"):
            src_file = src_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, dst_dir / fname)

    rc = cli_run.main(["run-suite", "--config", str(PIPELINE_V2_CFG), "--root", str(tmp_root)])
    assert rc == 0

    result_files = list((tmp_root / "results").glob("*.json"))
    assert len(result_files) == 1
    doc = json.loads(result_files[0].read_text(encoding="utf-8"))
    assert doc["M1"]["vs_gt"]["n_total"] == 4
    assert doc["M1"]["vs_gt"]["n_ok"] == 3
    assert doc["jump"]["n_jumps"] == 2
    assert doc["jump"]["n_ok"] == 2
    by_jump = {j["jump_id"]: j for j in doc["jump"]["jumps"]}
    assert by_jump["190453"]["selected_camera"] == "camera0"
    assert by_jump["190453"]["resolved_by"] == "prefer_cam0"
    assert by_jump["190321"]["selected_camera"] == "camera1"
    assert by_jump["190321"]["resolved_by"] == "camera1_fallback"
    for cid in sample_ids:
        assert doc["provenance"][cid]["model_sha"] is not None
