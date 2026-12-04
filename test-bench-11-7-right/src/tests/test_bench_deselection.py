"""D1 — (A) rules: no clip ids in code, sentences carried with the verdict, shipping set measured.

The first test is ``PLAN-autodeselection.md`` §8.6: a module that names a clip is a module that
has memorised the corpus, and this stage must generalise to clips it has never seen.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))

from test_bench.deselection import rules as R  # noqa: E402
from test_bench.deselection import features as F  # noqa: E402

CLIP_LITERAL = re.compile(r"\d{6}_camera")
PKG = SRC / "test_bench" / "deselection"


# --- §8.6: no clip_id literal anywhere in the stage ---------------------------------

def test_no_clip_id_literal_in_modules():
    offenders = []
    for p in sorted(PKG.glob("*.py")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if CLIP_LITERAL.search(line):
                offenders.append(f"{p.name}:{i}")
    assert not offenders, f"clip_id literals in the deselection package: {offenders}"


# --- A3, the one rule D1 admitted ---------------------------------------------------

def _row(**kw) -> dict:
    base = {"source": "old", "accepted": True, "deselected": False,
            "x_ft": 5.0, "edge_px": 300.0, "d_center_ft": 6.0, "run_x_span_ft": 4.0,
            "run_n": 5, "body_ratio": 1.0}
    base.update(kw)
    return base


def test_a3_fires_on_centreline_fixture_run():
    d = R.a_decisions(_row(run_n=4, d_center_ft=0.4, run_x_span_ft=0.3))
    assert [x.rule for x in d] == ["A3"]
    assert d[0].feature["d_center_ft"] == 0.4
    assert d[0].as_auto("test")["sentence"] == R.RULE_SENTENCES["A3"]


@pytest.mark.parametrize("kw", [
    {"run_n": 2, "d_center_ft": 0.4, "run_x_span_ft": 0.3},   # run too short to be a fixture
    {"run_n": 6, "d_center_ft": 1.6, "run_x_span_ft": 0.3},   # off the centreline
    {"run_n": 6, "d_center_ft": 0.4, "run_x_span_ft": 2.5},   # a dog translating along X
    {"run_x_span_ft": None},                                  # no plane: rule abstains
])
def test_a3_abstains(kw):
    assert R.a_decisions(_row(**kw)) == []


def test_csv_strings_are_tolerated():
    """Feature rows reach the rules straight from ``csv.DictReader`` — strings, blanks included."""
    row = {k: str(v) for k, v in _row(run_n=4, d_center_ft=0.4, run_x_span_ft=0.3).items()}
    assert [d.rule for d in R.a_decisions(row)] == ["A3"]
    assert R.a_decisions({**row, "run_x_span_ft": ""}) == []


# --- the study's verdict is what ships ----------------------------------------------

def test_shipping_set_contains_only_measured_precision_rules():
    sig = REPO / "out" / "prebake" / "signature.json"
    if not sig.is_file():
        pytest.skip("signature study not run on this host")
    table = json.loads(sig.read_text(encoding="utf-8"))["rules"]
    for rid in R.shipping_ids():
        t = table[rid]
        assert t["precision_on_accepted"] >= 0.99, (rid, t["precision_on_accepted"])
        assert t["fires_manual"] >= 10, (rid, t["fires_manual"])
        assert not t["camera_conditional"], rid
    for rid, on in R.SHIPPING_A.items():
        assert on == table[rid]["ships"], rid


def test_every_rule_has_a_sentence():
    declared = (set(R.A_RULES) | set(R.B_RULES) | set(R.C_RULES) | set(R.R_RULES)
                | set(R.R_SET_RULES) | {"B5", "C4"})
    assert declared == set(R.RULE_SENTENCES)
    for s in R.RULE_SENTENCES.values():
        assert s.endswith(".") and len(s) > 60


# --- (B): one sentence each, and an abstain is not a rejection -----------------------

def test_b1_fires_only_on_a_tight_five_point_run():
    d = [x for x in R.b_decisions(_row(run_n=5, run_radius_px=8.0)) if x.rule == "B1"]
    assert len(d) == 1 and d[0].verdict == "reject"
    assert [x.rule for x in R.b_decisions(_row(run_n=5, run_radius_px=13.0))] == []
    assert [x.rule for x in R.b_decisions(_row(run_n=4, run_radius_px=2.0))] == []
    assert [x.rule for x in R.b_decisions(_row(run_n=9, run_radius_px=None))] == []


def test_b2_is_post_flight_only():
    assert [d.rule for d in R.b_decisions(_row(x_ft=-3.0, phase="post"))] == ["B2"]
    assert R.b_decisions(_row(x_ft=-3.0, phase="in")) == []
    assert R.b_decisions(_row(x_ft=4.0, phase="post")) == []


def test_b3_needs_span_and_clears_the_rms_bar():
    assert [d.rule for d in R.b_decisions(_row(in_span=True, d_arc_px=90.0,
                                               ref_rms_px=5.0))] == ["B3"]
    # 4 x RMS = 40 px lifts the bar above the 20 px floor
    assert R.b_decisions(_row(in_span=True, d_arc_px=25.0, ref_rms_px=10.0)) == []
    assert R.b_decisions(_row(in_span=False, d_arc_px=500.0, ref_rms_px=5.0))[0].rule == "B4"


def test_b4_abstains_and_says_so_in_the_record():
    ds = R.b_decisions(_row(in_span=False, d_arc_px=500.0, ref_rms_px=5.0))
    assert [d.verdict for d in ds] == ["abstain"]
    assert ds[0].as_auto("t")["verdict"] == "abstain"


def test_b5_collapse_keeps_one_member_and_never_empties():
    rows = [{"frame": f, "px": 100 + 0.5 * f, "py": 200.0, "d_time_px": 30 - f,
             "box_conf": 0.2} for f in range(10, 15)]
    cl = R.collapse_candidates(rows)
    assert len(cl) == 1 and cl[0]["collapsed"]
    assert cl[0]["kept_frame"] == 14                       # closest to the time path
    assert len(cl[0]["rejected_frames"]) == 4              # collapsed, never emptied
    small = R.collapse_candidates(rows[:2])
    assert not small[0]["collapsed"] and small[0]["rejected_frames"] == []


def test_b5_ignores_a_moving_track():
    """A dog crossing the frame is not a blob: consecutive members are > 12 px apart."""
    rows = [{"frame": f, "px": 100 + 40 * f, "py": 200.0, "d_time_px": 5.0, "box_conf": 0.5}
            for f in range(6)]
    assert [c for c in R.collapse_candidates(rows) if c["collapsed"]] == []


# --- reference: exactly three fits, and absence is absence ---------------------------
def _recs(n: int = 20) -> list[dict]:
    return [{"frame": f, "accepted": True, "tailset": [100.0 + 20 * f, 400.0 - 1.5 * f, 0.9]}
            for f in range(n)]


def test_three_fit_budget_and_rejections():
    from test_bench.deselection import reference as REF
    tf = REF.three_fit(_recs(), (1920, 1080), rejected_frames={5, 6},
                       kept=[{"frame": 7, "x": 250.0, "y": 300.0}])
    assert tf.n_fits <= REF.MAX_FITS
    assert (tf.n_rejected, tf.n_kept_new) == (2, 1)
    assert tf.ref0 is not None and tf.ref1 is not None and tf.ref2 is not None


def test_reference_absent_when_the_clip_cannot_support_a_fit():
    from test_bench.deselection import reference as REF
    tf = REF.three_fit(_recs(2), (1920, 1080))
    assert tf.ref0 is None and tf.ref1 is None and tf.ref2 is None
    assert "ref0_absent" in tf.notes


# --- (C): the keep-gate's sentence, and the fill it is allowed to make ----------------

def _cand(**kw) -> dict:
    row = {"frame": 10, "d_time_px": 3.0, "dt_bracket": 4, "bracket_dx_px": 40.0,
           "d_arc_px": 2.0, "in_span": True}
    row.update(kw)
    return row


def test_c1_keeps_only_inside_the_bracket_and_its_x_guard():
    assert R.c1(_cand()).verdict == "keep"
    assert R.c1(_cand(d_time_px=25.0)) is None          # too far from the path
    assert R.c1(_cand(dt_bracket=9)) is None            # bracket too wide in time
    # a static object and a real point 5 px apart in x are not a flight
    assert R.c1(_cand(bracket_dx_px=5.0)) is None
    assert R.c1({"frame": 1}) is None                   # a keep is never inferred


def test_c2_is_off_by_default_and_needs_the_span():
    assert R.c2(_cand(d_arc_px=3.0)).verdict == "keep"
    assert R.c2(_cand(in_span=False)) is None
    assert R.c2(_cand(d_arc_px=6.0)) is None
    d = R.c_decision(_cand(d_time_px=25.0, d_arc_px=6.0), {"C1": {}})
    assert (d.rule, d.verdict) == ("C4", "reject")      # the else-branch, not a knob


def test_c5_keeps_only_on_the_anchor_pair_and_its_x_guard():
    """C5's anchor is (first surviving accepted point → operator GT landing), not a bracket."""
    assert R.c5(_cand(d_anchor_px=6.0, anchor_dx_px=80.0)).verdict == "keep"
    assert R.c5(_cand(d_anchor_px=25.0, anchor_dx_px=80.0)) is None    # off the anchor line
    assert R.c5(_cand(d_anchor_px=6.0, anchor_dx_px=5.0)) is None      # not a flight in x
    assert R.c5({"frame": 10, "anchor_dx_px": 80.0}) is None           # no GT ⇒ no keep
    # enabled alone it is a keep; not in the config it falls through to the C4 default
    assert R.c_decision(_cand(d_anchor_px=6.0, anchor_dx_px=80.0),
                        {"C5": {}}).rule == "C5"
    assert R.c_decision(_cand(d_anchor_px=6.0, anchor_dx_px=80.0, d_time_px=25.0),
                        {"C1": {}}).rule == "C4"


def test_anchor_line_interpolates_first_point_to_ground_truth():
    from test_bench.deselection import features as F
    acc = [{"frame": 10, "x": 100.0, "y": 100.0}, {"frame": 50, "x": 500.0, "y": 300.0}]
    gt = (30, 300.0, 100.0)
    d, span, dx = F._anchor_line(acc, 20, 200.0, 100.0, gt)   # midpoint of the anchors
    assert d == pytest.approx(0.0) and span == 20 and dx == pytest.approx(200.0)
    assert F._anchor_line(acc, 5, 200.0, 100.0, gt)[0] is None       # before the first point
    assert F._anchor_line(acc, 40, 200.0, 100.0, gt)[0] is None      # after the landing
    assert F._anchor_line(acc, 20, 200.0, 100.0, None) == (None, None, None)
    assert F._anchor_line([], 20, 200.0, 100.0, gt) == (None, None, None)
    assert F._anchor_line(acc, 20, 200.0, 100.0, (10, 300.0, 100.0))[0] is None  # GT at/behind start


def test_a_keep_fills_an_empty_row_and_never_touches_a_deselected_one(tmp_path):
    """The write may fill a null-keypoint row; it may not re-accept a human deselection."""
    from test_bench.deselection import apply as A
    empty = {"frame": 1, "nose": None, "tailset": None, "box_conf": None, "track_id": None,
             "accepted": False}
    filled = dict(empty, nose=[1.0, 2.0, 0.9], tailset=[3.0, 4.0, 0.9], box_conf=0.4,
                  accepted=True, source=A.RAW_SOURCE,
                  auto={"verdict": "keep", "rule": "C1", "sentence": "s", "config_id": "t"})
    A._check_precedence([empty], [filled], "clip")       # allowed
    human = dict(empty, deselected=True)
    with pytest.raises(A.PrebakeContractError):
        A._check_precedence([human], [dict(filled, deselected=True)], "clip")
    with pytest.raises(A.PrebakeContractError):          # unlabelled re-acceptance
        A._check_precedence([empty], [dict(filled, auto=None)], "clip")
    with pytest.raises(A.PrebakeContractError):          # a row may not appear from nowhere
        A._check_precedence([empty], [empty, dict(filled, frame=7)], "clip")


# --- the D2 verdict is what ships ----------------------------------------------------

def test_b_old_row_rules_ship_off_after_the_failed_gate():
    """D2 measured 8.63% accepted removal against a 2% bar; nothing may quietly re-enable it."""
    assert R.SHIPPING_B == {"B1": False, "B2": False, "B3": False, "B4": False, "B5": True}
    assert not any(R.SHIPPING_B[k] for k in ("B1", "B2", "B3", "B4"))


# --- (R): E3's knobs, both OFF, each sentence true of the code it ships with -------------

def _r(**kw) -> dict:
    row = {"frame": 20, "v_x_px": 4.0, "v_x_dev_px": 2.0, "v_y_px": 1.0,
           "trend_px": -8.0, "apex_side": "post"}
    row.update(kw)
    return row


def test_r1_fires_only_against_the_clip_trend_and_its_bar():
    # trend is leftward (-8 px/frame); a +18 px/frame deviation moves right ⇒ a reversal
    d = R.r1(_r(v_x_dev_px=18.0))
    assert d is not None and (d.rule, d.verdict) == ("R1", "reject")
    assert d.feature["form"] == "window" and d.feature["threshold"] == 15.0
    assert R.r1(_r(v_x_dev_px=-18.0)) is None          # with the trend, however fast
    assert R.r1(_r(v_x_dev_px=15.0)) is None           # the bar is strict
    assert R.r1(_r(v_x_dev_px=0.0)) is None
    assert R.r1(_r(v_x_dev_px=None)) is None           # no step into the row
    assert R.r1(_r(trend_px=None)) is None             # no clip trend, no sign to oppose


def test_r1_form_step_reads_the_raw_step():
    """``form='step'`` is E2's declared-primary R1: the step itself, not its window deviation."""
    assert R.r1(_r(v_x_px=20.0, v_x_dev_px=0.0), form="step") is not None
    assert R.r1(_r(v_x_px=20.0, v_x_dev_px=0.0)) is None
    with pytest.raises(ValueError):
        R.r1(_r(), form="median")


def test_r2_needs_the_side_and_the_sign_the_sentence_forbids():
    assert R.r2(_r(apex_side="pre", v_y_px=14.0)) is not None      # falling before the apex
    assert R.r2(_r(apex_side="post", v_y_px=-14.0)) is not None    # climbing after it
    assert R.r2(_r(apex_side="pre", v_y_px=-14.0)) is None         # rising before = the flight
    assert R.r2(_r(apex_side="post", v_y_px=14.0)) is None         # descending after = the dive
    assert R.r2(_r(apex_side="pre", v_y_px=10.0)) is None          # the bar is strict
    assert R.r2(_r(apex_side=None, v_y_px=90.0)) is None           # no apex ⇒ no side ⇒ abstain
    assert R.r2(_r(v_y_px=None)) is None


def test_r_sentences_are_stored_verbatim():
    ds = R.r_decisions(_r(v_x_dev_px=18.0, apex_side="pre", v_y_px=14.0))
    assert [d.rule for d in ds] == ["R1", "R2"]
    for d in ds:
        assert d.as_auto("t")["sentence"] == R.RULE_SENTENCES[d.rule]


def test_r_rules_ship_off_and_a_config_may_still_enable_them():
    assert R.SHIPPING_R == {"R1": False, "R2": False, "R3": False, "R4": False, "R5": False}
    from test_bench.deselection import apply as A
    cfg = A.PrebakeConfig.from_dict({"config_id": "t",
                                     "rules": {"R1": {}, "R2": {"t_y_px": 8.0}}})
    assert cfg.enabled() == ("R1", "R2")
    assert A._knobs("R1", cfg)["t_px"] == 15.0         # default knob survives an empty override
    assert A._knobs("R2", cfg)["t_y_px"] == 8.0        # a config override wins
    assert A.decide_row(_r(v_x_dev_px=18.0), cfg).rule == "R1"


def test_step_features_come_from_consecutive_keypoint_rows():
    from test_bench.deselection import features as F
    recs = [{"frame": f, "accepted": True,
             "tailset": [400.0 - 10.0 * f, 300.0 - 5.0 * f, 0.9]} for f in range(6)]
    ctx = F.build_context("c", "camera0", recs, None, (960, 600))
    row = F.features_for(recs[2], ctx, "old")
    assert row["trend_px"] == pytest.approx(-10.0)
    assert (row["v_x_px"], row["v_y_px"]) == (pytest.approx(-10.0), pytest.approx(-5.0))
    assert row["v_x_dev_px"] == pytest.approx(0.0)
    assert row["apex_side"] in ("pre", "post")
    first = F.features_for(recs[0], ctx, "old")
    assert first["v_x_px"] is None and R.r1(first) is None   # nothing "into" the first row

# --- R3 (trainer) and R4 (one body per frame) — E4 --------------------------------

def _s(**kw) -> dict:
    """A row carrying a run that is stationary, long, behind the dock, and dry (R3's four)."""
    row = {"frame": 10, "run_dur_s": 1.0, "run_world_span_ft": 0.4, "run_radius_px": 3.0,
           "run_all_behind": True, "run_reaches_water": False}
    row.update(kw)
    return row


def test_r3_world_form_is_the_plan_sentence_and_fires_under_the_bar():
    d = R.r3(_s())
    assert d is not None and d.rule == "R3" and d.verdict == "reject"
    assert d.as_auto("t")["sentence"] == R.RULE_SENTENCES["R3"]
    assert d.feature["form"] == "world" and d.feature["bar"] == 0.5
    assert d.feature["unit"] == "ft"


def test_r3_world_form_cannot_fire_on_the_measured_static_trainer():
    """E1's calibration: a genuinely static blob spans 1.723 ft in world x over 1.00 s
    (``out/prebake/E4_stationary_chains.json``, the 10-row trainer chain) — 3.4x the 0.5 ft
    bar, so the plan's world sentence abstains on the very object it names."""
    assert R.r3(_s(run_world_span_ft=1.723)) is None
    # the same run read in image px (2.9 px radius over 1.00 s) is inside the 20 px bar
    d = R.r3(_s(run_world_span_ft=1.723, run_radius_px=2.9), form="px")
    assert d is not None and d.as_auto("t")["sentence"] == R.R3_PX_SENTENCE
    assert d.feature["unit"] == "px" and d.feature["bar"] == 20.0


def test_r3_never_fires_on_a_run_that_reaches_the_water():
    """The operator's must-not-remove class: the run-up and the dive are never a trainer."""
    assert R.r3(_s(run_reaches_water=True)) is None
    assert R.r3(_s(run_reaches_water=True), form="px") is None
    assert R.r3(_s(run_all_behind=False)) is None          # on the water side of the edge


@pytest.mark.parametrize("kw", [
    {"run_dur_s": 0.97},                                   # shorter than the second
    {"run_dur_s": None},                                   # duration unknown
    {"run_all_behind": None},                              # run did not project
    {"run_reaches_water": None},
    {"run_world_span_ft": None},                           # span unmeasurable
    {"run_world_span_ft": 0.51},                           # outside the bar
])
def test_r3_abstains_when_a_conjunct_is_unmeasured(kw):
    assert R.r3(_s(**kw)) is None


def test_r3_bar_is_inclusive_on_the_second():
    assert R.r3(_s(run_dur_s=1.0)) is not None
    assert R.r3(_s(run_dur_s=0.999)) is None


def test_r3_rejects_a_median_form_it_does_not_implement():
    with pytest.raises(ValueError):
        R.r3(_s(), form="median")


def test_r4_collapses_a_stacked_frame_to_the_row_nearest_the_model():
    rows = [{"frame": 5, "d_time_px": 40.0}, {"frame": 5, "d_time_px": 3.0},
            {"frame": 6, "d_time_px": 2.0}]
    stacks = R.one_body_per_frame(rows)
    assert len(stacks) == 1 and stacks[0]["frame"] == 5
    assert stacks[0]["rejected_frames"] == [5]
    assert stacks[0]["rank"][0] == 3.0                     # the survivor is the nearest row
    assert R.one_body_per_frame(rows[1:]) == []            # one candidate per frame: no-op
    # a missing distance sorts last: absent evidence never beats present evidence
    rows2 = [{"frame": 5}, {"frame": 5, "d_time_px": 99.0}]
    assert R.one_body_per_frame(rows2)[0]["rank"][0] == 99.0   # nearest-to-model first


def test_r4_is_a_frame_set_rule_and_r3_an_old_row_rule():
    from test_bench.deselection import apply as A
    assert "R3" in A.OLD_ROW_RULES and "R4" not in A.OLD_ROW_RULES
    assert "R4" in A.NEW_ROW_RULES and "R3" not in A.NEW_ROW_RULES
    assert "R4" in R.R_SET_RULES and "R4" not in R.R_RULES
    cfg = A.PrebakeConfig.from_dict({"config_id": "t", "rules": {"R3": {"form": "px"}}})
    assert cfg.enabled() == ("R3",)
    assert A._knobs("R3", cfg)["form"] == "px"             # a config override wins
    assert A._knobs("R3", A.PrebakeConfig.from_dict(
        {"config_id": "u", "rules": {"R3": {}}}))["form"] == "world"


def test_r4s_premise_is_absent_from_the_candidate_tables():
    """R4 is inert by measurement, not by oversight: 0/772 candidate frames carry >=2 rows
    and ``detections.json`` is one-row-per-frame by schema (§8 test 7)."""
    p = REPO / "out" / "prebake" / "E4_candidates.json"
    if not p.is_file():
        pytest.skip("E4 candidate probe not run on this host")
    tally = json.loads(p.read_text(encoding="utf-8"))["tally"]
    assert tally["stacked_frames"] == 0, tally
    assert tally["frames_with_candidate"] == tally["candidates"], tally


# --- R5 (fit window closes where the descent ends) — E5 ------------------------------

def _d(**kw) -> dict:
    """A row placed against a measured window edge (R5's only input)."""
    row = {"frame": 20, "descent_end_frame": 12, "after_descent_end": True,
           "post_descent_frames": 8.0}
    row.update(kw)
    return row


def _pts() -> list[tuple[int, float, float, bool]]:
    """6 dock frames (y 300), 6 frames descending 10 px/frame, then 6 horizontal swim frames."""
    out = [(f, 100.0, 300.0, True) for f in range(1, 7)]
    out += [(f, 100.0, 300.0 + 10.0 * (f - 6), True) for f in range(7, 13)]
    out += [(f, 100.0, 360.0, True) for f in range(13, 19)]
    return out


def test_r5_window_edge_is_the_last_descending_frame():
    """The edge is the last frame whose smoothed image-y step is still downward: frame 12.
    Steps into 7..12 are +10 px/frame; into 13..18 they are 0 (the swim is horizontal), so
    the window closes at 12 and no later row can enter the fit."""
    assert F._descent_end(_pts(), apex_frame=6.0) == 12.0


def test_r5_window_edge_abstains_without_a_measurable_descent():
    assert F._descent_end(_pts(), apex_frame=None) is None
    assert F._descent_end([(1, 0.0, 300.0, True)], apex_frame=1.0) is None
    flat = [(f, 0.0, 300.0, True) for f in range(1, 9)]          # nothing descends at all
    assert F._descent_end(flat, apex_frame=1.0) is None
    # a descent slower than the 2 px/frame bar is not a descent into the pool
    slow = [(f, 0.0, 300.0 + 1.5 * f, True) for f in range(1, 9)]
    assert F._descent_end(slow, apex_frame=1.0) is None


def test_r5_smoothing_keeps_a_single_noisy_step_out_of_the_window_edge():
    """A pair test is not a trend test: one horizontal step inside a descent must not close
    the window at that frame, because the median over the last 3 steps is still downward."""
    pts = [(f, 0.0, 300.0, True) for f in range(1, 5)]
    pts += [(5, 0.0, 330.0, True), (6, 0.0, 330.0, True), (7, 0.0, 360.0, True),
            (8, 0.0, 390.0, True)]
    assert F._descent_end(pts, apex_frame=4.0) == 8.0


def test_r5_fires_only_after_the_edge_and_stores_its_sentence():
    d = R.r5(_d())
    assert d is not None and d.rule == "R5" and d.verdict == "reject"
    assert d.as_auto("t")["sentence"] == R.RULE_SENTENCES["R5"]
    assert d.feature["descent_end_frame"] == 12 and d.feature["t_descent_px"] == 2.0
    assert R.r5(_d(after_descent_end=False, frame=12)) is None      # the edge row stays
    assert R.r5(_d(after_descent_end=None, descent_end_frame=None)) is None   # unmeasurable


def test_r5_is_off_by_default_and_an_old_row_rule():
    from test_bench.deselection import apply as A
    assert "R5" in A.OLD_ROW_RULES and "R5" not in A.NEW_ROW_RULES
    assert "R5" in R.R_RULES and R.SHIPPING_R["R5"] is False
    assert R.DEFAULT_R["R5"] == {"t_descent_px": 2.0, "window": 3}
    cfg = A.PrebakeConfig.from_dict({"config_id": "t", "rules": {"R5": {}}})
    assert cfg.enabled() == ("R5",)
    assert A._descent_knobs(cfg) == {"descent_t_px": 2.0, "descent_window": 3}
    cfg2 = A.PrebakeConfig.from_dict(
        {"config_id": "u", "rules": {"R5": {"t_descent_px": 3.0, "window": 5}}})
    assert A._descent_knobs(cfg2) == {"descent_t_px": 3.0, "descent_window": 5}


def test_r5_never_touches_the_run_up():
    """The operator's must-not-remove class: every run-up frame precedes the apex, and R5 can
    only fire after the descent edge, which is after the apex by construction."""
    assert R.r5(_d(after_descent_end=False, frame=1, post_descent_frames=-11.0)) is None


def test_r5_uses_the_observed_apex_when_the_parabola_vertex_is_off_the_flight():
    """A vertex far outside the accepted span is not an apex (195818_camera0 fits -258 for rows
    13..39).  The observed image-y minimum then gates the window, so the descent is still found."""
    pts = [(f, 0.0, 300.0, True) for f in range(1, 5)]
    pts += [(f, 0.0, 300.0 + 10.0 * (f - 4), True) for f in range(5, 9)]
    assert F._descent_end(pts, apex_frame=-258.0) == 8.0


# --- E6: R5 behind a flag, OFF by default and never bundled with A3+B5 ---------------

def test_r5_flag_ships_off_and_a_default_bake_is_the_evidence_pair_only():
    from test_bench.deselection import apply as A
    assert A.WINDOW_CLOSE_AT_ENTRY is False                  # the default is the flag's value
    assert A.shipped_rules() == {"A3": {}, "B5": {}}          # R5 is NOT bundled with A3+B5
    assert "R5" not in A.shipped_rules()
    cfg = A.PrebakeConfig.from_dict({"config_id": "d", "rules": A.shipped_rules()})
    # ``enabled()`` lists the OLD-row rules only (B5 acts on candidate rows), so a default bake
    # evaluates A3 and no window rule at all.
    assert cfg.enabled() == ("A3",)


def test_r5_flag_on_names_r5_explicitly_and_keeps_the_evidence_pair_first():
    from test_bench.deselection import apply as A
    on = A.shipped_rules(window_close_at_entry=True)
    assert on == {"A3": {}, "B5": {}, "R5": {}}
    cfg = A.PrebakeConfig.from_dict({"config_id": "on", "rules": on})
    assert cfg.enabled() == ("A3", "R5")                      # R5 last, never ahead of A3
    assert A.WINDOW_CLOSE_AT_ENTRY is False                   # asking for it does not flip the default
    assert A.shipped_rules(window_close_at_entry=False) == {"A3": {}, "B5": {}}


# --- I15b: single-view review flag (flag only, never auto-remove) ------------------

def test_compute_single_view_flags_xor_and_never_mutates_accepted():
    import copy
    cam0 = [
        {"frame": 0, "tailset": None, "accepted": False, "deselected": False},
        {"frame": 1, "tailset": [100.0, 200.0, 0.9], "accepted": True, "deselected": False},
        {"frame": 2, "tailset": [120.0, 210.0, 0.8], "accepted": True, "deselected": False},
        {"frame": 3, "tailset": None, "accepted": False, "deselected": False},
        {"frame": 4, "tailset": [140.0, 220.0, 0.7], "accepted": False, "deselected": True},
    ]
    cam1 = [
        {"frame": 0, "tailset": None, "accepted": False, "deselected": False},
        {"frame": 1, "tailset": [300.0, 205.0, 0.9], "accepted": True, "deselected": False},
        {"frame": 2, "tailset": None, "accepted": False, "deselected": False},
        {"frame": 3, "tailset": [320.0, 215.0, 0.85], "accepted": True, "deselected": False},
        {"frame": 4, "tailset": None, "accepted": False, "deselected": False},
    ]
    snap0, snap1 = copy.deepcopy(cam0), copy.deepcopy(cam1)

    res = F.compute_single_view_flags(cam0, cam1)
    assert cam0 == snap0 and cam1 == snap1
    assert res["paired_jump"] is True
    assert res["n_slots"] == 5
    assert res["n_single_view"] == 3
    assert res["n_both_view"] == 1
    assert res["n_cam0_only"] == 2
    assert res["n_cam1_only"] == 1
    assert res["n_neither"] == 1
    assert res["flagged_frames"] == [2, 3, 4]
    assert res["single_view_frac"] == pytest.approx(3.0 / 5.0)
    assert res["flags"] == {0: False, 1: False, 2: True, 3: True, 4: True}
    assert res["view_by_frame"] == {
        0: "neither", 1: "both", 2: "cam0_only", 3: "cam1_only", 4: "cam0_only",
    }
    for orig, out in zip(cam0, res["cam0_records"]):
        assert out["accepted"] == orig["accepted"]
        assert out["deselected"] == orig["deselected"]
        assert out["single_view_flag"] == res["flags"][orig["frame"]]
    for orig, out in zip(cam1, res["cam1_records"]):
        assert out["accepted"] == orig["accepted"]
        assert out["single_view_flag"] == res["flags"][orig["frame"]]

    ctx = F.build_context("jumpX", "camera0", cam0, None, (960, 600), partner_records=cam1)
    row = F.features_for(cam0[2], ctx, "old")
    assert row["single_view_flag"] is True


def test_compute_single_view_flags_single_camera_no_mutation():
    import copy
    cam0 = [{"frame": 0, "tailset": [100.0, 200.0, 0.9], "accepted": True}]
    snap0 = copy.deepcopy(cam0)
    res = F.compute_single_view_flags(cam0, None)
    assert cam0 == snap0
    assert res["paired_jump"] is False
    assert res["n_slots"] == 0
    assert res["n_single_view"] == 0
    assert res["flagged_frames"] == []
    assert res["cam1_records"] is None
    assert res["cam0_records"][0]["accepted"] is True
    assert res["cam0_records"][0]["single_view_flag"] is None
