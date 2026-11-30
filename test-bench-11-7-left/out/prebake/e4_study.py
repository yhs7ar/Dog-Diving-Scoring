"""E4 study — R3 (trainer) and R4 (one body per frame), measured before any bake.

``PLAN-physics-v2.md`` §5 E4.  Falsification-first (skill §4): the class each rule **must not
remove** is counted before its target class is looked at, and the labels are used only to score,
never as a threshold.

Rows: the 83-clip bake table (1,052 accepted / 175 manual deselections), features via the same
``features_for`` the bake calls, so a study number is a bake number.

Writes ``out/prebake/E4_metrics.json`` and prints the table.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
sys.path.insert(0, str(ROOT / "src"))

from test_bench import manifest as M                        # noqa: E402
from test_bench.deselection import apply as A              # noqa: E402
from test_bench.deselection import features as F           # noqa: E402
from test_bench.deselection import rules as RU             # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
AUDIT = ROOT / "out" / "deselected_audit.csv"


def load_rows() -> list[dict]:
    cs = {}
    with open(AUDIT, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cs[(r["clip"], str(int(r["frame"])))] = r["cause"]
    rows = []
    for cdir in sorted(p for p in BASE.iterdir() if p.is_dir()):
        if not (cdir / "detections.json").is_file():
            continue
        man = M.read_manifest(cdir)
        recs = M.read_json(cdir / "detections.json")
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        ctx = F.build_context(cdir.name, A.camera_of(cdir.name), recs, M.clip_plane(man), size)
        for rec in recs:
            row = F.features_for(rec, ctx, "old")
            if row is None:
                continue
            row["cause"] = cs.get((cdir.name, str(int(rec["frame"]))))
            rows.append(row)
    return rows


def classify(row: dict) -> str:
    if row["accepted"]:
        return "accepted"
    if row["deselected"]:
        return f"des::{row.get('cause') or 'unlabelled'}"
    return "rejected_other"


def rate(rows: list[dict], fn) -> tuple[int, int]:
    fired = [r for r in rows if fn(r) is not None]
    return len(fired), len(rows)


def main() -> int:
    rows = load_rows()
    cls = Counter(classify(r) for r in rows)
    out: dict = {"n_rows": len(rows), "classes": dict(cls),
                 "r3": {}, "r4": {}, "must_not_remove": {}, "per_clip": {}}

    forms = ("world", "px")
    for form in forms:
        table = {}
        for c in ("accepted", "des::legit_stationary", "des::legit_motion",
                  "des::legit_near_path", "des::detector_noise"):
            sel = [r for r in rows if classify(r) == c]
            n, tot = rate(sel, lambda r, f=form: RU.r3(r, form=f))
            table[c] = {"fired": n, "n": tot, "rate": round(n / tot, 4) if tot else None}
        fired_all = [r for r in rows if RU.r3(r, form=form) is not None]
        fired_des = [r for r in fired_all if classify(r).startswith("des::")]
        fired_stationary = [r for r in fired_all if classify(r) == "des::legit_stationary"]
        table["all_rows"] = {"fired": len(fired_all), "n": len(rows)}
        table["precision_bound"] = {
            "stationary_over_all_fires": round(len(fired_stationary) / len(fired_all), 4)
            if fired_all else None,
            "numerator": len(fired_stationary), "denominator": len(fired_all),
            "recall_on_legit_stationary": round(len(fired_stationary) / max(1, cls.get(
                "des::legit_stationary", 0)), 4),
            "fires_on_accepted": table["accepted"]["fired"],
        }
        table["clips_fired"] = dict(Counter(r["clip"] for r in fired_all))
        #: every fire, named — so a reader can re-derive the count from the rows rather than
        #: trusting the total (skill §5: the aggregate must derive from its rows).
        table["fired_rows"] = [{"clip": r["clip"], "frame": r["frame"], "class": classify(r),
                                "run_dur_s": r.get("run_dur_s"),
                                "run_static": r.get("run_world_span_ft") if form == "world"
                                else r.get("run_radius_px")} for r in fired_all]
        out["r3"][form] = table

    # --- must-not-remove, measured before judging the target (skill §4) ---
    mnr = {}
    def _fire(form):
        return lambda r: RU.r3(r, form=form)

    # ``phase`` is not usable as the dock/run-up split here: 996 of the 1,052 accepted rows
    # sit inside ref0's span and the other 56 carry no reference, so ``pre``/``post`` are
    # empty.  The classes are therefore read from the geometry instead — accepted rows that
    # project behind the dock edge are the dock/run-up ones the operator says are always
    # valid — plus the one long static chain that literally *is* a dog waiting on the dock.
    phase_tally = Counter(str(r.get("phase")) for r in rows if r["accepted"])
    out["accepted_phase_tally"] = dict(phase_tally)
    for form in forms:
        dock = [r for r in rows if r["accepted"] and (r.get("behind_dock_ft") or 0) > 0]
        flight = [r for r in rows if r["accepted"] and r.get("in_span") is True]
        mnr[form] = {
            "dock_side_accepted_runup": dict(zip(("fired", "n"), rate(dock, _fire(form)))),
            "flight_accepted_in_span": dict(zip(("fired", "n"), rate(flight, _fire(form)))),
            "all_accepted": dict(zip(("fired", "n"),
                                     rate([r for r in rows if r["accepted"]], _fire(form)))),
        }
    # the one long static accepted run (the dog waiting on the dock: 61 rows, 2.03 s,
    # world span 0.185 ft) — the exact shape R3 is built out of, and it must survive
    wait = [r for r in rows if r["clip"] == "190401_camera0" and 6 <= r["frame"] <= 66
            and r["accepted"]]
    mnr["waiting_dog_chain_190401_6_66"] = {
        "n": len(wait),
        "world_form_fired": sum(1 for r in wait if RU.r3(r, form="world") is not None),
        "px_form_fired": sum(1 for r in wait if RU.r3(r, form="px") is not None),
        "run_dur_s": wait[0].get("run_dur_s") if wait else None,
        "run_world_span_ft": wait[0].get("run_world_span_ft") if wait else None,
        "run_all_behind": wait[0].get("run_all_behind") if wait else None,
        "run_reaches_water": wait[0].get("run_reaches_water") if wait else None,
    }
    out["must_not_remove"] = mnr

    # --- R4: the candidate side, where its premise lives ---
    stack_rows = 0
    n_stacks = 0
    cand_frames = 0
    clips_with_raw = 0
    for cdir in sorted(p for p in BASE.iterdir() if p.is_dir()):
        raw = A.load_raw(cdir.name, "raw")
        if not raw:
            continue
        clips_with_raw += 1
        recs = M.read_json(cdir / "detections.json")
        cands = A._candidates(recs, raw)
        if not cands:
            continue
        man = M.read_manifest(cdir)
        size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
        ctx = F.build_context(cdir.name, A.camera_of(cdir.name), recs, M.clip_plane(man), size,
                              raw_records=cands)
        crows = [r for r in (F.features_for(c, ctx, "raw") for c in cands) if r]
        stacks = RU.one_body_per_frame(crows)
        n_stacks += len(stacks)
        stack_rows += sum(len(s["rejected_frames"]) for s in stacks)
        cand_frames += len({int(r["frame"]) for r in crows})
    out["r4"] = {"clips_with_raw": clips_with_raw, "candidate_frames": cand_frames,
                 "stacked_frames": n_stacks,
                 "would_reject_rows": stack_rows,
                 "old_row_path": "none: detections.json is one-row-per-frame (schema, "
                                 "apply._check_records) — R4 can only act on candidates"}

    (PRE / "E4_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"rows {len(rows)}  classes {dict(cls)}")
    for form in forms:
        t = out["r3"][form]
        print(f"\nR3 form={form}: all fires {t['all_rows']['fired']}")
        for c in ("accepted", "des::legit_stationary", "des::legit_motion",
                  "des::legit_near_path", "des::detector_noise"):
            v = t[c]
            print(f"  {c:26s} {v['fired']:4d}/{v['n']:4d} = {v['rate']}")
        p = t["precision_bound"]
        print(f"  precision bound {p['numerator']}/{p['denominator']} = "
              f"{p['stationary_over_all_fires']}  recall {p['recall_on_legit_stationary']}")
        print(f"  clips {t['clips_fired']}")
        m = mnr[form]
        print(f"  MNR dock/run-up {m['dock_side_accepted_runup']}  "
              f"flight {m['flight_accepted_in_span']}  all-accepted {m['all_accepted']}")
    print("\nwaiting-dog chain:", mnr["waiting_dog_chain_190401_6_66"])
    print("R4:", out["r4"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
