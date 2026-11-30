"""E6 — R5 behind its flag (OFF by default) through the production bake path.

The flag is ``apply.WINDOW_CLOSE_AT_ENTRY`` (ships ``False``); the only thing it changes is whether
``apply.shipped_rules()`` names ``R5``.  This script bakes both halves of that flag on the full
83-clip suite with ``out/prebake_ab.py`` and proves two things:

1. flag OFF -> the bake is byte-identical to the pre-E5 pipeline (0 changed files, 0 removals) and
   its cells equal ``e5_ctl``'s, cell for cell;
2. flag ON  -> the bake equals the measured ``e5_r5`` arm (same removals, same cells), so the flag
   routes to the rule the E5 gate actually measured and not to some other path.

Writes ``out/prebake/E6_integration.json`` and ``out/prebake/E6_integration.md``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
CFG = PRE / "configs"
AB = PRE / "ab"
HARNESS = ROOT / "out" / "prebake_ab.py"
sys.path.insert(0, str(ROOT / "src"))

from test_bench.deselection import apply as A  # noqa: E402


def cells(arm: str) -> dict[tuple[str, str], object]:
    doc = json.loads((AB / f"{arm}.json").read_text(encoding="utf-8"))
    return {(c["clip"], str(c["n_points"])): c.get("baked_in") for c in doc["cells"]}


def removals(arm: str) -> tuple[int, set[str], int]:
    n, clips = 0, set()
    for cdir in sorted((AB / arm / "work").iterdir()):
        if not cdir.is_dir():
            continue
        for rec in json.loads((cdir / "detections.json").read_text(encoding="utf-8")):
            auto = rec.get("auto") or {}
            if auto.get("verdict") == "reject" and rec.get("accepted") is False:
                n += 1
                clips.add(cdir.name)
    doc = json.loads((AB / f"{arm}.json").read_text(encoding="utf-8"))
    return n, clips, int(doc["n_clips_detections_changed"])


def bake(config_id: str, rules: dict) -> dict:
    path = CFG / f"{config_id}.json"
    path.write_text(json.dumps({"config_id": config_id, "rules": rules,
                                "new_evidence": None, "reference": "ref0"}, indent=1),
                    encoding="utf-8")
    out = subprocess.run([sys.executable, str(HARNESS), "--config", str(path), "--split", "all"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"{config_id} bake failed: {out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> int:
    off_rules = A.shipped_rules()                            # reads the shipped flag: False
    on_rules = A.shipped_rules(window_close_at_entry=True)
    off = bake("e6_off", off_rules)
    on = bake("e6_on", on_rules)

    n_off, clips_off, ch_off = removals("e6_off")
    n_on, clips_on, ch_on = removals("e6_on")
    n_e5, clips_e5, ch_e5 = removals("e5_r5")

    c_off, c_ctl = cells("e6_off"), cells("e5_ctl")
    c_on, c_e5 = cells("e6_on"), cells("e5_r5")
    diff_off = sorted(k for k in set(c_off) | set(c_ctl) if c_off.get(k) != c_ctl.get(k))
    diff_on = sorted(k for k in set(c_on) | set(c_e5) if c_on.get(k) != c_e5.get(k))

    rep = {
        "flag": {"name": "WINDOW_CLOSE_AT_ENTRY", "ships_as": A.WINDOW_CLOSE_AT_ENTRY,
                 "evidence_rules": list(A.EVIDENCE_RULES)},
        "off": {"rules": off_rules, "n_scored": off["score_in"]["n_scored"],
                "mean_cf": off["score_in"]["mean_cf"],
                "removals": n_off, "clips_changed": ch_off,
                "cells_differing_from_e5_ctl": len(diff_off)},
        "on": {"rules": on_rules, "n_scored": on["score_in"]["n_scored"],
               "mean_cf": on["score_in"]["mean_cf"],
               "removals": n_on, "clips_changed": ch_on,
               "clips": sorted(clips_on),
               "cells_differing_from_e5_r5": len(diff_on)},
        "e5_r5": {"removals": n_e5, "clips_changed": ch_e5, "clips": sorted(clips_e5)},
    }
    rep["gate"] = {
        "flag_off_is_byte_identical_pipeline": n_off == 0 and ch_off == 0 and not diff_off,
        "flag_on_reproduces_the_measured_arm": (n_on == n_e5 and clips_on == clips_e5
                                                and ch_on == ch_e5 and not diff_on),
    }
    rep["integrates"] = all(rep["gate"].values())
    (PRE / "E6_integration.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

    md = [
        "# E6 — R5 behind a flag, default OFF",
        "",
        f"- flag `apply.WINDOW_CLOSE_AT_ENTRY = {A.WINDOW_CLOSE_AT_ENTRY}` (`src/test_bench/deselection/apply.py`)",
        f"- `apply.shipped_rules()` -> {json.dumps(off_rules)} (R5 absent: never bundled with A3+B5)",
        f"- `apply.shipped_rules(window_close_at_entry=True)` -> {json.dumps(on_rules)}",
        "",
        "## flag OFF (the shipped default)",
        f"- rules {json.dumps(off_rules)}: {off['score_in']['n_scored']}/"
        f"{off['cells']} cells scored, mean {off['score_in']['mean_cf']}, "
        f"{n_off} removals, {ch_off} clips changed",
        f"- cells differing from `e5_ctl`: {len(diff_off)} -> the default bake is the pre-E5 "
        f"pipeline, not merely equal in meaning",
        "",
        "## flag ON",
        f"- rules {json.dumps(on_rules)}: {on['score_in']['n_scored']}/"
        f"{on['cells']} cells scored, mean {on['score_in']['mean_cf']}, "
        f"{n_on} removals on {len(clips_on)} clips, {ch_on} files changed",
        f"- cells differing from `e5_r5`: {len(diff_on)} -> the flag routes to the measured arm",
        "",
        "## verdict",
        f"- flag OFF byte-identical: **{rep['gate']['flag_off_is_byte_identical_pipeline']}**",
        f"- flag ON reproduces E5's measured arm: **{rep['gate']['flag_on_reproduces_the_measured_arm']}**",
        f"- integrates: **{rep['integrates']}**",
        "",
        "The `mean` figures above are the harness's carry-forward aggregates and are NOT gate",
        "numbers (the flag-ON bake carries 3 cells forward); the gate numbers are E5_gate.md's",
        "paired Δ −0.078294 ± 0.320199 over 375 stable cells.",
        "",
        "Default-on is the operator's decision (E6 STOP). Enable per run with a config file that",
        "names `\"R5\": {}`, or call `shipped_rules(window_close_at_entry=True)`; revert is",
        "`git checkout src/test_bench/deselection/{apply,rules,features}.py` — the copies dir is",
        "never written by any arm.",
    ]
    (PRE / "E6_integration.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(rep["gate"]))
    return 0 if rep["integrates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
