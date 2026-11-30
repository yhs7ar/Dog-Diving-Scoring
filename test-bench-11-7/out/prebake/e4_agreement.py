"""E4 agreement check — does R3 fire through the production path, and on which rows?

``prebake_clip`` counts a fire on a human-deselected row as *agreement* (it never writes).  The
study says R3(px) fires 10 times; this run proves the same 10 appear through the bake path, with
the clip and frames named, and that the px arm's 0 written changes are 0 for that reason.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"
sys.path.insert(0, str(ROOT / "src"))

from test_bench.deselection import apply as A              # noqa: E402

BASE = PRE / "copies" / "2026-11-25T03-47-16Z"
SPLIT = ROOT / "out" / "holdout_split.json"


def main() -> int:
    train = set(json.loads(SPLIT.read_text(encoding="utf-8"))["train"])
    out = {}
    for form in ("world", "px"):
        cfg = A.PrebakeConfig.from_dict({"config_id": f"e4_agree_{form}",
                                         "rules": {"A3": {}, "B5": {}, "R3": {"form": form}}})
        per_clip, fire_frames, written = {}, {}, 0
        for cdir in sorted(p for p in BASE.iterdir() if p.is_dir()):
            if cdir.name not in train or not (cdir / "detections.json").is_file():
                continue
            res = A.prebake_clip(cdir, config=cfg)
            if res.n_fired_on_deselected:
                per_clip[cdir.name] = res.n_fired_on_deselected
            for frame, d in res.decisions.items():
                if d.get("rule") == "R3":
                    fire_frames.setdefault(cdir.name, []).append(frame)
            written += res.n_rejected
        out[form] = {"agreements": per_clip, "n_agreements": sum(per_clip.values()),
                     "n_written_rejections": written,
                     "rejected_frames": {k: v for k, v in fire_frames.items()}}
    (PRE / "E4_agreement.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for form, v in out.items():
        print(f"R3 form={form}: agreements {v['n_agreements']} {v['agreements']} | "
              f"written rejections {v['n_written_rejections']} {v['rejected_frames']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
