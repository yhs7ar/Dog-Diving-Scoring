"""D0 — freeze: copy the 83 suite clips into out/prebake/copies/<run_id>/ and sha256 them.

Read-only with respect to ``analyzed-clips/``: every file is copied out, nothing is
written back.  The copy is what D1-D4 experiment on, so this script is also the
"clean copy" driver D6 re-runs for its second, independent reproduction.

Usage::

    python out/prebake_d0.py [--config out/suite_traj_1_2.json] [--dest-root out/prebake/copies]

Prints one JSON object: run_id, dest, n_clips, n_files, mismatch list (empty = clean).
Exit 1 on any sha mismatch or missing source file (a hard stop, never a retry).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
REPO = OUT.parent
SRC = REPO / "analyzed-clips"

FILES = ("detections.json", "trajectory.json", "manifest.json", "ground_truth.json", "meta.json")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(OUT / "suite_traj_1_2.json"))
    ap.add_argument("--dest-root", default=str(OUT / "prebake" / "copies"))
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    clips = cfg["clips"]
    if not isinstance(clips, list) or not clips:
        print(json.dumps({"error": "config carries no explicit clip list"}))
        return 2

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    dest = Path(args.dest_root) / run_id
    dest.mkdir(parents=True, exist_ok=False)

    shas: dict[str, dict[str, str]] = {}
    missing: list[str] = []
    mismatched: list[str] = []
    n_files = 0
    for clip in clips:
        cdir = SRC / clip
        ddir = dest / clip
        ddir.mkdir(parents=True, exist_ok=True)
        shas[clip] = {}
        for name in FILES:
            sp = cdir / name
            if not sp.is_file():
                missing.append(f"{clip}/{name}")
                continue
            dp = ddir / name
            shutil.copy2(sp, dp)
            n_files += 1
            a, b = _sha256(sp), _sha256(dp)
            shas[clip][name] = a
            if a != b:
                mismatched.append(f"{clip}/{name}")

    (dest / "_sha256.json").write_text(json.dumps(
        {"run_id": run_id, "source": str(SRC), "config": str(Path(args.config).name),
         "n_clips": len(clips), "n_files": n_files, "sha256": shas},
        indent=1, sort_keys=True), encoding="utf-8")

    # A run-level summary outside the copy root, so a restore never depends on the
    # very files it restores from.
    runs = OUT / "prebake" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    summary = {"run_id": run_id, "dest": str(dest), "n_clips": len(clips),
               "n_files": n_files, "missing": missing, "sha_mismatch": mismatched,
               "created_at": datetime.now(timezone.utc).isoformat()}
    (runs / f"{run_id}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(json.dumps(summary))
    return 0 if not missing and not mismatched else 1


if __name__ == "__main__":
    sys.exit(main())
