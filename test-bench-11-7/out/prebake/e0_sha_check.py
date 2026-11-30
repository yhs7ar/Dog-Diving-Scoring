"""E0 contract check — re-verify the read-only trees (analyzed-clips/, planes/, copies/)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRE = ROOT / "out" / "prebake"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rec = json.loads((PRE / "_det_sha_before.json").read_text(encoding="utf-8"))
    if isinstance(rec, dict) and "files" in rec:
        rec = rec["files"]
    bad, missing, n = [], [], 0
    for clip, want in rec.items():
        p = ROOT / "analyzed-clips" / clip / "detections.json"
        n += 1
        if not p.is_file():
            missing.append(clip)
        elif sha(p) != want:
            bad.append(clip)
    print(f"detections.json: {n - len(bad) - len(missing)}/{n} sha match, {len(bad)} bad, "
          f"{len(missing)} missing")
    for d in ("analyzed-clips", "planes", "out/prebake/copies"):
        base = ROOT / d
        if not base.is_dir():
            print(f"{d}: absent")
            continue
        files = [p for p in base.rglob("*") if p.is_file()]
        h = hashlib.sha256()
        for p in sorted(files):
            h.update(str(p.relative_to(base)).encode())
            h.update(sha(p).encode())
        print(f"{d}: {len(files)} files, tree sha {h.hexdigest()[:16]}")


if __name__ == "__main__":
    main()
