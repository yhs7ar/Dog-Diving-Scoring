"""Ingest: register a clip under ``analyzed-clips/<clip_id>/`` *by reference*.

Per the locked decision, the clip file is **not copied** into the bench; the
manifest maps ``source.original_path`` to where the operator left it.  Every other
artifact (``manifest.json``, ``meta.json``, ``plane.json``, ``detections.json``,
``trajectory.json``, ``ground_truth.json``, ``results/``) still lives in
``analyzed-clips/<clip_id>/``.  Ingest is idempotent: re-ingesting the same source
into the same id refreshes ``manifest.json`` (source + camera metadata) but
preserves any placed analysis (``plane``/``ground_truth``/``results``).

MP4/MOV is the M2 path.  SVO2 raises a clean "needs the ZED X SDK" notice from
:mod:`test_bench.meta` when the SDK is absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dog_diving import config as _config
from dog_diving import video as _video

from . import manifest as _manifest
from . import meta as _meta

_TRACKS_CACHE: dict[tuple[str, ...], dict[str, dict[Any, str]]] = {}


def _tracks_roots() -> tuple[Path, ...]:
    candidates = (_config.PROJECT_ROOT / "out", _config.PROJECT_ROOT.parent / "end-to-end-app" / "out")
    return tuple(p for p in candidates if p.is_dir())


def _record_fingerprint(records: Any) -> tuple[int, float, float] | None:
    for r in records if isinstance(records, (list, tuple)) else ():
        if not isinstance(r, dict) or r.get("frame") is None:
            continue
        ts = r.get("tailset")
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            return (int(r["frame"]), round(float(ts[0]), 3), round(float(ts[1]), 3))
    return None


def _sha_from_tracks_doc(doc: Any, clip_sha: str | None = None) -> str | None:
    if not isinstance(doc, dict):
        return None
    entries = doc.get("entries")
    if isinstance(entries, dict) and entries:
        if clip_sha:
            for entry in entries.values():
                if isinstance(entry, dict) and (entry.get("key") or {}).get("clip_sha") == clip_sha:
                    sha = entry.get("model_sha") or (entry.get("key") or {}).get("model_sha") or doc.get("model_sha")
                    if sha:
                        return str(sha)
        for entry in entries.values():
            if isinstance(entry, dict):
                sha = entry.get("model_sha") or (entry.get("key") or {}).get("model_sha") or doc.get("model_sha")
                if sha:
                    return str(sha)
    sha = doc.get("model_sha")
    return str(sha) if sha else None


def _tracks_index() -> dict[str, dict[Any, str]]:
    roots = _tracks_roots()
    cache_key = tuple(str(r) for r in roots)
    if cache_key in _TRACKS_CACHE:
        return _TRACKS_CACHE[cache_key]
    by_clip_sha: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    by_fp: dict[tuple[int, float, float], str] = {}
    for root in roots:
        for tf in sorted(root.glob("*/tracks.json")):
            try:
                doc = json.loads(tf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            entries = (doc.get("entries") or {}) if isinstance(doc, dict) else {}
            stem_sha = _sha_from_tracks_doc(doc)
            if stem_sha:
                by_stem.setdefault(tf.parent.name, stem_sha)
                if doc.get("clip_id"):
                    by_stem.setdefault(str(doc["clip_id"]), stem_sha)
            for entry in entries.values() if isinstance(entries, dict) else ():
                if not isinstance(entry, dict):
                    continue
                sha = entry.get("model_sha") or (entry.get("key") or {}).get("model_sha") or doc.get("model_sha")
                if not sha:
                    continue
                sha = str(sha)
                cs = (entry.get("key") or {}).get("clip_sha")
                if cs:
                    by_clip_sha.setdefault(str(cs), sha)
                fp = _record_fingerprint(entry.get("records"))
                if fp is not None:
                    by_fp.setdefault(fp, sha)
    idx = {"by_clip_sha": by_clip_sha, "by_stem": by_stem, "by_fp": by_fp}
    _TRACKS_CACHE[cache_key] = idx
    return idx


def resolve_model_sha(
    manifest: dict[str, Any],
    clip_dir: str | Path | None = None,
    *,
    tracks_path: str | Path | None = None,
) -> str | None:
    """Resolve ``model_sha`` from manifest, local artifacts, or cached ``tracks.json``."""
    existing = (manifest.get("detections") or {}).get("model_sha")
    if existing:
        return str(existing)
    source = manifest.get("source") or {}
    clip_sha = source.get("sha256")
    cdir = Path(clip_dir) if clip_dir is not None else None
    tpath = Path(tracks_path) if tracks_path is not None else (cdir / "tracks.json" if cdir else None)
    if tpath is not None and tpath.is_file():
        try:
            sha = _sha_from_tracks_doc(json.loads(tpath.read_text(encoding="utf-8")), clip_sha)
            if sha:
                return sha
        except (OSError, ValueError):
            pass

    fp: tuple[int, float, float] | None = None
    det_path = cdir / "detections.json" if cdir is not None else None
    if det_path is not None and det_path.is_file():
        try:
            det_doc = json.loads(det_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            det_doc = None
        if isinstance(det_doc, dict) and det_doc.get("model_sha"):
            return str(det_doc["model_sha"])
        if isinstance(det_doc, list):
            for rec in det_doc:
                if isinstance(rec, dict) and rec.get("model_sha"):
                    return str(rec["model_sha"])
            fp = _record_fingerprint(det_doc)

    cid = manifest.get("clip_id")
    filename = source.get("filename")
    if not any((clip_sha, filename, cid, fp)):
        return None
    idx = _tracks_index()
    if clip_sha and str(clip_sha) in idx["by_clip_sha"]:
        return idx["by_clip_sha"][str(clip_sha)]
    stems = [Path(str(filename)).stem] if filename else []
    if cid:
        stems.extend([str(cid), f"live_jump_{cid}"])
    for st in stems:
        if st in idx["by_stem"]:
            return idx["by_stem"][st]
    return idx["by_fp"].get(fp) if fp is not None else None


def populate_detections_provenance(
    manifest: dict[str, Any],
    clip_dir: str | Path | None = None,
    *,
    tracks_path: str | Path | None = None,
) -> dict[str, Any]:
    """Populate ``manifest['detections']['model_sha']`` in place when resolvable."""
    sha = resolve_model_sha(manifest, clip_dir, tracks_path=tracks_path)
    if sha is not None:
        manifest.setdefault("detections", {})["model_sha"] = sha
    return manifest


def ingest_clip(
    source: str | Path,
    analyzed_root: str | Path,
    *,
    clip_id: str | None = None,
    preserve_existing: bool = True,
) -> dict[str, Any]:
    """Register ``source`` under ``analyzed-clips/<clip_id>/`` (no copy) and return its manifest.

    ``clip_id`` defaults to the sanitized source stem.  The clip is mapped by
    ``source.original_path`` (nothing is copied).  ``preserve_existing`` keeps any
    already-present ``plane.json``/``ground_truth.json``/``results/`` and
    ``manifest.json`` state (plane/detections/GT/results sections) — a re-ingest
    refreshes the source + camera metadata without discarding analysis.
    """
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"source clip not found: {src}")

    kind = _meta.clip_kind(src)
    cid = _manifest.sanitize_clip_id(clip_id or src.stem)
    dest = _manifest.clip_dir(analyzed_root, cid)
    dest.mkdir(parents=True, exist_ok=True)

    # Probe BEFORE writing: metadata is of the source; sha256 is the clip identity
    # the parent's result.json also records for this file.
    mblock = _meta.probe_clip(src)
    sha = _video.sha256(src)

    _manifest.write_json(dest / "meta.json", mblock)

    prior: dict[str, Any] | None = None
    man_path = dest / "manifest.json"
    if preserve_existing and man_path.is_file():
        prior = _manifest.read_manifest(dest)

    man = _manifest.new_manifest(
        cid,
        source={"original_path": str(src), "sha256": sha, "kind": kind,
                "filename": src.name},
        meta=mblock,
    )
    if prior is not None:
        # Keep analysis state; refresh only source+meta (the clip may differ).
        for key in ("plane", "detections", "trajectory", "ground_truth", "results"):
            if key in prior:
                man[key] = prior[key]

    if man.get("detections") or (dest / "detections.json").is_file() or (dest / "tracks.json").is_file():
        populate_detections_provenance(man, dest)

    _manifest.write_manifest(man, dest)
    return man
