"""Bake decisions into ``detections.json`` — the only writer of the pre-bake stage.

``PLAN-autodeselection.md`` §5.1/§5.2.  A decision is made once, here, and stored on the
record; nothing downstream filters (*no scoring-time filter anywhere*, §5.3).  The three
laws this module exists to keep:

``row.deselected == true``             → **never** modified (asserted before every write);
``row.auto.verdict == "reject"``       → ``accepted:false`` (restorable, carries its rule);
``row.accepted == false, no auto``     → the detector's own rejection; only (C) may revisit it.

The decision function is shared by the experiment path (:func:`bake_suite`, used by
``out/prebake_ab.py``) and — in D5 — the pipeline hook, so an A/B result *is* the pipeline
result by construction.  D2 lands the old-row part: (A) and (B1–B3) reject, (B4) only
abstains, and a config that enables nothing writes nothing (the no-op lock, §8 test 3).
(C) is additive new evidence and arrives with D3; until then ``new_evidence`` is ``None``
and the union collapses to the old rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .. import manifest as M
from . import features as F
from . import reference as R
from . import rules as RU

#: Rule ids that act on an **old** row (accepted:true before the stage).  Evaluation order is
#: the id order here; the first firing reject wins and is the one recorded in ``auto``.
OLD_ROW_RULES: tuple[str, ...] = ("A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "R1", "R2",
                                  "R3", "R5", "R6")
#: Rule ids that act on **new** (candidate) rows only — D3.  ``B5`` collapses first, then the
#: (C) keep-gate decides; ``C4`` is that gate's else-branch and needs no config entry.
NEW_ROW_RULES: tuple[str, ...] = ("B5", "R4", "C1", "C2", "C3", "C4", "C5")
#: The evidence rules a default bake runs with (D3's pair).  Kept separate from R5 on purpose:
#: E6's flag does not add R5 to this tuple, so "A3+B5" can never silently mean "A3+B5+R5".
EVIDENCE_RULES: tuple[str, ...] = ("A3", "B5")
#: E6 integration flag (``PLAN-physics-v2.md`` §5 E6) — **OFF by default**.  On, a bake also
#: enables R5, the fit window closing at the frame where the descent ends.  Measured on the
#: 83-clip suite (``out/prebake/E5_gate.md``): 25 removals / 1052 accepted rows on 12 clips,
#: paired Δ −0.078294 ± 0.320199 over 375 stable cells, 3 dead cells, 5/17 no-raw clips touched.
#: Default-on is the operator's decision, never assumed.
WINDOW_CLOSE_AT_ENTRY: bool = False
#: The one key the stage writes on a record.  ``deselected`` is the technician's and is never
#: written, cleared or flipped here.
AUTO = "auto"
#: Provenance tag on a row this stage *added* (``PLAN`` §5.2 record schema).
RAW_SOURCE = "redetect@0.03"
#: Where the ``conf=0.03`` re-detect lives (``RAW_DIR`` overrides; the M5 staging dir is the
#: only copy of it).  ``new_evidence`` names this source, or a directory directly.
DEFAULT_RAW_DIR = r"G:/My Drive/School/UVA/AA_ECE_Capstone/ECE_Capstone_Group/Izzy/redetect_staging/out"


class PrebakeContractError(RuntimeError):
    """A write would break the human-vs-auto precedence (§5.4) — a hard stop, not a retry."""


def _sha(obj: Any) -> str:
    payload = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def camera_of(clip_id: str) -> str:
    """``camera0``/``camera1`` from a clip id (``<time>_camera<n>``) — never a literal list."""
    head, sep, tail = clip_id.rpartition("_camera")
    return f"camera{tail}" if sep and tail.isdigit() else "camera?"


def resolve_raw_dir(new_evidence: str | Path | None) -> Path | None:
    """The directory the candidate rows come from — named source or explicit path."""
    if not new_evidence:
        return None
    p = Path(new_evidence)
    if p.is_dir():
        return p
    if str(new_evidence) in ("raw", RAW_SOURCE):
        d = Path(os.environ.get("RAW_DIR", DEFAULT_RAW_DIR))
        return d if d.is_dir() else None
    return None


def load_raw(clip_id: str, new_evidence: str | Path | None) -> list[dict] | None:
    """The ``conf=0.03`` records for one clip, or ``None`` when the source is absent.

    Absence is an instruction, not a fudge: without a raw file there are no candidates and the
    union collapses to the old rows (which is what makes ``new_evidence=None`` a sha-identical
    revert, ``PLAN`` §6 D3).
    """
    d = resolve_raw_dir(new_evidence)
    if d is None:
        return None
    f = d / f"{clip_id}.raw.json"
    if not f.is_file():
        return None
    doc = M.read_json(f) or {}
    recs = doc.get("records")
    return recs if recs else None


@dataclass(frozen=True)
class PrebakeConfig:
    """One A/B point: which rules are enabled and the knobs they read (§4, §9).

    Presence in ``rules`` **is** enablement; a rule's knobs are the mapping stored under it.
    Nothing else may switch a rule on, so an A/B diff is always exactly this dict.
    """

    config_id: str
    rules: dict[str, dict[str, Any]] = field(default_factory=dict)
    new_evidence: str | None = None      # ``None`` until D3 attaches candidates
    reference: str = "ref0"              # which fit (A)/(B) read (§2)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PrebakeConfig":
        cfg = dict(d)
        cid = cfg.pop("config_id", None)
        if not cid:
            raise ValueError("config has no config_id")
        rules = cfg.pop("rules", {}) or {}
        known = set(OLD_ROW_RULES) | set(NEW_ROW_RULES)
        unknown = sorted(set(rules) - known)
        if unknown:
            raise ValueError(f"unknown rule ids in config: {unknown}")
        return cls(config_id=str(cid), rules={k: dict(v or {}) for k, v in rules.items()},
                   new_evidence=cfg.pop("new_evidence", None),
                   reference=cfg.pop("reference", "ref0"))

    @classmethod
    def from_json(cls, path: str | Path) -> "PrebakeConfig":
        return cls.from_dict(M.read_json(path))

    def enabled(self) -> tuple[str, ...]:
        """Enabled rule ids in evaluation order."""
        return tuple(r for r in OLD_ROW_RULES if r in self.rules)

    def as_dict(self) -> dict[str, Any]:
        return {"config_id": self.config_id, "rules": self.rules,
                "new_evidence": self.new_evidence, "reference": self.reference}


def shipped_rules(*, window_close_at_entry: bool | None = None) -> dict[str, dict[str, Any]]:
    """The rule set a default bake runs with (E6): the evidence pair, plus R5 only if flagged.

    ``window_close_at_entry=None`` reads :data:`WINDOW_CLOSE_AT_ENTRY`, which ships ``False`` —
    so a default bake is byte-identical to the pre-E5 pipeline, and R5 can only appear when a
    caller (or a config file) asks for it by name.
    """
    on = WINDOW_CLOSE_AT_ENTRY if window_close_at_entry is None else bool(window_close_at_entry)
    rules: dict[str, dict[str, Any]] = {rid: {} for rid in EVIDENCE_RULES}
    if on:
        rules["R5"] = {}
    return rules


def fallback_rules(*, include_stationary_cluster: bool = True) -> dict[str, dict[str, Any]]:
    """Ref0-free kinematic + stationary-cluster rules for second-round fallback re-detection."""
    rules: dict[str, dict[str, Any]] = {"A3": {}, "R1": {}, "R2": {}}
    if include_stationary_cluster:
        rules["R6"] = {}
    return rules


@dataclass
class PrebakeResult:
    """What the stage decided for one clip.  Pure: nothing on disk has been touched yet."""

    clip_id: str
    config: PrebakeConfig
    records: list[dict]
    decisions: dict[int, dict] = field(default_factory=dict)   # frame -> auto block + feature
    n_fired_on_deselected: int = 0     # agreement only — those rows are never touched
    warnings: list[str] = field(default_factory=list)
    three_fit: R.ThreeFit | None = None
    kept: list[dict] = field(default_factory=list)             # added rows (accepted:true)
    rejected_new: list[dict] = field(default_factory=list)     # {frame, rule} — not written
    anomaly: str | None = None
    n_candidates: int = 0

    @property
    def n_rejected(self) -> int:
        """Old accepted rows this config turned into ``accepted:false``."""
        return len(self.decisions)

    @property
    def n_added(self) -> int:
        """New rows this stage added (every one of them ``accepted:true``)."""
        return len(self.kept)

    @property
    def changed(self) -> bool:
        return bool(self.decisions or self.kept)


def _knobs(rid: str, cfg: PrebakeConfig) -> dict[str, Any]:
    base = (RU.DEFAULT_A.get(rid) or RU.DEFAULT_B.get(rid) or RU.DEFAULT_C.get(rid)
            or RU.DEFAULT_R.get(rid) or {})
    return {**base, **cfg.rules.get(rid, {})}


def _descent_knobs(config: PrebakeConfig) -> dict[str, Any]:
    """R5's context-time knobs — the window edge is measured when the clip's context is built."""
    k = _knobs("R5", config)
    return {"descent_t_px": float(k["t_descent_px"]), "descent_window": int(k["window"])}


def decide_row(row: Mapping[str, Any], config: PrebakeConfig) -> RU.Decision | None:
    """The first enabled old-row rule that **rejects** ``row`` (``B4`` abstains, never rejects)."""
    for rid in config.enabled():
        fn = RU.A_RULES.get(rid) or RU.B_RULES.get(rid) or RU.R_RULES.get(rid)
        if fn is None:                                  # pragma: no cover - config guard
            raise ValueError(f"rule {rid!r} is not implemented")
        d = fn(row, **_knobs(rid, config))
        if d is not None and d.verdict == "reject":
            return d
    return None


def _check_records(records: Sequence[dict], clip_id: str) -> None:
    """One record per frame, frame-sorted — the schema the scorer relies on (§8 test 7)."""
    frames = [int(r["frame"]) for r in records]
    if frames != sorted(frames) or len(set(frames)) != len(frames):
        raise PrebakeContractError(f"{clip_id}: records are not one-per-frame/frame-sorted")


def _check_precedence(before: Sequence[dict], after: Sequence[dict], clip_id: str) -> None:
    """Assert the write kept §5.4: human rows untouched, ``deselected`` never written.

    Runs on every write (and in the tests).  A violation is a stop, never a repair: the
    one irreversible action in this design is overwriting a technician's deselection.  The
    stage may now *insert* rows, so the check is frame-keyed: every ``before`` row must still
    be there with the same payload, and every row that only exists in ``after`` must be a
    labelled (C) keep.
    """
    after_by_frame: dict[int, dict] = {}
    for a in after:
        f = int(a["frame"])
        if f in after_by_frame:
            raise PrebakeContractError(f"{clip_id}: duplicate frame {f} after write")
        after_by_frame[f] = a
    if len(before) != len(after):
        raise PrebakeContractError(
            f"{clip_id}: record count changed ({len(before)} -> {len(after)}); the table is "
            f"one-per-frame and n_frames must not change")
    before_frames: set[int] = set()
    for b in before:
        f = int(b["frame"])
        before_frames.add(f)
        a = after_by_frame.get(f)
        if a is None:
            raise PrebakeContractError(f"{clip_id}: row at frame {f} vanished")
        if "deselected" in a and "deselected" not in b:
            raise PrebakeContractError(f"{clip_id}: added 'deselected' at frame {f}")
        if b.get("deselected"):
            if dict(b) != dict(a):
                raise PrebakeContractError(f"{clip_id}: human-deselected frame {f} was modified")
            continue
        if a.get("deselected") != b.get("deselected"):
            raise PrebakeContractError(f"{clip_id}: flipped 'deselected' at frame {f}")
        if b.get("accepted") and not a.get("accepted"):
            if (a.get(AUTO) or {}).get("verdict") != "reject":
                raise PrebakeContractError(
                    f"{clip_id}: frame {f} was rejected without an auto verdict")
        filled = False
        if not b.get("accepted") and a.get("accepted"):
            auto = a.get(AUTO) or {}
            filled = bool(auto.get("verdict") == "keep" and a.get("source") == RAW_SOURCE
                          and b.get("tailset") is None and a.get("tailset") is not None)
            if not filled:
                raise PrebakeContractError(f"{clip_id}: old rejected frame {f} was re-accepted")
        b_payload = {k: v for k, v in b.items() if k not in ("accepted", AUTO)}
        a_payload = {k: v for k, v in a.items() if k not in ("accepted", AUTO)}
        if filled:
            for k in FILL_KEYS:
                b_payload.pop(k, None)
                a_payload.pop(k, None)
        if b_payload != a_payload:
            raise PrebakeContractError(f"{clip_id}: row payload changed at frame {f}")
    for f, a in after_by_frame.items():
        if f in before_frames:
            continue
        if a.get("deselected"):
            raise PrebakeContractError(f"{clip_id}: added row at {f} carries 'deselected'")
        if not a.get("accepted") or (a.get(AUTO) or {}).get("verdict") != "keep":
            raise PrebakeContractError(f"{clip_id}: unlabelled added row at frame {f}")


def _candidates(records: Sequence[dict], raw: Sequence[dict]) -> list[dict]:
    """The union's candidate set: raw rows with a tailset on a frame whose record is empty.

    ``detections.json`` is a dense one-row-per-frame table, so "new evidence" is a raw row at a
    frame the table already lists but with **null keypoints** (the detector saw nothing there).
    One-sentence rule — the old record owns a frame *when it carries a tailset*; a frame whose
    record has no body keypoint, no ``auto`` and ``deselected`` unset/false is candidate space
    for the raw pass.  A human-deselected row is never candidate space, and a raw row can never
    displace an existing accepted point, which is why (C) cannot remove a score by construction.
    """
    empty: dict[int, int] = {}
    for i, r in enumerate(records):
        if F.tailset(r) is not None or r.get("deselected") or r.get(AUTO):
            continue
        empty[int(r["frame"])] = i
    out: list[dict] = []
    for r in raw:
        if F.tailset(r) is None:
            continue
        if int(r["frame"]) not in empty:
            continue
        out.append(dict(r))
    return out


#: Record keys a (C) keep fills in on an otherwise empty row (``PLAN`` §5.2 record schema).
FILL_KEYS: tuple[str, ...] = ("nose", "tailset", "box_conf", "track_id", "source")


def _decide_candidates(out: list[dict], raw: Sequence[dict], config: PrebakeConfig,
                       *, clip_id: str, camera: str, plane: dict | None,
                       frame_size: Sequence[int],
                       gt_point: tuple[int, float, float] | None = None
                       ) -> tuple[list[dict], list[dict], R.ThreeFit | None, int, str | None]:
    """B5 collapse then the (C) keep-gate, against ``ref1`` — the survivors of (A)/(B).

    Fills the kept rows into ``out`` **in place** (each into its own empty frame record) and
    returns ``(kept_rows, rejected, three_fit, n_candidates, anomaly)``.  ``rejected`` was never
    written anywhere.  The reference is built from ``out`` *after* the old-row rejections, so C1
    interpolates between **surviving** points — the plan's §(C) guard.
    """
    cands = _candidates(out, raw)
    if not cands:
        return [], [], None, 0, None
    ctx1 = F.build_context(clip_id, camera, out, plane, frame_size, raw_records=cands,
                           gt_point=gt_point, **_descent_knobs(config))
    rows = [r for r in (F.features_for(c, ctx1, "raw") for c in cands) if r is not None]
    if not rows:
        return [], [], None, 0, None

    # Frame-level collapses first — B5 (a blob of stacked detections across frames) then R4
    # (a single frame that yielded more than one candidate).  ``dropped_by`` keeps the rule
    # that removed each frame, so a rejection report names the sentence that fired.
    dropped_by: dict[int, str] = {}
    if "B5" in config.rules:
        knobs = {**RU.DEFAULT_B["B5"], **config.rules.get("B5", {})}
        for clust in RU.collapse_candidates(rows, **knobs):
            if clust["collapsed"]:
                for f in clust["rejected_frames"]:
                    dropped_by.setdefault(int(f), "B5")
    if "R4" in config.rules:
        knobs = {**RU.DEFAULT_R["R4"], **config.rules.get("R4", {})}
        for stack in RU.one_body_per_frame(rows, **knobs):
            for f in stack["rejected_frames"]:
                dropped_by.setdefault(int(f), "R4")

    kept: list[dict] = []
    rejected: list[dict] = []
    for row in sorted(rows, key=lambda r: int(r["frame"])):
        frame = int(row["frame"])
        if frame in dropped_by:
            rejected.append({"frame": frame, "rule": dropped_by[frame]})
            continue
        d = RU.c_decision(row, config.rules)
        if d.verdict != "keep":
            rejected.append({"frame": frame, "rule": d.rule})
            continue
        kept.append({"frame": frame, "rule": d.as_auto(config.config_id), "row": row})

    n_accepted = len(ctx1.accepted)
    anomaly = None
    if kept and len(kept) > n_accepted:
        # A flight cannot have twice as many plausible points as the flight itself.
        anomaly = f"kept {len(kept)} new rows vs {n_accepted} accepted points"
        rejected.extend({"frame": k["frame"], "rule": "anomaly"} for k in kept)
        kept = []

    by_frame = {int(c["frame"]): c for c in cands}
    index = {int(r["frame"]): i for i, r in enumerate(out)}
    added: list[dict] = []
    for k in kept:
        frame = k["frame"]
        src, i = by_frame[frame], index[frame]
        old = out[i]
        if old.get("tailset") or old.get("deselected") or old.get(AUTO):
            raise PrebakeContractError(f"{clip_id}: frame {frame} is not candidate space")
        rec = dict(old)
        rec.update({"nose": src.get("nose"), "tailset": src.get("tailset"),
                    "box_conf": src.get("box_conf"), "track_id": src.get("track_id"),
                    "accepted": True, "source": RAW_SOURCE})
        rec[AUTO] = k["rule"]
        out[i] = rec
        added.append(rec)

    kept_pts = [{"frame": r["frame"], "x": float(r["tailset"][0]), "y": float(r["tailset"][1]),
                 "kp_conf": float(r["tailset"][2]) if len(r["tailset"]) > 2 else None}
                for r in added]
    three = R.three_fit([r for r in out if r.get(AUTO, {}).get("verdict") != "keep"], frame_size,
                        kept=kept_pts) if added else None
    return added, rejected, three, len(cands), anomaly


def _gt_point(cdir: Path) -> tuple[int, float, float] | None:
    """The operator's ground-truth landing pixel ``(frame, x_px, y_px)``, or ``None``.

    Only a placed pixel counts: ``ground_truth.json`` carries nulls on clips that were scored
    from the judge's number alone, and a null anchor must not be read as an anchor at 0,0.
    """
    p = cdir / "ground_truth.json"
    if not p.is_file():
        return None
    gt = M.read_json(p)
    f, x, y = gt.get("frame"), gt.get("x_px"), gt.get("y_px")
    if f is None or x is None or y is None:
        return None
    return int(f), float(x), float(y)


def prebake_clip(clip_dir: str | Path, *, config: PrebakeConfig,
                 raw: Sequence[dict] | None = None) -> PrebakeResult:
    """Decide one clip.  Reads its files; writes nothing (§5.1)."""
    cdir = Path(clip_dir)
    clip_id = cdir.name
    man = M.read_manifest(cdir)
    records = M.read_json(cdir / "detections.json")
    _check_records(records, clip_id)
    size = (int(man["meta"]["width"]), int(man["meta"]["height"]))
    plane = M.clip_plane(man)
    camera = camera_of(clip_id)
    if raw is None:
        raw = load_raw(clip_id, config.new_evidence)
    gt_point = _gt_point(cdir)
    ctx = F.build_context(clip_id, camera, records, plane, size, raw_records=raw,
                          gt_point=gt_point, **_descent_knobs(config))

    out = [dict(r) for r in records]
    decisions: dict[int, dict] = {}
    n_human = 0
    warnings: list[str] = []
    for i, rec in enumerate(out):
        row = F.features_for(rec, ctx, "old")
        if row is None:
            continue
        d = decide_row(row, config)
        if d is None:
            continue
        if rec.get("deselected"):
            n_human += 1                    # agreement with the technician, not an action
            continue
        if not rec.get("accepted"):
            continue                        # already rejected; nothing to decide (§5.4)
        decisions[int(rec["frame"])] = {**d.as_auto(config.config_id), "feature": d.feature}
        out[i]["accepted"] = False
        out[i][AUTO] = d.as_auto(config.config_id)

    added: list[dict] = []
    rejected_new: list[dict] = []
    n_candidates = 0
    anomaly = None
    if config.new_evidence and raw:
        added, rejected_new, _three_new, n_candidates, anomaly = _decide_candidates(
            out, raw, config, clip_id=clip_id, camera=camera, plane=plane, frame_size=size,
            gt_point=gt_point)
        if anomaly:
            warnings.append(f"{clip_id}: anomaly — {anomaly}; new rows dropped")

    _check_records(out, clip_id)
    three = None
    if decisions or added:
        three = R.three_fit(records, size, rejected_frames=decisions,
                            kept=[{"frame": a["frame"], "x": float(a["tailset"][0]),
                                   "y": float(a["tailset"][1]),
                                   "kp_conf": float(a["tailset"][2])} for a in added])
        if three.ref2 is None:
            warnings.append(f"{clip_id}: ref2 absent after {len(decisions)} reject(s), "
                            f"{len(added)} add(s)")
    return PrebakeResult(clip_id=clip_id, config=config, records=out, decisions=decisions,
                         n_fired_on_deselected=n_human, warnings=warnings, three_fit=three,
                         kept=added, rejected_new=rejected_new, anomaly=anomaly,
                         n_candidates=n_candidates)


def write_prebake(clip_dir: str | Path, result: PrebakeResult, *, base: str | Path | None = None,
                  run_id: str | None = None) -> dict[str, Any]:
    """Write a :class:`PrebakeResult` — the single writer of ``detections.json`` (§5.2).

    An unchanged result writes **nothing at all**, which is what makes the all-rules-off
    config byte-identical to its base (§8 test 3) rather than merely equal in meaning.
    """
    cdir = Path(clip_dir)
    if not result.changed:
        return {"clip_id": result.clip_id, "written": False, "n_rejected": 0, "n_added": 0}
    before = M.read_json(cdir / "detections.json")
    _check_precedence(before, result.records, result.clip_id)
    M.write_json(cdir / "detections.json", result.records)

    man = M.read_manifest(cdir)
    base_sha = None
    if base is not None:
        bfile = Path(base) / result.clip_id / "detections.json"
        base_sha = _sha_file(bfile) if bfile.is_file() else None
    man["prebake"] = {
        "config_id": result.config.config_id,
        "run_id": run_id,
        "base_sha256": base_sha,
        "decisions_sha256": _sha(result.decisions),
        "n_added": result.n_added,
        "n_rejected_old": result.n_rejected,
        "n_rejected_new": len(result.rejected_new),
    }
    man["auto_deselected_frames"] = sorted(result.decisions)
    man["auto_kept_frames"] = sorted(int(r["frame"]) for r in result.kept)
    if result.anomaly:
        man["prebake"]["anomaly"] = result.anomaly
    M.write_manifest(man, cdir)
    return {"clip_id": result.clip_id, "written": True, "n_rejected": result.n_rejected,
            "n_added": result.n_added, "frames": sorted(result.decisions),
            "kept_frames": man["auto_kept_frames"], "base_sha256": base_sha}


def restore_clip(clip_dir: str | Path, *, base: str | Path, names: Iterable[str] =
                 ("detections.json", "manifest.json")) -> dict[str, Any]:
    """Restore one clip byte-exactly from ``base`` and verify the sha (§8 test 5)."""
    cdir = Path(clip_dir)
    bdir = Path(base) / cdir.name
    out: dict[str, Any] = {"clip_id": cdir.name, "restored": [], "mismatch": []}
    for name in names:
        src = bdir / name
        if not src.is_file():
            continue
        shutil.copy2(src, cdir / name)
        if _sha_file(src) != _sha_file(cdir / name):
            out["mismatch"].append(name)
        else:
            out["restored"].append(name)
    if out["mismatch"]:
        raise PrebakeContractError(f"{cdir.name}: restore sha mismatch {out['mismatch']}")
    return out


def prepared_clip(clip_dir: str | Path) -> dict[str, Any]:
    """The ``{clip_id, points, plane_doc, gt, frame_size}`` dict ``suite.run_suite`` consumes."""
    cdir = Path(clip_dir)
    man = M.read_manifest(cdir)
    records = M.read_json(cdir / "detections.json")
    gt = (M.read_json(cdir / "ground_truth.json")
          if (cdir / "ground_truth.json").is_file() else {"gt_in": None, "judge_present": False})
    return {"clip_id": cdir.name, "points": F.accepted_points(records),
            "plane_doc": M.clip_plane(man), "gt": gt,
            "frame_size": [int(man["meta"]["width"]), int(man["meta"]["height"])]}


def prebake_suite(root: str | Path, clip_ids: Sequence[str],
                  config: PrebakeConfig) -> list[dict[str, Any]]:
    """Decide a suite in memory — the read-only preview of the bake (§5.1)."""
    root = Path(root)
    clips: list[dict[str, Any]] = []
    for cid in clip_ids:
        res = prebake_clip(root / cid, config=config)
        _check_precedence(M.read_json(root / cid / "detections.json"), res.records, cid)
        man = M.read_manifest(root / cid)
        gt = (M.read_json(root / cid / "ground_truth.json")
              if (root / cid / "ground_truth.json").is_file()
              else {"gt_in": None, "judge_present": False})
        clips.append({"clip_id": cid, "points": F.accepted_points(res.records),
                      "plane_doc": M.clip_plane(man), "gt": gt,
                      "frame_size": [int(man["meta"]["width"]), int(man["meta"]["height"])]})
    return clips


def bake_suite(base_root: str | Path, work_root: str | Path, clip_ids: Sequence[str],
               config: PrebakeConfig, *, run_id: str | None = None,
               stats: list[dict[str, Any]] | None = None
               ) -> list[dict[str, Any]]:
    """Bake ``base_root`` into ``work_root`` and return prepared clips for scoring.

    ``work_root`` is a scratch tree (``out/prebake/ab/<config_id>/work/``): the base copies
    are never written, so every config starts from the same bytes and no run can leak into
    the next.  Files are copied whole, then ``detections.json``/``manifest.json`` are the
    only ones the stage touches.  When ``stats`` is given, one per-clip record is appended
    (candidates / kept / rejected-new with their rule tally) so the A/B harness can report
    the D3 keep counts without re-reading the bake.
    """
    base_root, work_root = Path(base_root), Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, Any]] = []
    for cid in clip_ids:
        bdir, wdir = base_root / cid, work_root / cid
        wdir.mkdir(parents=True, exist_ok=True)
        for name in ("detections.json", "manifest.json", "ground_truth.json", "meta.json"):
            src = bdir / name
            if src.is_file():
                shutil.copy2(src, wdir / name)
        res = prebake_clip(bdir, config=config)
        write_prebake(wdir, res, base=base_root, run_id=run_id)
        clips.append(prepared_clip(wdir))
        if stats is not None:
            tally: dict[str, int] = {}
            for r in res.rejected_new:
                tally[r["rule"]] = tally.get(r["rule"], 0) + 1
            stats.append({"clip_id": cid, "n_candidates": res.n_candidates,
                          "n_added": res.n_added, "n_rejected_old": res.n_rejected,
                          "n_rejected_new": len(res.rejected_new),
                          "kept_frames": sorted(int(r["frame"]) for r in res.kept),
                          "rejected_rules": tally, "anomaly": res.anomaly})
    return clips
