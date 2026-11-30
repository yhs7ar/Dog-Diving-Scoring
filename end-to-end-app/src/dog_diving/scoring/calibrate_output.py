"""Opt-in per-camera output calibration with ``min_jumps=15`` fallback."""
from __future__ import annotations

import copy
from typing import Any, Iterable

import numpy as np

from . import two_view

SCHEMA = "dog_diving.output_calibration/1"
DEFAULT_MODE = "scale"
DEFAULT_TARGET = "judge_in"
DEFAULT_MIN_JUMPS = 15
MODES = ("off", "raw", "offset", "scale", "affine")
TARGETS = ("judge_in", "gt_in")
FALLBACK_MODES = ("scale", "offset")


def _normalize_camera(cam_or_clip: str) -> str:
    s = str(cam_or_clip)
    if s in ("camera0", "camera1"):
        return s
    if s in ("cam0", "cam1"):
        return f"camera{s[-1]}"
    return two_view.camera_of(s)


def _extract_sample(
    rec: dict[str, Any], target: str
) -> tuple[str, str | None, float, float] | None:
    """Extract ``(camera, jump_id, raw_distance_in, target_in)`` or ``None``."""
    score = rec.get("score")
    if not isinstance(score, dict):
        runs = rec.get("runs")
        if isinstance(runs, list) and runs and isinstance(runs[0], dict):
            score = runs[0].get("score")
    src = score if isinstance(score, dict) else rec
    if src.get("status", "ok") != "ok":
        return None
    raw_d = src.get("distance_in") if src.get("distance_in") is not None else rec.get("distance_in")
    if raw_d is None:
        raw_d = rec.get("d")
    gt = rec.get("gt") if isinstance(rec.get("gt"), dict) else {}
    if target == "judge_in" and gt and gt.get("judge_present") is False:
        return None
    tgt_val = rec.get(target) if rec.get(target) is not None else gt.get(target)
    if raw_d is None or tgt_val is None:
        return None
    clip_id = rec.get("clip_id")
    cam_hint = rec.get("camera") or rec.get("cam") or clip_id
    if not cam_hint:
        return None
    jump_id = rec.get("jump_id") or (two_view.jump_id_of(str(clip_id)) if clip_id else None)
    return _normalize_camera(str(cam_hint)), (str(jump_id) if jump_id is not None else None), float(raw_d), float(tgt_val)


def _fit_params(xs: np.ndarray, ys: np.ndarray, mode: str) -> tuple[float, float]:
    """Fit ``(a, b)`` for ``y = a * x + b`` under ``mode``."""
    if mode in ("off", "raw"):
        return 1.0, 0.0
    if mode == "offset":
        return 1.0, float(np.mean(ys - xs))
    if mode == "scale":
        denom = float(np.sum(xs * xs))
        return (float(np.sum(xs * ys)) / denom if denom > 1e-12 else 1.0), 0.0
    if mode == "affine":
        mx, my = float(xs.mean()), float(ys.mean())
        vx = float(np.sum((xs - mx) ** 2))
        if vx < 1e-12:
            return 1.0, my - mx
        a = float(np.sum((xs - mx) * (ys - my)) / vx)
        return a, my - a * mx
    raise ValueError(f"Unsupported calibration mode {mode!r}; expected one of {MODES}")


def _fit_camera_entry(
    cam: str,
    samples: list[tuple[str | None, float, float]],
    *,
    mode: str,
    target: str,
    min_jumps: int,
    fallback_mode: str,
) -> dict[str, Any]:
    """Fit and summarize one camera's calibration parameters."""
    n_samples = len(samples)
    jids = {jid for jid, _, _ in samples if jid is not None}
    n_jumps = len(jids) + sum(1 for jid, _, _ in samples if jid is None)
    if n_samples == 0:
        eff_mode, downgraded, a, b = "raw", (mode not in ("off", "raw")), 1.0, 0.0
        raw_mae = cal_mae = None
    else:
        downgraded = mode == "affine" and n_jumps < min_jumps
        eff_mode = fallback_mode if downgraded else mode
        xs = np.asarray([d for _, d, _ in samples], dtype=float)
        ys = np.asarray([t for _, _, t in samples], dtype=float)
        a, b = _fit_params(xs, ys, eff_mode)
        raw_mae = float(np.mean(np.abs(xs - ys)))
        cal_mae = float(np.mean(np.abs((a * xs + b) - ys)))
    return {
        "camera": cam,
        "requested_mode": mode,
        "effective_mode": eff_mode,
        "downgraded": bool(downgraded),
        "target": target,
        "n_samples": int(n_samples),
        "n_jumps": int(n_jumps),
        "min_jumps": int(min_jumps),
        "a": float(a),
        "b": float(b),
        "scale": float(a),
        "offset_in": float(b),
        "raw_mae_in": raw_mae,
        "cal_mae_in": cal_mae,
    }


def fit_camera_calibration(
    records: Iterable[dict[str, Any]],
    *,
    mode: str = DEFAULT_MODE,
    target: str = DEFAULT_TARGET,
    min_jumps: int = DEFAULT_MIN_JUMPS,
    fallback_mode: str = "scale",
) -> dict[str, Any]:
    """Fit per-camera output calibration from scored jump/clip records."""
    if mode not in MODES:
        raise ValueError(f"Unsupported calibration mode {mode!r}; expected one of {MODES}")
    if target not in TARGETS:
        raise ValueError(f"Unsupported calibration target {target!r}; expected one of {TARGETS}")
    if fallback_mode not in FALLBACK_MODES:
        raise ValueError(f"Unsupported fallback_mode {fallback_mode!r}; expected one of {FALLBACK_MODES}")
    if int(min_jumps) < 1:
        raise ValueError(f"min_jumps must be >= 1, got {min_jumps!r}")

    grouped: dict[str, list[tuple[str | None, float, float]]] = {}
    for rec in records:
        extracted = _extract_sample(rec, target)
        if extracted is None:
            continue
        cam, jid, raw_d, tgt_val = extracted
        grouped.setdefault(cam, []).append((jid, raw_d, tgt_val))

    cameras = {
        cam: _fit_camera_entry(
            cam, grouped[cam], mode=mode, target=target,
            min_jumps=int(min_jumps), fallback_mode=fallback_mode,
        )
        for cam in sorted(grouped)
    }
    return {
        "schema": SCHEMA,
        "mode": mode,
        "target": target,
        "min_jumps": int(min_jumps),
        "fallback_mode": fallback_mode,
        "cameras": cameras,
    }


def apply_camera_calibration(
    score_result: dict[str, Any],
    camera: str,
    cal_doc: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return a calibrated copy of ``score_result`` with ``fit['output_calibration']``.

    Gracefully falls back to uncalibrated output when ``cal_doc`` is ``None``,
    has no matching camera entry, or has ``n_samples == 0``.
    """
    out = copy.deepcopy(score_result)
    cameras = cal_doc.get("cameras") if isinstance(cal_doc, dict) else None
    cam_key = (
        camera if (isinstance(cameras, dict) and camera in cameras)
        else _normalize_camera(camera)
    )
    raw_in = out.get("distance_in")
    fit = out.setdefault("fit", {})

    if out.get("status") != "ok" or raw_in is None or not isinstance(cal_doc, dict):
        fit["output_calibration"] = {
            "camera": cam_key,
            "applied": False,
            "reason": "missing_calibration_doc" if not isinstance(cal_doc, dict) else "non_ok_score",
            "raw_distance_in": raw_in,
            "calibrated_distance_in": raw_in,
        }
        return out

    cam_cal = (
        cameras.get(cam_key) if isinstance(cameras, dict)
        else (cal_doc if ("a" in cal_doc or "b" in cal_doc) else None)
    )
    if not isinstance(cam_cal, dict) or cam_cal.get("n_samples", 1) == 0:
        fit["output_calibration"] = {
            "camera": cam_key,
            "applied": False,
            "reason": "insufficient_calibration_samples",
            "a": 1.0,
            "b": 0.0,
            "raw_distance_in": float(raw_in),
            "calibrated_distance_in": float(raw_in),
        }
        return out

    a = float(cam_cal.get("a", cam_cal.get("scale", 1.0)))
    b = float(cam_cal.get("b", cam_cal.get("offset_in", 0.0)))
    cal_in = float(a * float(raw_in) + b)
    out["distance_in"] = cal_in
    out["distance_ft"] = cal_in / 12.0
    fit["output_calibration"] = {
        "camera": cam_key,
        "applied": True,
        "mode": cam_cal.get("effective_mode", cal_doc.get("mode", DEFAULT_MODE)),
        "requested_mode": cam_cal.get("requested_mode", cal_doc.get("mode", DEFAULT_MODE)),
        "downgraded": bool(cam_cal.get("downgraded", False)),
        "target": cam_cal.get("target", cal_doc.get("target", DEFAULT_TARGET)),
        "a": a,
        "b": b,
        "raw_distance_in": float(raw_in),
        "calibrated_distance_in": cal_in,
        "n_jumps": cam_cal.get("n_jumps"),
    }
    return out
