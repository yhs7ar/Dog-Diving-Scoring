"""app_gui — Tkinter wiring for PLAN §5's A→F flow (M8 deliverable).

PLAN §5, ``app_gui.py`` — Tkinter flow (D5)::

    1. Load      — file picker; show frame 0, resolution/fps/frame count; run the
                   stability check; block with a clear message if `unusable`.
    2. Calibrate — New Plane: one button that (re)makes the quad, runs the waterline detector on
                   the clip's first frames, snaps the quad onto the detected lines (far edge short,
                   near edge long) and arms the Snap to Waterline toggle; the pool's two short ends
                   are detected as well as its two long waterlines, and X = 0 lands on whichever end
                   the orientation control selects.  Plus two anchors (near dock / opposite dock),
                   Re-fit Waterline, Flip Plane (left-right, which changes the NUMBER scale only)
                   and Complete.  **One plane per competition**: the plane is set once after the rig
                   is placed and reused for every clip — it is NOT keyed to a clip.  The dropdown
                   lists every previously saved plane (no "auto"); saving prompts for a prefix and
                   writes ``planes/<prefix>_<timestamp>.pool.json``, and the last choice is
                   remembered so it survives an app restart.
    3. Process   — `Run` in a worker thread; progress bar with frame count and ETA
                   (measured throughput, not guessed); `Cancel`; "using cached
                   tracks" indicator; a quick `Preview on this frame` button.
    4. Review    — frame slider + prev/next/+/-5/+/-10; frame canvas with the trajectory, the arc,
                   the lost points and the tailset X drawn as zoom-scaled canvas items (1 px dashed at
                   fit, 2-3 px closed when zoomed in) under an *element opacity* slider that starts at
                   10 %; the plan view where the candidate table used to be; a point list plus a
                   drag-a-box deselect mode; Correct Entry, which arms a drag mode that moves the
                   tailset X (a small dot under the pointer) and cuts the trajectory where it is
                   dropped; Set entry frame / entry = slider frame for the frame-based override;
                   a **scoring-method switch** — *Trajectory arc (2-D)* / *Trajectory plane (3-D)* —
                   which changes the drawn curve, the scored number and the exported arc together;
                   export buttons.
    5. Results   — distance in ft/in with +/-, calibration residuals, stability
                   verdict, uncertainty breakdown, export annotated MP4 / still PNG
                   / JSON / TXT; session log pane.

    Threading rule: inference and rendering never run on the Tk main thread; the GUI
    stays responsive and cancellable.

Where this file closes a gap PLAN §5 does not have
---------------------------------------------------
PLAN §5 asks for per-frame progress **with ETA** and a **Cancel** button, but
``cli_run.run_clip`` — the Run-button call — exposes neither: its ``progress`` is
``progress(stage, {})`` with no frame counts, and it has **no cancel parameter at
all**.  The long stage by far is detection, and ``detect.detect_clip`` *does* take
``progress_cb(done, total, eta_s)`` and a ``cancel_event``.  So the worker drives
detection directly and then calls ``run_clip`` with a warm cache to emit PLAN §7's
artifact set.  Established by ``out/_m8_gate/gui_contract_probe.py`` (Q1/Q2/Q5).

The honest consequences, surfaced in the UI rather than hidden:

* **Cancel reaches inference only.**  It cannot interrupt trajectory / contact /
  annotate / encode, because ``run_clip`` offers no hook.  The Process pane says so.
* **A warm cache never consults ``cancel_event``** — ``detect_clip`` returns from the
  cache immediately, which is also why Run is fast on a second pass.  A cancelled run
  never writes the cache, so it can never be mistaken for a complete one.
* **M8's PLAN §11 gate is "full manual run end-to-end on one clip without touching the
  CLI"** — that click-through IS the gate and it needs a person.  This file makes the
  flow possible, and its logic (frame selection, live readout, calibration wiring,
  cancellable pipeline, artifact export) is exercised headlessly by
  ``src/tests/test_m8_gui.py``.  It does not and cannot self-certify the milestone;
  see HANDOFF.

Deliberately NOT implemented here: the "current team / previous team / accept score"
session model from ``GUI Brainstorm - Dog Diving.pdf``.  HANDOFF open item 16 records
it as a **team** decision ("do not invent it").  This file implements PLAN §5's flow.

Run::

    PYTHONPATH=src <venv-python> src/app_gui.py [--clip data/clips/18-07.mp4]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import cli_run  # noqa: E402
from dog_diving.pool import pipeline as pipeline_mod  # noqa: E402
from dog_diving.pool import plane as plane_mod  # noqa: E402
from dog_diving import annotate as annotate_mod  # noqa: E402
from dog_diving import app_logging # noqa: E402
from dog_diving import calibration as calibration_mod  # noqa: E402
from dog_diving import detect as detect_mod  # noqa: E402
from dog_diving import distance as distance_mod  # noqa: E402
from dog_diving import measure as measure_mod  # noqa: E402
from dog_diving import report as report_mod  # noqa: E402
from dog_diving import replay as replay_mod  # noqa: E402
from dog_diving import ledger as ledger_mod  # noqa: E402
from dog_diving import stability as stability_mod  # noqa: E402
from dog_diving import waterline as waterline_mod  # noqa: E402
from dog_diving.pool import seed as seed_mod  # noqa: E402
from dog_diving import trajectory as trajectory_mod  # noqa: E402
from dog_diving import video as video_mod  # noqa: E402
from dog_diving.pool import calib as pool_calib_mod  # noqa: E402
from dog_diving.config import (  # noqa: E402
    ACTIVE_PLANE_PATH,
    CALIB_DIR,
    CAPTURE_SECONDS,
    CLIP_DIR,
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_KP_CONF,
    DOG_NAMES_PATH,
    LEDGER_PATH,
    MIN_ACCEPTED_POINTS,
    MODELS_DIR,
    MODEL_SELECTION_NOTE,
    OUT_DIR,
    PLANES_DIR,
    POOL_WIDTH_FT,
    dog_specs,
    spec_for_path,
)
# Safe import: allows the app to run on Windows without pyzed installed
try:
    from dog_diving.zed_recorder import DualZEDXLiveBuffer, HAS_ZED_SDK
except ImportError:
    DualZEDXLiveBuffer = None
    HAS_ZED_SDK = False

#: Durable-log mirror for the GUI session log and worker-thread diagnostics.
LOGGER = logging.getLogger("dog_diving.app_gui")

VIDEO_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
CALIB_FRAME_DEFAULT = 0
MAX_ZOOM = 16.0          # 1 image px becomes 16 canvas px; above this the frame is unreadable
ZOOM_STEPS = (1.0, 2.0, 4.0, 8.0, 16.0)
#: Shown in the backbone combobox when the selected checkpoint is not declared in
#: ``config.MODEL_REGISTRY`` (a browsed file, or the vendored ``best.pt``) — the file choice then
#: decides, and the scale box says so rather than guessing a backbone from the file name.
SCALE_CUSTOM_LABEL = "custom (file choice)"

#: How much of a clip the waterline detector looks at (operator order 2026-10-21: *"use the first 90
#: frames"*, after trying 10).  The old path searched for a 60-150 frame calm window guided by the
#: pose detector, which needed a finished run; the opening frames are the ones the operator is looking
#: at and nothing has swum into the water yet.  Measured on video004 seg01 (92 frames, 960x600):
#: 10 frames finds only the near waterline in 0.4 s, 90 frames finds far+near in 2.1 s — the temporal
#: noise map needs the longer window to separate the far wall from the sky.
SEED_FRAME_COUNT = 90

#: The two +x anchors, in feet from the dock: the quad's dock-side edge and its far edge.  The
#: defaults are the whole 35 ft pool, which is what a new plane starts as.
SEED_ANCHOR_NEAR_FT = 10.0
SEED_ANCHOR_FAR_FT = 15.0

#: The snap toggle's four boxes, in the order they appear: plane side -> label.  ``back``/``front``
#: are the two long waterlines (far/near), ``left``/``right`` the pool's two short ends (X = 0/X = L).
SNAP_SIDE_LABELS = (("back", "Top"), ("front", "Bottom"), ("left", "Left"), ("right", "Right"))

#: Which box is checked when the pane is built: the far waterline only.  Operator order 2026-10-21 —
#: *"start with Snap on only for the top waterline"* — a fresh quad is placed against the far line
#: first, and the other three edges stay free for the operator to drag.
SNAP_DEFAULT_SIDE = "back"

#: The blue primary-action colours.  ``tk.Button`` is used for these: the Windows ``vista`` ttk theme
#: paints ttk buttons itself and ignores ``background``, so a ttk "blue" button is a grey one.
PRIMARY_BG = "#1f6feb"
PRIMARY_BG_ACTIVE = "#388bfd"

#: Review's element opacity at startup, in percent (operator order 2026-10-21, revised: *"set opacity
#: at 90% default"*).  Tk cannot alpha-composite canvas items over a photo, so :meth:`App._blend`
#: applies the same arithmetic an alpha blend would — colour = a*ink + (1-a)*the frame pixel under it.
OPACITY_DEFAULT_PCT = 90.0

#: Review's GRID opacity at startup, in percent — a slider of its own (operator order 2026-10-28:
#: *"add another opacity slider for the grid and only the grid"*).  The lattice covers the whole pool
#: and the trajectory, points and entry mark sit on top of the dog: wanting to read one is not the
#: same as wanting to read the other, so they are separate controls.  Same 90 % default, so an
#: untouched app looks exactly as it did.
GRID_OPACITY_DEFAULT_PCT = 90.0

#: Grab radius, in SCREEN px, for taking hold of the entry marker.  Screen px so it behaves the same
#: at every zoom instead of demanding a pixel-perfect hit on a 3 px mark.
ENTRY_GRAB_PX = 14.0

#: The entry/tailset marker's red — the same red ``annotate.C_POINT`` puts in the exported still, so
#: what Review shows and what the still shows are one style rather than two.
ENTRY_INK = "#ff4040"

#: The Review lattice's colours — the same values ``plane.draw_grid_on`` bakes into an exported
#: still, so the canvas lattice and the still's lattice are one lattice rather than two greens.
GRID_MAJOR = "#78d278"
GRID_MINOR = "#557355"
GRID_LABEL = "#96f096"
GRID_DATUM = "#ff783c"
#: How much of the element opacity the lattice keeps ABOVE the landing row (that function's own
#: ``fade_alpha``), so the dog on its final frame is not covered by the grid behind it.
GRID_FADE_ALPHA = 0.35


# ===========================================================================
# Non-Tk core — everything below this divider is importable and testable
# without a display.
# ===========================================================================
@dataclass
class Progress:
    """One progress report from the worker to the UI."""

    stage: str
    done: int = 0
    total: int = 0
    eta_s: float | None = None
    from_cache: bool | None = None
    message: str = ""

    @property
    def fraction(self) -> float:
        return (self.done / self.total) if self.total else 0.0

    def label(self) -> str:
        if self.stage == "detect" and self.total:
            eta = f"  ETA {self.eta_s:.0f}s" if self.eta_s is not None else ""
            return f"detect {self.done}/{self.total} frames{eta}"
        return self.stage


@dataclass
class PipelineOutcome:
    detect: Any | None = None
    run: dict[str, Any] | None = None
    cancelled: bool = False
    error: str | None = None
    tb: str | None = None


def run_pipeline(
    clip: str | Path,
    *,
    calib: dict | None = None,
    calib_path: str | None = None,
    pool_calib: dict | None = None,
    pool_calib_path: str | None = None,
    pool_height_ft: float = 0.0,
    cfg: detect_mod.DetectConfig | None = None,
    out_dir: str | Path | None = None,
    contact: str | int |None = "auto",
    manual_point: tuple[float, float] | None = None,
    subclip: tuple[int, int] | None = None,
    use_cache: bool = True,
    model: Any | None = None,
    draw: bool = True,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[Progress], None] | None = None,
    min_points: int | None = None,
) -> PipelineOutcome:
    """Detect (cancellable, per-frame) then finish through ``run_clip`` (warm cache).

    ``min_points`` is the operator's adaptive-threshold minimum (2026-10-12): the detection stage
    here is ``detect.detect_clip_adaptive``, and ``run_clip`` is called with the same value so the
    artifacts describe the same detection this pane displayed.  Both calls resolve to the same cache
    entries, so the second one is free.  ``min_points=0`` restores the fixed thresholds.

    Never raises: a failure comes back as ``PipelineOutcome.error`` so the worker
    thread can always report something to the UI.
    """
    clip = Path(clip)
    from dog_diving import pipeline_config as pipeline_config_mod
    is_v5 = pipeline_config_mod.DEFAULT_PIPELINE_VERSION == "v5"
    cfg = cfg or (
        detect_mod.DetectConfig(imgsz=DEFAULT_IMGSZ, conf=0.01, kp_conf=0.15, max_det=3)
        if is_v5
        else detect_mod.DetectConfig(imgsz=DEFAULT_IMGSZ, conf=DEFAULT_CONF, kp_conf=DEFAULT_KP_CONF)
    )

    def emit(**kw: Any) -> None:
        if on_progress is not None:
            on_progress(Progress(**kw))

    def frame_cb(done: int, total: int, eta_s: float) -> None:
        emit(stage="detect", done=int(done), total=int(total), eta_s=eta_s)

    def stage_cb(stage: str, _payload: dict) -> None:
        emit(stage=stage, message=stage)

    try:
        if is_v5:
            det = detect_mod.detect_clip(
                clip, cfg, progress_cb=frame_cb, cancel_event=cancel_event,
                frame_range=subclip, out_dir=out_dir, use_cache=use_cache, model=model,
            )
        else:
            det = detect_mod.detect_clip_adaptive(
                clip, cfg, progress_cb=frame_cb, cancel_event=cancel_event,
                frame_range=subclip, out_dir=out_dir, use_cache=use_cache, model=model,
                min_points=min_points,
            )
        cancelled = bool((getattr(det, "timings", None) or {}).get("cancelled"))
        emit(
            stage="detect",
            done=int(det.n_frames_processed),
            total=int(det.n_frames_processed),
            from_cache=bool(det.from_cache),
            message="cancelled" if cancelled else ("cached" if det.from_cache else "detected"),
        )
        if cancelled:
            return PipelineOutcome(detect=det, cancelled=True)

        run = cli_run.run_clip(
            clip, calib=calib, calib_path=calib_path, detect_cfg=cfg, out_dir=out_dir,
            contact=contact, manual_point=manual_point, subclip=subclip,
            use_cache=use_cache, model=model, draw=draw, progress=stage_cb,
            pool_calib=pool_calib, pool_calib_path=pool_calib_path,
            pool_height_ft=float(pool_height_ft), min_points=min_points,
        )
        emit(stage="done", message="complete")
        return PipelineOutcome(detect=det, run=run)
    except Exception as exc:  # noqa: BLE001 - the UI must always get a report
        emit(stage="error", message=f"{type(exc).__name__}: {exc}")
        return PipelineOutcome(error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc())


def read_frame(clip: str | Path, index: int):
    """One frame by index, via ``video.iter_frames`` (never CAP_PROP_POS_FRAMES seeking —
    that is unreliable on the VFR MOVs, M1)."""
    idx = max(0, int(index))
    for _i, fr in video_mod.iter_frames(clip, start=idx, stop=idx + 1):
        return fr
    return None


def annotated_frame(
    clip: str | Path,
    index: int,
    *,
    traj: Any | None = None,
    contact: Any | None = None,
    calib: dict | None = None,
    measurement: dict | None = None,
    show_grid: bool = True,
    pool_doc: dict | None = None,
    pool_result: dict | None = None,
    entry_mark: bool = True,
    fade_above_y: float | None = None,
    arc: dict | None = None,
    excluded: set[int] | tuple[int, ...] = (),
):
    """The overlay the Review canvas shows for an arbitrary frame."""
    fr = read_frame(clip, index)
    if fr is None:
        return None
    return annotate_mod.draw_frame(
        fr, frame_idx=int(index), traj=traj, contact=contact, calib=calib,
        measurement=measurement, show_grid=show_grid, show_candidates=False,
        banner=False,
        pool_doc=pool_doc, pool_result=pool_result, entry_mark=entry_mark,
        fade_above_y=fade_above_y, arc=arc, excluded=excluded,
    )


def confidence_badge_spec(sigma_in: Any) -> dict[str, str]:
    """Return tier label, badge text, and colors for RSS ``sigma_in`` (in inches).

    Tiers align with Proposal accuracy targets:
      * High (<= 3.0 in): green — within primary +/-3 in target.
      * Moderate (3.0 < sigma <= 6.0 in): amber — within PoC +/-6 in threshold; Verify.
      * Low / Unavailable (> 6.0 in or None): red — Judge Review Required.
    """
    if sigma_in is not None:
        try:
            s = float(sigma_in)
            if math.isfinite(s) and s >= 0.0:
                if s <= 3.0:
                    return {
                        "tier": "High",
                        "text": f"HIGH (±{s:.2f} in)",
                        "fg": "#1b5e20",
                        "bg": "#e8f5e9",
                    }
                if s <= 6.0:
                    return {
                        "tier": "Moderate",
                        "text": f"VERIFY (±{s:.2f} in)",
                        "fg": "#8a5300",
                        "bg": "#fff8e1",
                    }
                return {
                    "tier": "Low",
                    "text": f"JUDGE REVIEW REQUIRED (±{s:.2f} in)",
                    "fg": "#b71c1c",
                    "bg": "#fdecea",
                }
        except (TypeError, ValueError):
            pass
    return {
        "tier": "Unavailable",
        "text": "JUDGE REVIEW REQUIRED",
        "fg": "#b71c1c",
        "bg": "#fdecea",
    }


def format_sigma_breakdown(meas: dict | None) -> str:
    """Format all RSS uncertainty factors contributing to ``sigma_in`` for display."""
    if not meas:
        return "No measurement available."
    sigma_in = meas.get("sigma_in")
    terms = meas.get("sigma_terms") or {}
    if sigma_in is None and not terms:
        return "Uncertainty unavailable — no RSS terms (missing calibration or failed fit)."

    def _fmt(v: Any, suffix: str = " in", prec: int = 3) -> str:
        if v is None:
            return "—"
        try:
            return f"{float(v):.{prec}f}{suffix}"
        except (TypeError, ValueError):
            return "—"

    if "kp_in" in terms or "px_in" in terms:
        kp_in = terms.get("kp_in")
        kp_fit = terms.get("kp_fit_in")
        kp_floor = terms.get("kp_floor_in")
        px_in = terms.get("px_in")
        s_px = terms.get("s_px_in_per_px")
        return (
            f"Combined uncertainty: ±{_fmt(sigma_in, ' in', 2)} — combines flight-path wobble and camera pixel precision.\n"
            f"• Flight-path fit (σ_kp): {_fmt(kp_in)} — how closely the detected points follow a smooth jump arc (fit {_fmt(kp_fit)}, 0.5% distance minimum {_fmt(kp_floor)}).\n"
            f"• Pixel precision (σ_px): {_fmt(px_in)} — rounding uncertainty from video pixel size at the landing spot ({_fmt(s_px, ' in/px', 2)})."
        )

    parts = [f"{k}={_fmt(v, '', 3)}" for k, v in terms.items()]
    return f"σ_in = ±{_fmt(sigma_in, ' in', 2)}  |  terms: " + (", ".join(parts) if parts else "—")


def measurement_rows(meas: dict | None) -> list[tuple[str, str]]:
    """Results-pane rows.  Inches stay ``None`` without a calibration — never invented."""
    if not meas:
        return []
    def num(key: str, unit: str = "", prec: int = 2) -> str:
        v = meas.get(key)
        return "—" if v is None else f"{v:.{prec}f}{unit}"
    total = meas.get("total_inches")
    route = str(meas.get("route") or "")
    if total is not None:
        disp = meas.get("display")
    elif route == measure_mod.ROUTE:
        disp = "n/a (no final detection)"
    else:
        disp = "n/a (no plane calibration)"
    rows = [
        ("Distance", str(disp or "—")),
        ("Total inches", "—" if total is None else f"{total:.2f}"),
        ("Route", route or "—"),
        ("Frame (final detection)", "—" if meas.get("frame") is None else str(meas.get("frame"))),
        ("Transverse", "—" if meas.get("transverse_ft") is None
            else f"{meas['transverse_ft']:.2f} ft"),
    ]
    if route == measure_mod.ROUTE:
        extra = [
            ("Point source", str(meas.get("point_source") or "—")),
            ("Measured at (px)", "—" if meas.get("x_px") is None
                else f"({meas['x_px']:.1f}, {meas['y_px']:.1f})"),
            ("Calibration", "plane (PLAN §15)"),
        ]
        if meas.get("excluded_frames"):
            extra.append(("Deselected in Review",
                          f"{len(meas['excluded_frames'])} point(s) out of the trajectory"))
        if meas.get("entry_override"):
            extra.append(("Entry frame (operator)",
                          f"{meas.get('frame')} — this point, not the final detection"))
        return rows + extra
    if route == measure_mod.ROUTE_ARC3D:
        # The 3-D trajectory-plane method: the number is the world arc's water crossing, so the
        # rows that matter are the crossing frame, how far past the data it was extrapolated, and
        # the two residuals (plane and arc) that say how well the inputs supported it.
        extra = [
            ("Scoring method", "trajectory plane (3-D)"),
            ("Crossing frame", "—" if meas.get("crossing_frame") is None
                else f"{float(meas['crossing_frame']):.1f}"),
            ("Extrapolated past data", "—" if meas.get("extrap_frames") is None
                else f"{float(meas['extrap_frames']):+.1f} frame(s)"),
            ("Arc RMS (world)", "—" if meas.get("arc_rms_ft") is None
                else f"{float(meas['arc_rms_ft']):.3f} ft"),
            ("Plane RMS (horizontal)", "—" if meas.get("plane_rms_ft") is None
                else f"{float(meas['plane_rms_ft']):.3f} ft"),
            ("Water level", "—" if meas.get("water_z_ft") is None
                else f"{float(meas['water_z_ft']):+.2f} ft"),
            ("Measured at (px, reprojected)", "—" if meas.get("x_px") is None
                else f"({meas['x_px']:.1f}, {meas['y_px']:.1f})"),
        ]
        if meas.get("excluded_frames"):
            extra.append(("Deselected in Review",
                          f"{len(meas['excluded_frames'])} point(s) out of the trajectory"))
        return rows + extra
    badge = confidence_badge_spec(meas.get("sigma_in"))
    return rows + [
        ("Uncertainty", "—" if meas.get("sigma_in") is None else f"± {meas['sigma_in']:.2f} in"),
        ("Confidence", badge["tier"]),
        ("Uncertainty complete", str(meas.get("sigma_complete"))),
        ("Point source", str(meas.get("point_source") or "—")),
        ("Measured at (px)", "—" if meas.get("x_px") is None
            else f"({meas['x_px']:.1f}, {meas['y_px']:.1f})"),
        ("Calibration", str(meas.get("calib_setup_id") or "none")),
        ("Waterline gap", num("waterline_gap_in", " in")),
    ]


def residual_rows(calib: dict | None) -> list[tuple[str, str, str]]:
    """PLAN §5 step 2's residual table: mark, x_px, per-mark error."""
    if not calib:
        return []
    marks = calib.get("marks") or []
    errs = (calib.get("fit") or {}).get("per_mark_error_in") or []
    rows = []
    for i, m in enumerate(marks):
        err = errs[i] if i < len(errs) else None
        rows.append((
            str(m.get("label", f"#{i}")),
            f"{float(m['x_px']):.2f}",
            "—" if err is None else f"{err:+.2f}",
        ))
    return rows


def ladder_rows(ladder: dict | None) -> list[tuple[str, str]]:
    """The adaptive-threshold ladder's rows for the Results pane (operator feature, 2026-10-12).

    Shown rather than hidden because a lowered threshold changes *which* points the distance rests
    on: on the slow-mo corpus clip 75 of the 78 accepted points were bought by lowering `conf` to
    0.06, and the measured eye-check on that clip found the added points on empty sky and on a
    person at the pool edge.
    """
    if not ladder:
        return []
    if ladder.get("disabled"):
        return [("threshold ladder", "off — fixed thresholds (min_points=0)")]
    ch = ladder.get("chosen") or {}
    rows = [
        ("threshold ladder",
         f"min {ladder.get('min_points')} pt -> imgsz={ch.get('imgsz')} conf={ch.get('conf')} "
         f"kp_conf={ch.get('kp_conf')}"),
        ("ladder points",
         f"{ladder.get('n_points')} accepted, {ladder.get('n_low_conf_points')} low-conf (admitted "
         f"only below conf={ch.get('base_conf')} / kp_conf={ch.get('base_kp_conf')})"),
        ("ladder rungs",
         f"{len(ladder.get('rungs') or [])} rung(s) tried"
         + (f"; imgsz escalated {ladder.get('imgsz_tried')}"
            if ladder.get("imgsz_escalated") else "")),
    ]
    if ladder.get("below_min_points"):
        rows.append(("ladder WARNING", "BELOW MINIMUM even at the floor rung"))
    return rows


def pool_rows(pool_result: dict | None, pool_doc: dict | None) -> list[tuple[str, str]]:
    """Results-pane rows for the 3-D route.  Empty when the route did not run.

    Kept separate from :func:`measurement_rows` so the 1-D measurement's rows stay exactly as they
    were — the 3-D entry is an *addition* to the pane, not a replacement, because the cross-check
    between the two routes is the evidence that either is right.
    """
    rows: list[tuple[str, str]] = []
    if pool_doc is not None:
        water = pool_doc.get("water") or {}
        rows.append(("pool setup", f"{pool_doc.get('setup_id')} ({pool_doc.get('route')})"))
        if water.get("z_ft") is not None:
            rows.append(("water plane", f"z = {float(water['z_ft']):.3f} ft "
                                        f"(method {water.get('method')})"))
    if pool_result is None:
        return rows
    entry = pool_result.get("entry") or {}
    if entry.get("X_ft") is not None and entry.get("Y_ft") is not None:
        rows.append(("3-D entry (X, Y)", f"({float(entry['X_ft']):.2f}, {float(entry['Y_ft']):.2f}) ft"))
        rows.append(("3-D plank length", f"{float(entry['distance_ft']):.2f} ft "
                                         f"= {float(entry['distance_in']):.2f} in"))
        rows.append(("3-D transverse", f"{float(entry['transverse_ft']):.2f} ft"))
        rows.append(("3-D entry source", f"{entry.get('point_source')} @ {entry.get('frame')}"))
        if entry.get("height_assumed_ft") is not None:
            rows.append(("height assumed", f"{float(entry['height_assumed_ft']):.2f} ft"))
        pb = entry.get("parallax") or {}
        if pb.get("ok"):
            rows.append(("parallax if height real",
                         f"{abs(pb['dX_in']):.1f} in "
                         f"({'short' if pb['short'] else 'long'})"))
    else:
        rows.append(("3-D entry", "none (see notes)"))
    cc = pool_result.get("cross_check") or {}
    if cc.get("compared"):
        rows.append(("route cross-check",
                     f"3-D {cc['d3d_in']:.2f} in vs 1-D {cc['d1d_in']:.2f} in "
                     f"({cc['diff_in']:+.2f} in, {'AGREE' if cc['agree'] else 'DISAGREE'})"))
    flags = [k for k, v in (pool_result.get("flags") or {}).items() if v]
    if flags:
        rows.append(("3-D flags", ", ".join(sorted(flags))))
    return rows


def gate_rows(calib: dict | None) -> list[tuple[str, str, bool]]:
    """PLAN §4.3's G1–G5 as (gate, detail, passed)."""
    if not calib:
        return []
    out = []
    for name, g in calibration_mod.validate_gates(calib).items():
        label = f"{name}: {'PASS' if g['pass'] else 'FAIL'}"
        if g.get("warn"):
            label += " (warn)"
        out.append((label, str(g.get("detail", "")), bool(g["pass"])))
    return out


def _finite2(p) -> bool:
    """True when a projected point is a real, finite 2-D pixel."""
    try:
        return bool(math.isfinite(float(p[0])) and math.isfinite(float(p[1])))
    except (TypeError, ValueError, IndexError):
        return False


def guard_frame(canvas_w: int, canvas_h: int, img_w: int, img_h: int) -> float:
    """Scale factor that fits an image inside a canvas without upscaling."""
    if img_w <= 0 or img_h <= 0:
        return 1.0
    return min(1.0, canvas_w / img_w, canvas_h / img_h)


def _hex_rgb(colour: str) -> tuple[int, int, int]:
    """``"#rrggbb"`` -> ``(r, g, b)``.  Tk colour names fall back to mid-grey rather than raising."""
    try:
        s = str(colour).lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except (ValueError, IndexError):
        return (128, 128, 128)


@dataclass
class ReviewState:
    """PLAN §5 step 4's frame picker + live readout, with no Tk in it."""

    clip: Path
    traj: Any
    contact: Any
    calib: dict | None
    image_size: tuple[int, int]
    n_frames: int = 0
    manual_point: tuple[float, float] | None = None
    #: The pool document the run used.  When it is a PLANE document, Review measures from ITS
    #: homography — the same map the calibration claims — and the 1-D number becomes a comparison.
    pool_doc: dict | None = None
    #: Frames the operator clicked OUT of the fitted arc.  The *measurement* is untouched (PLAN §16.2
    #: takes the final detection, not the arc) — this only changes the arc that is drawn and reported.
    excluded: set[int] = field(default_factory=set)
    #: The frame whose detection is taken as the water-entry point (operator order 2026-10-21).  None
    #: means the PLAN §16.2 rule: the final accepted detection.  This one DOES change the number —
    #: it is the scoring override, and it is recorded as one.
    entry_frame: int | None = None
    #: When True the entry follows the frame slider, so stepping frames walks the 2D->3D translation
    #: live instead of needing a click per candidate frame.
    entry_live: bool = False
    #: **The scoring/drawing method** (operator switch, 2026-11-01).  ``"arc"`` = the rule this class
    #: was built around: the image-space arc, the final detection assumed on the plane.  ``"plane"`` =
    #: the 3-D trajectory plane: the track is unprojected, a world-space arc is fitted, and the entry
    #: is where ``Z(t)`` crosses the water.  It changes what Review DRAWS and what it SCORES, from one
    #: flag, so the picture and the number cannot come from different methods.
    space: str = measure_mod.SPACE_ARC
    #: The cached 3-D fit (``measure.trajectory_plane_fit``) and the key it was computed for.  Cached
    #: because the overlay is redrawn on every mouse move in *Correct Entry* mode, and a RANSAC fit
    #: per motion event would be visible lag.  Invalidated by any change to the points or the cutoff.
    _plane_fit: dict | None = field(default=None, repr=False)
    _plane_key: Any = field(default=None, repr=False)

    def _fit_key(self) -> tuple:
        """What the cached 3-D fit depends on.  Anything that changes the points changes this."""
        return (self.space, frozenset(self.excluded), self.cutoff(),
                id(self.pool_doc), id(self.traj))

    def plane_fit(self) -> dict:
        """The 3-D trajectory-plane fit for the current selection, computed at most once per change.

        Returns the failure dict from ``measure.trajectory_plane_fit`` when it cannot answer; callers
        report that rather than drawing or scoring something else.
        """
        key = self._fit_key()
        if self._plane_fit is not None and self._plane_key == key:
            return self._plane_fit
        self._plane_fit = measure_mod.trajectory_plane_fit(
            self.traj, self.pool_doc, excluded=self.excluded, frame=self.cutoff())
        self._plane_key = key
        return self._plane_fit

    def invalidate_plane_fit(self) -> None:
        """Drop the cached fit.  Called whenever a mutation bypasses the key (defensive)."""
        self._plane_fit = None
        self._plane_key = None

    def set_space(self, space: str) -> str:
        """Switch the scoring method.  Returns the space actually set (validated, not trusted)."""
        space = str(space).lower()
        if space not in measure_mod.SPACES:
            space = measure_mod.SPACE_ARC
        self.space = space
        self.invalidate_plane_fit()
        return space

    def cutoff(self) -> int | None:
        """The frame the trajectory is drawn to and measured at, or None for the whole flight."""
        if self.entry_live and self.frame is not None:
            return self._snap(int(self.frame))
        if self.entry_frame is not None:
            return int(self.entry_frame)
        return None

    def _snap(self, frame: int) -> int:
        """The nearest KEPT detection's frame — an entry frame is never a frame with no point."""
        pts = measure_mod.kept_points(self.traj, self.excluded)
        if not pts:
            return int(frame)
        return int(min(pts, key=lambda p: abs(int(p["frame"]) - int(frame)))["frame"])

    def set_entry_frame(self, frame: int | None) -> int | None:
        """Pin (or clear) the entry frame, snapped to a detection that exists and is kept."""
        self.entry_frame = None if frame is None else self._snap(int(frame))
        return self.entry_frame

    def draw_points(self, *, kept_only: bool = True) -> list[dict]:
        """The points the canvas draws: kept, and no later than the entry frame."""
        pts = (measure_mod.kept_points(self.traj, self.excluded) if kept_only
               else list(getattr(self.traj, "points", None) or []))
        cut = self.cutoff()
        if cut is not None:
            pts = [p for p in pts if int(p["frame"]) <= int(cut)]
        return pts

    def arc(self) -> dict:
        """The curve Review draws, over the points the operator kept, ending at the entry frame.

        With nothing excluded and no entry frame this is the trajectory's own arc, unchanged;
        otherwise it is a refit of what is left, so what Review *draws* and what it *reports* cannot
        disagree.

        On the **plane** method the drawn curve is not a parabola through pixels at all: it is the
        fitted *world* curve projected back into the image (:func:`pool.geometry.project_curve`), so
        the green line the operator is judging is the geometry the distance came from — including the
        part extrapolated past the last detection.  ``coeffs`` is then 3-D (it carries ``z``), which
        is why ``rms_ft`` is reported and ``rms_px`` is not.
        """
        pts = self.draw_points()
        if self.space == measure_mod.SPACE_PLANE:
            fit = self.plane_fit()
            traj3d = fit.get("traj3d")
            if fit.get("status") != "ok" or traj3d is None:
                return {"coeffs": None, "inliers": [], "frame_range": None, "n": len(pts),
                        "rms_px": None, "parabola": None, "curve": [], "contact": None,
                        "space": self.space, "problem": fit.get("detail") or fit.get("status")}
            return {"coeffs": getattr(traj3d, "coeffs", None),
                    "inliers": getattr(traj3d, "inliers", []) or [],
                    "frame_range": getattr(traj3d, "airborne_frame_range", None),
                    "n": len(pts), "rms_px": None,
                    "rms_ft": getattr(traj3d, "arc_rms_ft", None),
                    "parabola": None, "contact": None,
                    "curve": list(fit.get("curve") or []),
                    "crossing_frame": (fit.get("entry") or {}).get("crossing_frame"),
                    "space": self.space}
        if not self.excluded and self.cutoff() is None:
            return {"coeffs": getattr(self.traj, "coeffs", None),
                    "inliers": getattr(self.traj, "inliers", []) or [],
                    "frame_range": getattr(self.traj, "airborne_frame_range", None),
                    "n": len(pts), "rms_px": getattr(self.traj, "arc_rms_px", None),
                    # the fork's parabola, fitted at build time on the last 20 detections
                    "parabola": getattr(self.traj, "parabola", None),
                    "curve": getattr(self.traj, "curve", []) or [],
                    "contact": getattr(self.traj, "contact_point", None),
                    "space": self.space}
        out = trajectory_mod.refit(pts, frame_size=self.image_size)
        out["space"] = self.space
        return out

    def point_rows(self) -> list[dict]:
        """Every accepted detection, frame order, with whether it is currently included.

        Backs Review's point list: the click on a marker and the row in the table are two views of
        one set (``excluded``), so keeping them in step needs no second source of truth.
        """
        rows = []
        for p in (getattr(self.traj, "points", None) or []):
            f = int(p["frame"])
            rows.append({"frame": f, "x": float(p["x"]), "y": float(p["y"]),
                         "kp_conf": p.get("kp_conf"), "included": f not in self.excluded,
                         "low_conf": bool(p.get("low_conf"))})
        return rows


    def focus_trajectory_window(self) -> int:
        """Keep only the detections the trajectory is built from, and deselect the rest.

        Order 2026-10-28: *"automatically deselect the points not being used for the trajectory"* —
        the arc fits the last ``trajectory.LAST_N_POINTS`` accepted detections, so a 55-detection run
        should read 20 of 55 included, not 55 of 55.  Returns how many were deselected.

        A no-op when the trajectory has no window (the parabola gates rejected it, or the frame size
        was unknown): there is no "used" set to keep, and hiding points would be a guess.
        """
        used = {int(f) for f in trajectory_mod.window_frames(self.traj)}
        every = {int(p["frame"]) for p in (getattr(self.traj, "points", None) or [])}
        if not used or not every or not (every - used):
            return 0
        self.excluded = every - used
        return len(self.excluded)


    def include_all(self) -> None:
        self.excluded.clear()

    def toggle_point(self, frame: int) -> bool:
        """Include/exclude one frame's detection from the arc.  Returns True if it is now excluded."""
        frame = int(frame)
        if frame in self.excluded:
            self.excluded.discard(frame)
            return False
        self.excluded.add(frame)
        return True

    def nearest_point(self, x: float, y: float) -> tuple[float, dict] | None:
        """The accepted detection closest to an image-pixel click, with its distance."""
        best: tuple[float, dict] | None = None
        for p in (getattr(self.traj, "points", None) or []):
            d = float(np.hypot(float(p["x"]) - float(x), float(p["y"]) - float(y)))
            if best is None or d < best[0]:
                best = (d, p)
        return best

    def choose(self, frame: int, source: str = "manual"):
        self.contact = self.contact.choose(int(frame), source)
        return self.contact

    def nudge(self, delta: int):
        self.contact = self.contact.nudge(int(delta))
        return self.contact

    @property
    def frame(self) -> int | None:
        return self.contact.chosen_frame

    def measurement(self) -> dict:
        """The distance: the entry point, assumed on the plane; its +X.

        No contact-frame candidates and no 1-D fit — the operator's rule (PLAN §16) is that the last
        accepted detection *is* the intersection with the plane, so the number is
        ``measure.plane_distance``.  A manual click overrides the point under the same assumption.

        ``excluded`` (Review's deselections) is passed through, so a confident detection of a second
        dog cannot be the point that scores: the distance falls back to the highest-frame KEPT point.
        ``cutoff()`` (the operator's entry frame) pins the sample to that frame instead — the
        operator's rule for a mistimed last detection.

        On the **plane** method the number comes from :func:`measure.trajectory_plane_distance`
        instead: the world arc's water crossing, which does not read the entry frame as a pixel at
        all (it bounds the fit's points, and the crossing frame is the fit's own answer).  The cached
        fit is handed over, so the drawn curve and the scored curve are one curve.
        """
        cut = self.cutoff()
        if self.space == measure_mod.SPACE_PLANE:
            return measure_mod.trajectory_plane_distance(
                self.traj, self.pool_doc, manual_point=self.manual_point, excluded=self.excluded,
                frame=cut, frame_is_operator_choice=cut is not None, fit=self.plane_fit())
        if self.manual_point is None and cut is None and self.pool_doc:
            from dog_diving.scoring.arc_2d_centerline import arc_2d_centerline
            pts = measure_mod.kept_points(self.traj, self.excluded)
            frame_size = (self.pool_doc.get("camera") or {}).get("image_size") or [1920, 1080]
            res = arc_2d_centerline(pts, self.pool_doc, {"frame_size": frame_size})
            if res.get("status") == "ok" and res.get("distance_in") is not None:
                inches = float(res["distance_in"])
                return {
                    "route": "arc_2d_centerline",
                    "total_inches": inches,
                    "distance_ft": float(res["distance_ft"]),
                    "transverse_ft": (self.pool_doc.get("plane") or {}).get("width_ft", 21.0) / 2.0,
                    "display": measure_mod._distance.format_feet_inches(inches),
                    "x_px": float(res["x_px"]),
                    "y_px": float(res["y_px"]),
                    "fit": res.get("fit"),
                    "frame": (res.get("fit") or {}).get("last_point_frame"),
                    "point_source": "model",
                    "point_origin": "centerline",
                    "warnings": list(res.get("warnings") or []),
                    "excluded_frames": sorted({int(f) for f in (self.excluded or ())}),
                    "entry_override": False,
                }
        return measure_mod.plane_distance(
            self.traj, self.pool_doc, manual_point=self.manual_point, excluded=self.excluded,
            frame=cut, frame_is_operator_choice=cut is not None)

    def readout(self) -> str:
        """The measured number and nothing else.

        Order 2026-10-28: the ``[plane·…]`` / ``[n point(s) deselected]`` / ``[entry f… by operator]``
        suffixes are gone.  Each of them repeated a state the Review pane already shows, and three
        brackets on the number that gets carried into the report made it harder to read, not easier.
        """
        m = self.measurement()
        frame = self.contact.chosen_frame
        if m.get("total_inches") is None:
            why = (m.get("warnings") or ["no measurement"])[0]
            return f"frame {frame}: distance n/a — {why}"
        return f"{m.get('display')}"


# ===========================================================================
# Tk layer
# ===========================================================================
class FrameView:
    """A Canvas showing one BGR frame with **zoom + pan**, mapping clicks back to image px.

    Zoom is not a nicety here.  A 1920-px frame shown at fit-to-window on a 900-px canvas
    is drawn at ~0.4x, so **one canvas pixel spans 2.5 image pixels** — the operator
    cannot express even 1 px of placement precision, let alone the ~0.2 px the M2
    measurement says a foot-mark calibration needs.  (Measured, M2 tool section: mark
    localisation error converts to distance at ~5.1 in per px.)

    Rendering crops to the visible region *before* scaling.  Scaling the whole frame at
    16x would be a 530-megapixel image, so only the viewport is ever resized.

    Click mapping goes through ``Canvas.canvasx/canvasy``, which fold in the scroll
    position, so zoom, pan and scrollbars all stay consistent with where the operator
    actually pressed.
    """

    def __init__(self, canvas, max_w: int = 900, max_h: int = 520) -> None:
        self.canvas = canvas
        # ``max_w``/``max_h`` are the *minimum* pane size (used before the widget is mapped); the
        # live viewport drives the fit once Tk reports a size, so the frame scales with the window.
        self.max_w, self.max_h = max_w, max_h
        self.zoom = 1.0
        self.fit_zoom = 1.0
        self.on_change: Callable[["FrameView"], None] | None = None
        #: Optional vector overlay, re-drawn AFTER the photo on every render.  Drawing the plane as
        #: canvas items instead of into the image keeps its lines 1-2 *screen* px at any zoom and
        #: means a nudge does not have to re-resize the frame.
        self.overlay: Callable[["FrameView"], None] | None = None
        self.cursor_var = None            # optional tk.StringVar for an image-px readout
        self._src = None                  # RGB numpy array of the current frame
        self._photo = None                # keep a reference or Tk garbage-collects it
        self._shown = False               # False until the first frame is displayed
        self._at_fit = True               # True while the operator has not zoomed away from fit
        self._last_size: tuple[int, int] | None = None
        #: Optional (x0, y0, x1, y1) in image px of the region worth looking at.  The Calibrate pane
        #: shows a frame padded by 35 % so corners can sit outside it, and fitting *that* wastes
        #: three quarters of the pane on black margin — so fit and the zoom buttons are anchored on
        #: this box instead, and the padding is reached by panning.
        self.content_box: tuple[float, float, float, float] | None = None
        self._forced_viewport: tuple[int, int] | None = None   # for tests

    # -- geometry -----------------------------------------------------------
    def _viewport(self) -> tuple[int, int]:
        if self._forced_viewport is not None:
            return self._forced_viewport
        return max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())

    def _fit_size(self) -> tuple[int, int]:
        """The size the fit scale is computed against: the live canvas, else the constructor size.

        An unmapped Tk widget reports 1x1, so using it would make the first frame invisible;
        falling back to the constructor size keeps the pre-map render sane and ``on_resize`` fixes
        it the moment Tk maps the canvas.
        """
        if self._forced_viewport is not None:
            return self._forced_viewport
        cw, ch = int(self.canvas.winfo_width()), int(self.canvas.winfo_height())
        if cw <= 1 or ch <= 1:
            return self.max_w, self.max_h
        return cw, ch

    @property
    def image_size(self) -> tuple[int, int] | None:
        return None if self._src is None else (self._src.shape[1], self._src.shape[0])

    def _clamp_zoom(self, z: float) -> float:
        return max(0.02, min(64.0, float(z)))

    def _fit_source_size(self) -> tuple[int, int] | None:
        """The (w, h) the fit scale is computed over: the content box if set, else the whole image."""
        if self._src is None:
            return None
        h, w = self._src.shape[:2]
        box = self.content_box
        if box is None:
            return w, h
        bw = max(1.0, float(box[2]) - float(box[0]))
        bh = max(1.0, float(box[3]) - float(box[1]))
        return int(round(bw)), int(round(bh))

    def _centre_on_content(self) -> None:
        """Scroll so the content box sits in the middle of the pane."""
        box, size = self.content_box, self.image_size
        if box is None or size is None:
            return
        W, H = size
        z = self.zoom or 1.0
        sw, sh = max(1.0, W * z), max(1.0, H * z)
        cx = 0.5 * (float(box[0]) + float(box[2])) * z
        cy = 0.5 * (float(box[1]) + float(box[3])) * z
        cw, ch = self._viewport()
        self.canvas.xview_moveto(min(1.0, max(0.0, (cx - cw / 2.0) / sw)))
        self.canvas.yview_moveto(min(1.0, max(0.0, (cy - ch / 2.0) / sh)))

    def _update_scrollregion(self) -> None:
        size = self.image_size
        if size is None:
            return
        w, h = size
        self.canvas.configure(scrollregion=(0, 0, w * self.zoom, h * self.zoom))

    # -- display ------------------------------------------------------------
    def show(self, bgr, *, reset_view: bool = False) -> None:
        """Display ``bgr``.  Zoom/pan are kept unless ``reset_view`` (used on load)."""
        from PIL import Image  # local: keeps the module importable without Pillow

        if bgr is None:
            self._src = None
            self.canvas.delete("all")
            self.canvas.create_text(self.max_w // 2, self.max_h // 2, text="no frame", fill="#888")
            self._notify()
            return
        self._src = bgr[:, :, ::-1]                     # BGR -> RGB
        h, w = self._src.shape[:2]
        cw, ch = self._fit_size()
        src_w, src_h = self._fit_source_size() or (w, h)
        self.fit_zoom = guard_frame(cw, ch, src_w, src_h)
        first = reset_view or not self._shown
        if first:
            # first frame of a pane: fit it.  Later redraws keep the operator's zoom.
            self.zoom = self.fit_zoom
            self._shown = True
            self._at_fit = True
        else:
            self.zoom = self._clamp_zoom(self.zoom)     # a new clip can change the fit scale
            self._at_fit = abs(self.zoom - self.fit_zoom) < 1e-6
        self._update_scrollregion()
        if first:
            # scroll BEFORE rendering: _render crops to what the scrollbars currently show
            self._centre_on_content()
        self._render()

    def on_resize(self, event=None) -> None:
        """Re-fit to the window.  A pane left at Fit follows the window; a zoomed pane keeps its
        zoom (clamped) so resizing does not throw away the operator's detail work."""
        if self._src is None:
            return
        if event is not None and getattr(event, "widget", None) is not self.canvas:
            return
        size = (int(getattr(event, "width", 0) or self._fit_size()[0]),
                int(getattr(event, "height", 0) or self._fit_size()[1]))
        if size[0] <= 1 or size[1] <= 1 or size == self._last_size:
            return
        self._last_size = size
        h, w = self._src.shape[:2]
        src_w, src_h = self._fit_source_size() or (w, h)
        self.fit_zoom = guard_frame(size[0], size[1], src_w, src_h)
        was_fit = self._at_fit
        self.zoom = self.fit_zoom if was_fit else self._clamp_zoom(self.zoom)
        self._update_scrollregion()
        if was_fit:
            self._centre_on_content()
        self._render()

    def refresh(self) -> None:
        """Re-draw the current frame at the current zoom (after a zoom/pan change)."""
        self._render()

    def redraw_overlay(self) -> None:
        """Re-draw the vector overlay without touching the photo.

        This is the path a corner nudge takes: the frame image is unchanged, so re-resizing it
        (which is what a full ``show()`` does) would be pure cost and would drop the zoom.
        """
        self.canvas.delete("overlay")
        if self.overlay is not None and self._src is not None:
            self.overlay(self)

    def _render(self) -> None:
        from PIL import Image, ImageTk

        if self._src is None:
            return
        H, W = self._src.shape[:2]
        z = self.zoom
        cw, ch = self._viewport()

        # visible region in image coordinates, plus a small pad so panning is smooth
        x0, y0 = self.canvas.canvasx(0) / z, self.canvas.canvasy(0) / z
        pad = 4
        cx0, cy0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        cx1, cy1 = min(W, int(x0 + cw / z) + pad + 1), min(H, int(y0 + ch / z) + pad + 1)
        if cx1 <= cx0 or cy1 <= cy0:
            cx0, cy0, cx1, cy1 = 0, 0, min(W, max(1, cx1)), min(H, max(1, cy1))

        crop = self._src[cy0:cy1, cx0:cx1]
        resample = Image.NEAREST if z > 1.0 else Image.BILINEAR
        # NEAREST above 1:1 so the operator sees actual pixels, not a smoothed guess
        img = Image.fromarray(crop).resize(
            (max(1, int(round(crop.shape[1] * z))), max(1, int(round(crop.shape[0] * z)))),
            resample,
        )
        self._photo = ImageTk.PhotoImage(img)
        img_item = getattr(self, "_img_item", None)
        if img_item is None or not self.canvas.type(img_item):
            self.canvas.delete("all")
            self._img_item = self.canvas.create_image(cx0 * z, cy0 * z, anchor="nw", image=self._photo)
        else:
            self.canvas.coords(img_item, cx0 * z, cy0 * z)
            self.canvas.itemconfigure(img_item, image=self._photo)
        self.redraw_overlay()
        self._notify()

    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change(self)

    # -- zoom / pan ---------------------------------------------------------
    def set_zoom(self, z: float, anchor: tuple[float, float] | None = None) -> float:
        """Zoom, keeping the image point under ``anchor`` (canvas px) fixed."""
        if self._src is None:
            return self.zoom
        if anchor is None and self.content_box is not None:
            # The zoom buttons carry no cursor position, so anchor on the PHOTO rather than on the
            # padded canvas: otherwise 2x/4x zoom into the black margin the padding creates.
            self.zoom = self._clamp_zoom(z)
            self._at_fit = abs(self.zoom - self.fit_zoom) < 1e-6
            self._update_scrollregion()
            self._centre_on_content()
            self._render()
            return self.zoom
        if anchor is None:
            cw, ch = self._viewport()
            anchor = (cw / 2.0, ch / 2.0)
        ix = self.canvas.canvasx(anchor[0]) / self.zoom
        iy = self.canvas.canvasy(anchor[1]) / self.zoom
        self.zoom = self._clamp_zoom(z)
        self._at_fit = abs(self.zoom - self.fit_zoom) < 1e-6
        self._update_scrollregion()
        H, W = self._src.shape[:2]
        self.canvas.xview_moveto(min(1.0, max(0.0, (ix * self.zoom - anchor[0]) / max(1.0, W * self.zoom))))
        self.canvas.yview_moveto(min(1.0, max(0.0, (iy * self.zoom - anchor[1]) / max(1.0, H * self.zoom))))
        self._render()
        return self.zoom

    def zoom_by(self, factor: float, anchor: tuple[float, float] | None = None) -> float:
        return self.set_zoom(self.zoom * factor, anchor=anchor)

    def fit(self) -> float:
        return self.set_zoom(self.fit_zoom)

    def on_wheel(self, event) -> None:
        delta = getattr(event, "delta", 0) or 0
        if not delta:
            return
        self.zoom_by(1.25 ** (delta / 120.0), anchor=(event.x, event.y))

    def bind_zoom(self) -> None:
        """Mouse-wheel zoom, middle-drag pan, window-resize re-fit, and the image-px readout."""
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.zoom_by(1.25, anchor=(e.x, e.y)))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_by(0.8, anchor=(e.x, e.y)))
        self.canvas.bind("<minus>", lambda e: self.zoom_by(0.8))
        self.canvas.bind("<KP_Subtract>", lambda e: self.zoom_by(0.8))
        self.canvas.bind("<equal>", lambda e: self.zoom_by(1.25))
        self.canvas.bind("<plus>", lambda e: self.zoom_by(1.25))
        self.canvas.bind("<KP_Add>", lambda e: self.zoom_by(1.25))
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Button-2>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<B2-Motion>", lambda e: (self.canvas.scan_dragto(e.x, e.y, gain=1),
                                                   self._render()))
        self.canvas.bind("<Motion>", self.on_motion)

    def on_motion(self, event) -> None:
        if self.cursor_var is None:
            return
        if self._src is None:
            self.cursor_var.set("")
            return
        ix, iy = self.to_image(event.x, event.y)
        h, w = self._src.shape[:2]
        inside = 0 <= ix < w and 0 <= iy < h
        self.cursor_var.set(f"x={ix:7.2f}  y={iy:7.2f} px" + ("" if inside else "  (outside)"))

    # -- mapping ------------------------------------------------------------
    def to_image(self, cx: float, cy: float) -> tuple[float, float]:
        """Canvas pixel -> original image pixel, honouring zoom *and* scroll offset."""
        z = self.zoom or 1.0
        return self.canvas.canvasx(cx) / z, self.canvas.canvasy(cy) / z


class App:
    """The M8 window: PLAN §5's A→F flow, one notebook tab per step."""

    def __init__(self, root, clip: Path | None = None) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        root.title("Dog Diving jump-distance scorer")
        root.geometry("1180x820")

        # --- state ---------------------------------------------------------
        self.clip: Path | None = None
        self.info = None
        self.replay: replay_mod.ReplayScheduler | None = None
        self.stability = None
        self.stability_record: dict | None = None
        self.stability_overridden = False
        # The ONE thing a failed stability check can ask of the operator (order 2026-10-28).  A suite
        # gets a no-op, because a modal dialog would block it forever.
        from tkinter import messagebox as _messagebox
        self.warn: Callable[..., Any] = (
            (lambda *a, **k: None) if "pytest" in sys.modules else _messagebox.showwarning)
        self.calib: dict | None = None
        self.calib_path: Path | None = None
        # The 3-D route's document and its per-clip result.  Kept apart from ``calib`` because they
        # are different schemas answering different questions, and a mix-up would produce a plausible
        # number instead of an error.
        self.pool_calib: dict | None = None
        self.pool_calib_path: Path | None = None
        self.pool_result: dict | None = None
        self.ladder: dict | None = None
        # The single aligned plane driving the 3-D route (2026-10-19, replacing the four bars), on
        # the same zoomable canvas the 1-D marks use.  One sequence at a time.
        self.plane_session: plane_mod.PlaneSession | None = None
        #: Last waterline detection, kept so its three fitted lines can be drawn over the photo even
        #: when the seed was refused (that is the case where seeing them matters most).
        self.seed_edges: waterline_mod.WaterlineEdges | None = None
        #: The reset prompt for *New Plane*.  ``None`` means "ask with a real dialog"; a test (or an
        #: unattended run) may set a callable returning True/False instead of blocking on a modal.
        self.confirm_reset: Callable[[], bool] | None = None
        #: Waterline detections cached per clip sha256 — "detect once per clip", so New Plane on a
        #: clip already looked at places its quad instantly instead of re-running the detector.
        self._seed_cache: dict[str, tuple[Any, Any]] = {}
        #: Manual waterline ROI (order 2026-12-04): which waterline the next drag on the calibrate
        #: canvas selects a search rectangle for ("far" = top, "near" = bottom, None = not armed), and
        #: the rectangle being dragged, as (x0, y0, x1, y1) frame px.  Used once, then discarded.
        self._roi_target: str | None = None
        self._roi_drag: tuple[float, float, float, float] | None = None
        #: Canvas-px positions of the four per-edge lock icons, rebuilt on every overlay draw and
        #: used by ``_lock_at`` so a click on a lock toggles that edge instead of grabbing a handle.
        self._lock_hotspots: dict[str, tuple[float, float]] = {}
        #: The clip's sha256, computed on load; keys the waterline seed cache (NOT the plane).
        self.clip_sha: str = ""
        #: The selected plane's identity (its prefix / setup id).  Competition model: one plane,
        #: reused for every clip — there is no per-clip plane list any more.
        self._plane_setup_id: str | None = None
        #: Where saved planes live.  A real run uses the project ``planes/`` dir; tests point it at a
        #: tmp dir so a save cannot leak into the operator's calibrations.
        self.plane_dir = Path(PLANES_DIR)
        #: Where the remembered active-plane pointer lives (overridable in tests).
        self.active_plane_path: Path = Path(ACTIVE_PLANE_PATH)
        #: The plane remembered from a previous session, so the one competition plane survives an
        #: app restart.  ``None`` = nothing remembered yet.
        self._active_plane_path: Path | None = self._read_active_plane_path()
        #: Group-deselect band state on the Review canvas (armed by the Deselect points button).
        self.marquee_mode = False
        self._band0: tuple[float, float] | None = None
        self._band1: tuple[float, float] | None = None
        # An optional MEASURED lens (a checkerboard still).  None means the pane supplies the
        # focal prior, and the document records ``lens.source == "assumed"`` — the largest single
        # accuracy lever left on this route, so it has a hook rather than being invisible.
        self.pool_lens = None
        #: Loaded pose checkpoints, keyed by path — the trajectory fork's pattern: loading a .pt
        #: costs a second or two and picking a different one must not re-load it every run.
        self._models: dict[str, Any] = {}
        self.pool_frame = None
        #: What the Calibrate pane's photo currently shows — (id(plane), padded shape).  The photo
        #: is only re-rendered when this changes; plane edits re-draw the vector overlay instead.
        self._plane_shown_key: tuple[int, tuple[int, ...]] | None = None
        self.outcome: PipelineOutcome | None = None
        self.review: ReviewState | None = None
        #: A score the judge has accepted but not yet persisted.  Step 4b parks the measurement
        #: here (display + inches + clip + timestamp); the dog name + CSV/ledger write is step 5a's
        #: job and reads this.  ``None`` = nothing accepted yet (or a new run discarded it).
        self.pending_accept: dict | None = None
        #: Step 5a — score ledger + remembered dog names.  The paths default to the config
        #: constants but live on ``self`` so a test (or an unattended run) can redirect them
        #: without touching the real ``data/`` tree.
        self.ledger_path: Path = LEDGER_PATH
        self.dog_names_path: Path = DOG_NAMES_PATH
        self.dog_names: list[str] = ledger_mod.load_dog_names(self.dog_names_path)
        self.show_grid = True
        #: *Correct Entry* mode: while it is armed the entry X can be hovered and dragged, and the
        #: trajectory is cut where it is dropped.  (Named ``correct_point_mode`` until 2026-10-21;
        #: the pane's button is now "Correct Entry" and ``correct_point_mode`` reads the same flag.)
        self.correct_entry_mode = False
        #: Cursor position in image px while the mode is armed — the dot preview follows it.
        self.entry_cursor: tuple[float, float] | None = None
        #: The drag in progress, as an image-px point, or None.
        self._entry_drag: tuple[float, float] | None = None
        #: Cached Review lattice (``plane.grid_spec``) keyed by (document, length, width).
        self._grid_key: tuple | None = None
        self._grid_cache: dict | None = None
        self._syncing = False       # re-entrancy guard for tk.Scale.set()
        self.cancel_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.q: queue.Queue = queue.Queue()
        self.zed_recorder = None
        #: "Score Live Jump" schedules a pipeline run once the automatic
        #: stability check for the freshly captured clip has landed.
        self._auto_run_pending_clip: Path | None = None
        self._auto_run_attempts = 0
        if HAS_ZED_SDK and DualZEDXLiveBuffer is not None:
            try:
                self.zed_recorder = DualZEDXLiveBuffer(
                    output_dir="data/svo_recordings",
                    clips_dir="data/clips",
                    chunk_seconds=CAPTURE_SECONDS,
                    fps=30
                )
                if not self.zed_recorder.start():
                    self.zed_recorder = None
            except Exception as e:
                print(f"[ZED] Offline mode (cameras unavailable): {e}")
                self.zed_recorder = None
        else:
            print("[ZED] Offline mode (ZED SDK not installed or on Windows).")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        try:
            from dog_diving.config import EXCEL_LEDGER_PATH
            self.excel_ledger_path: Path = Path(EXCEL_LEDGER_PATH)
        except (ImportError, AttributeError):
            self.excel_ledger_path: Path = Path("data/score_ledger.xlsx")
        self.jump_num_var = tk.IntVar(value=1)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_ui()
        self.root.after(80, self._drain)
        self._refresh_plane_choices()
        if clip is not None:
            self.load_clip(clip)


    # -- ui construction ----------------------------------------------------
    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk

        # --- Top Action Toolbar ---
        bar = ttk.Frame(self.root, padding=(8, 6))
        bar.pack(side="top", fill="x")
        ttk.Button(bar, text="Open clip…", command=self.on_open).pack(side="left")
        
        self.capture_seconds_var = tk.StringVar(value=str(CAPTURE_SECONDS))
        ttk.Label(bar, text="capture (s):").pack(side="left", padx=(6, 2))
        self.capture_seconds_spin = ttk.Spinbox(
            bar,
            from_=1,
            to=60,
            textvariable=self.capture_seconds_var,
            width=4,
            command=self.on_capture_seconds_change,
        )
        self.capture_seconds_spin.pack(side="left", padx=(0, 6))
        
        self.btn_live_score = tk.Button(
            bar,
            text=f"● Score Live Jump ({CAPTURE_SECONDS}s SVO)",
            bg="#b71c1c",
            fg="white",
            activebackground="#d32f2f",
            activeforeground="white",
            font=("TkDefaultFont", 9, "bold"),
            relief="flat",
            padx=10,
            pady=2,
            cursor="hand2",
            command=self.on_score_live_jump
        )
        self.btn_live_score.pack(side="left", padx=(6, 12))

        self.btn_calibrate = tk.Button(
            bar,
            text="Calibrate Cameras…",
            command=self.on_calibrate_capture,
            relief="groove",
            padx=10,
            pady=2,
        )
        self.btn_calibrate.pack(side="left", padx=(0, 12))

        self.clip_label = ttk.Label(bar, text="no clip loaded")
        self.clip_label.pack(side="left", padx=12)

        # --- Persistent Progress & Pipeline Bar ---
        self.prog_frame = ttk.Frame(self.root, padding=(8, 2))
        self.prog_frame.pack(side="top", fill="x")

        self.run_btn = ttk.Button(self.prog_frame, text="Run Pipeline", command=self.on_run)
        self.run_btn.pack(side="left", padx=(0, 4))
        self.cancel_btn = ttk.Button(self.prog_frame, text="Cancel", command=self.on_cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=4)

        self.progress_label = ttk.Label(self.prog_frame, text="idle", font=("", 9))
        self.progress_label.pack(side="left", padx=(10, 6))

        self.progress = ttk.Progressbar(self.prog_frame, length=340, maximum=1.0)
        self.progress.pack(side="left", padx=4)

        self.cache_label = ttk.Label(self.prog_frame, text="", font=("", 8), foreground="#888")
        self.cache_label.pack(side="left", padx=6)

        # Internal fallback/model variables preserved from the retired process tab
        self.min_points_var = tk.IntVar(value=0)
        self.model_var = tk.StringVar(value=str(detect_mod.MODEL_PATH))
        self.scale_var = tk.StringVar(value=self._scale_choice_for(detect_mod.MODEL_PATH))
        self.contact_mode = ttk.Label(self.prog_frame, text="")

        # --- Status & Main Notebook ---
        self.status = ttk.Label(self.root, text="ready", anchor="w", relief="sunken")
        self.status.pack(side="bottom", fill="x")

        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Exactly 2 Tabs
        self.tab_calib = ttk.Frame(self.nb, padding=8)
        self.tab_scoring = ttk.Frame(self.nb, padding=8)

        # Backwards-compatibility aliases for tests/handlers
        self.tab_review = self.tab_scoring
        self.tab_results = self.tab_scoring
        self.tab_process = self.tab_scoring

        self.nb.add(self.tab_calib, text="1 Calibrate")
        self.nb.add(self.tab_scoring, text="2 Scoring")

        self._build_calibrate()
        self._build_scoring()

        # Session Log
        log_frame = ttk.LabelFrame(self.root, text="session log", padding=4)
        log_frame.pack(side="bottom", fill="x", padx=8, pady=(0, 4))
        self.log_text = tk.Text(log_frame, height=5, wrap="none")
        self.log_text.pack(fill="x")
        session = app_logging.current_session()
        if session is not None:
            self.log(f"debug logs: {app_logging.LOG_DIR}")
        if MODEL_SELECTION_NOTE:
            self.log(MODEL_SELECTION_NOTE)      
    def _zoomable(self, parent, w: int, h: int):
        """Canvas + scrollbars + zoom toolbar + image-px cursor readout.

        Shared by the Calibrate and Review panes.  The caller packs the returned frame.
        The readout states the achieved precision ("1 px = N image px") because that is
        the number that matters: at fit-to-window it is ~2.5, and the M2 measurement says
        foot-mark placement needs ~0.2.
        """
        tk, ttk = self.tk, self.ttk
        holder = ttk.Frame(parent)
        # The canvas is the pane, not a fixed 900-px picture: it grows with the window and the view
        # re-fits on <Configure>, so a wider window means more frame (and more usable precision).
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        canvas = tk.Canvas(holder, width=w, height=h, bg="#202020",
                           highlightthickness=1, highlightbackground="#444")
        hbar = ttk.Scrollbar(holder, orient="horizontal", command=canvas.xview)
        vbar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        def on_scroll(*args):
            canvas.xview(*args)
            view.refresh()
        def on_vscroll(*args):
            canvas.yview(*args)
            view.refresh()
        hbar.configure(command=on_scroll)
        vbar.configure(command=on_vscroll)
        canvas.bind("<Configure>", lambda e: view.refresh(), add="+")
        canvas.bind("<B1-Motion>", lambda e: view.refresh(), add="+")
        canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")

        view = FrameView(canvas, w, h)
        view.bind_zoom()

        bar = ttk.Frame(holder)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        ttk.Button(bar, text="Fit", width=4, command=view.fit).pack(side="left", padx=1)
        for z in ZOOM_STEPS:
            ttk.Button(bar, text=f"{z:g}\u00d7", width=4,
                       command=lambda zz=z: view.set_zoom(zz)).pack(side="left", padx=1)
        zoom_var = tk.StringVar(value="zoom \u2014")
        ttk.Label(bar, textvariable=zoom_var).pack(side="left", padx=8)
        cursor = tk.StringVar(value="")
        ttk.Label(bar, textvariable=cursor, width=26).pack(side="left", padx=8)
        view.cursor_var = cursor

        def changed(v: FrameView) -> None:
            zz = v.zoom or 1.0
            zoom_var.set(f"zoom {zz * 100:.0f}%   1 px = {1.0 / zz:.2f} image px")

        view.on_change = changed
        ttk.Label(bar, text="wheel = zoom at cursor \u00b7 middle-drag = pan").pack(
            side="left", padx=8)
        return view, holder

    def _build_calibrate(self) -> None:
        tk, ttk = self.tk, self.ttk
        f = self.tab_calib
        # The calibration frame and the 1-ft grid are assumed, not asked (operator order 2026-10-21:
        # *"hide calibration frame index and show 1-ft grid, these should be assumed"*).  The two
        # variables stay — the review/annotate/report paths read them — but the widgets that made the
        # operator think about them are gone.
        self.calib_frame_idx = tk.IntVar(value=CALIB_FRAME_DEFAULT)
        self.grid_var = tk.BooleanVar(value=True)

        # The one plane for the whole competition.  It is set once after the rig is placed and
        # reused for every clip; the dropdown lists every previously saved plane and nothing else
        # (no "auto").  ``None`` in the combobox = no plane selected.
        pick = ttk.Frame(f)
        pick.pack(anchor="w")
        ttk.Label(pick, text="plane:").pack(side="left")
        self.plane_pick_var = tk.StringVar(value="")
        self.plane_pick = ttk.Combobox(pick, textvariable=self.plane_pick_var, width=34,
                                       state="readonly")
        self.plane_pick.pack(side="left", padx=4)
        self.plane_pick.bind("<<ComboboxSelected>>", self.on_pick_plane)
        # "Save New Plane" stays hidden (operator order 2026-10-27): the plane is committed by
        # "Plane Confirmed", which prompts for a prefix and writes the file.
        self.save_plane_btn = ttk.Button(pick, text="Save New Plane", command=self.on_save_pool)
        # Whether a plane is selected at all (the dropdown lists saved planes; no auto matching).
        self.pool_status = ttk.Label(pick, text="no plane selected")
        self.pool_status.pack(side="left", padx=(12, 0))

        # --- the 3-D route: one plane on the water surface (2026-10-19) ------
        # The operator aligns a quad whose corners are four points of a metric rectangle on the pool
        # — X = 0 along the dock lip, +X away down the pool — and the homography that quad defines IS
        # the distance mapping.  The canvas extends beyond the frame so corners can sit outside it.
        # No heights are inferred: see ``dog_diving/pool/plane.py`` and PLAN §15.
        plane_row = ttk.Frame(f)
        plane_row.pack(anchor="w", pady=(8, 0))
        # One entry point (operator order 2026-10-21: *"'New Plane', 'Make parallelogram' and 'Fit to
        # frame' are redundant"*).  New Plane now does the whole job: it makes the quad, runs the
        # detector on the clip's first frames, snaps the quad onto the detected waterlines and turns
        # the snap toggle on.  ``on_make_parallelogram`` / ``on_plane_fit`` remain as module-level
        # tools — the seed and the flip use the same primitives — but they are no longer buttons.
        self.new_plane_btn = self._blue_button(plane_row, "New Plane", self.on_new_plane)
        self.new_plane_btn.pack(side="left")
        # "Re-fit Waterline" is a dropdown (order 2026-12-04) holding every way to re-fit:
        # * Re-fit Top / Re-fit Bottom (draw ROI): arm, drag a rectangle around that waterline on the
        #   frame, and detection re-runs at once inside it; the other waterline keeps its current fit.
        # * Re-run Fit Waterline: the old button — puts the quad back on the waterlines detected for
        #   THIS clip.  Deliberately not a fresh detection: the first fit is the reference, so an
        #   operator who has dragged things around can always get the detected shape back (2026-10-27).
        self.detect_btn = ttk.Menubutton(plane_row, text="Re-fit Waterline", direction="below")
        self.refit_menu = tk.Menu(self.detect_btn, tearoff=False)
        self.refit_menu.add_command(label="Re-fit Top (draw ROI)",
                                    command=lambda: self.on_arm_waterline_roi("far"))
        self.refit_menu.add_command(label="Re-fit Bottom (draw ROI)",
                                    command=lambda: self.on_arm_waterline_roi("near"))
        self.refit_menu.add_separator()
        self.refit_menu.add_command(label="Re-run Fit Waterline", command=self.on_refit_waterline)
        self.detect_btn.configure(menu=self.refit_menu)
        self.detect_btn.pack(side="left", padx=(8, 0))
        # Snapping is a per-EDGE property now (2026-10-27): every edge carries a lock icon on the
        # canvas, all four are locked to begin with, and the master switch behind them stays on.
        # The old toggle and its checkboxes are still built for the primitives and the tests, but
        # nothing packs them.
        self.snap_on_var = tk.BooleanVar(value=True)
        self.snap_btn = ttk.Button(plane_row, text="TOGGLE: Snap to Waterline (ON)",
                                   command=self.on_toggle_snap)
        self.snap_side_vars: dict[str, Any] = {}
        # The two LONG edges are fitted to the detected waterlines, so they start LOCKED.  The two
        # SHORT ends sit at the anchor X values in mid-pool, where no waterline was detected, so a
        # lock there would hold nothing: they start RELEASED (order 2026-10-27).
        for side, label in SNAP_SIDE_LABELS:
            self.snap_side_vars[side] = tk.BooleanVar(value=(side in ("back", "front")))
        self.snap_far_var = self.snap_side_vars["back"]
        # Changes the NUMBER scale only (operator order 2026-10-21): the quad keeps every corner where
        # the operator put it and only which end means X=0 changes.
        ttk.Button(plane_row, text="Flip Plane (left-right)",
                   command=self.on_plane_flip_x).pack(side="left", padx=(10, 0))
        self.complete_btn = self._blue_button(plane_row, "Plane Confirmed", self.on_build_plane,
                                              primary_big=True)
        self.complete_btn.pack(side="left", padx=(10, 0))
        # No plane caption on screen (order 2026-10-28: "remove ... anchors 10 — 15 ft • axis 0—35 ft
        # ... ").  The label survives for the code that keeps it current, but nothing packs it: the
        # quad, the anchors and the grid are the state, and a sentence repeating it was the noisiest
        # line on the pane.
        self.plane_label = ttk.Label(f, text="no plane yet")

        dim_row = ttk.Frame(f)
        dim_row.pack(anchor="w", pady=(6, 0))
        # The two anchors, named for what the operator sees rather than for the maths (operator order
        # 2026-10-21): the near anchor is the X of the quad's DOCK-SIDE edge, the opposite one is the
        # X of its far edge.  Defaults are the whole pool: 0 ft at the dock, 35 ft at the far wall.
        ttk.Label(dim_row, text="• Anchor (near dock):").pack(side="left")
        self.plane_near_var = tk.StringVar(value=f"{SEED_ANCHOR_NEAR_FT:g}")
        ttk.Entry(dim_row, textvariable=self.plane_near_var, width=6).pack(side="left", padx=2)
        ttk.Label(dim_row, text="• Anchor (opposite dock):").pack(side="left", padx=(8, 2))
        self.plane_len_var = tk.StringVar(value=f"{SEED_ANCHOR_FAR_FT:g}")
        ttk.Entry(dim_row, textvariable=self.plane_len_var, width=6).pack(side="left", padx=2)
        ttk.Label(dim_row, text="width (ft):").pack(side="left", padx=(8, 2))
        self.plane_wid_var = tk.StringVar(value=f"{plane_mod.DEFAULT_WIDTH_FT:g}")
        ttk.Entry(dim_row, textvariable=self.plane_wid_var, width=6).pack(side="left")
        ttk.Button(dim_row, text="Apply size", command=self.on_plane_dims).pack(side="left", padx=4)
        # Which end of the pool the dock is on.  "auto" uses the clip's first accepted detections —
        # only available after a run — so the control exists to make the seed usable in the normal
        # order (calibrate, *then* process).  It also says which SHORT-END waterline is X = 0.
        # ttk.Label(dim_row, text="dock side:").pack(side="left", padx=(10, 2))
        self.dock_side_var = tk.StringVar(value="auto")
        # ttk.Combobox(dim_row, textvariable=self.dock_side_var,
        #              values=("auto", "left", "right"), width=6,
        #              state="readonly").pack(side="left")

        self.calib_view, _cal_holder = self._zoomable(f, 900, 430)
        _cal_holder.pack(fill="both", expand=True)
        self.calib_view.overlay = self._draw_plane_overlay
        self.calib_canvas = self.calib_view.canvas
        self.calib_canvas.bind("<Button-1>", self.on_calib_click)
        # Press grabs the nearest corner (corner before side midpoint); motion moves it; release
        # drops it.  The selection survives the release, because the arrow pad below moves it one
        # image px at a time.
        self.calib_canvas.bind("<B1-Motion>", self.on_calib_drag)
        self.calib_canvas.bind("<ButtonRelease-1>", self.on_calib_release)
        self.calib_canvas.bind("<Escape>", lambda e: self._disarm_waterline_roi("cancelled"))
        for key, dx, dy in (("<Left>", -1, 0), ("<Right>", 1, 0), ("<Up>", 0, -1), ("<Down>", 0, 1)):
            self.calib_canvas.bind(key, lambda e, a=dx, b=dy: self.on_arrow_key(e, a, b))
        self._build_nudge_pad(f)


    # -- fine placement: the arrow pad ---------------------------------------
    def _blue_button(self, parent, text: str, command, *, primary_big: bool = False):
        """A primary action: blue with white text (operator order — New Plane and Complete).

        ``tk.Button``, not ``ttk.Button``: the Windows ``vista`` theme paints ttk buttons itself and
        ignores ``background``, so a themed "blue" button comes out grey.

        ``primary_big`` doubles the height and scales the width with it — the confirmation is the one
        button the operator must not miss (order 2026-10-28).
        """
        if primary_big:
            return self.tk.Button(parent, text=text, command=command, bg=PRIMARY_BG, fg="white",
                                  activebackground=PRIMARY_BG_ACTIVE, activeforeground="white",
                                  relief="flat", bd=0, padx=30, pady=12, width=18,
                                  font=("TkDefaultFont", 11, "bold"), cursor="hand2",
                                  highlightthickness=0)
        return self.tk.Button(parent, text=text, command=command, bg=PRIMARY_BG, fg="white",
                              activebackground=PRIMARY_BG_ACTIVE, activeforeground="white",
                              relief="flat", bd=0, padx=12, pady=3, cursor="hand2",
                              highlightthickness=0)

    def _build_nudge_pad(self, parent) -> None:
        """A fixed arrow pad under the canvas: one click = one IMAGE px on the selected handle.

        Shift-click = 10 px (coarse), Ctrl/Alt-click = 0.1 px (sub-pixel, which is the precision the
        placement budget needs).  It is a fixed toolbar rather than a floating control because the
        pointer is busy dragging a corner while the operator wants to nudge it.
        """
        ttk = self.ttk
        pad = ttk.Frame(parent)
        pad.pack(anchor="w", pady=(4, 0))
        ttk.Label(pad, text="fine placement:", font=("", 9, "bold")).pack(side="left", padx=(0, 6))
        cross = ttk.Frame(pad)
        cross.pack(side="left")
        self._nudge_button(cross, "\u25b2", 0, -1).grid(row=0, column=1, padx=1)
        self._nudge_button(cross, "\u25c0", -1, 0).grid(row=1, column=0, padx=1)
        self._nudge_button(cross, "\u25bc", 0, 1).grid(row=1, column=1, padx=1)
        self._nudge_button(cross, "\u25b6", 1, 0).grid(row=1, column=2, padx=1)
        self.nudge_var = self.tk.StringVar(value="no corner selected — click one on the canvas")
        ttk.Label(pad, textvariable=self.nudge_var).pack(side="left", padx=10)
        ttk.Label(pad, text="1 image px per click · Shift 10 · Ctrl 0.1 · arrow keys work too",
                  foreground="#777").pack(side="left", padx=6)

    def _nudge_button(self, parent, text: str, dx: int, dy: int):
        b = self.ttk.Button(parent, text=text, width=2)
        # A ``command=`` fires with no modifier state; binding the press keeps Shift/Ctrl/Alt.
        b.bind("<Button-1>", lambda e, a=dx, c=dy: self.on_nudge_handle(a, c, e))
        return b

    @staticmethod
    def _nudge_step(state: int) -> float:
        """Shift = coarse (10 px), Ctrl/Alt = sub-pixel (0.1 px), plain = 1 image px."""
        mods = int(state or 0)
        if mods & 0x1:                       # Shift
            return 10.0
        if mods & 0x4 or mods & 0x20000:     # Control, or Alt on Windows
            return 0.1
        return 1.0

    def on_nudge_handle(self, dx: float, dy: float, event=None) -> None:
        """Move the selected handle by one step.  Image px, not screen px — the unit the doc uses.

        Named ``on_nudge_handle``, not ``on_nudge``: ``App.on_nudge(delta)`` already steps the
        Review slider by whole frames, and a name collision silently replaced it.
        """
        s = self.plane_session
        if s is None:
            self.log("start the plane first")
            return
        if s.selected is None:
            placed = [t for t in plane_mod.CORNER_TAGS if s.corners.get(t) is not None]
            if not placed:
                self.log("no corner to move — click a corner on the canvas first")
                return
            s.select(placed[0])
        step = self._nudge_step(getattr(event, "state", 0) if event is not None else 0)
        if not s.nudge(dx * step, dy * step):
            self.log(f"nothing movable at {s.selected!r}")
            return
        self._maybe_snap_edges()
        self._redraw_plane()
        self._sync_plane_widgets()

    def on_arrow_key(self, event, dx: int, dy: int):
        """Arrow keys nudge on the Calibrate tab only, so Review keeps its own key bindings."""
        try:
            if int(self.nb.index(self.nb.select())) != 0:
                return None
        except Exception:                                            # noqa: BLE001
            return None
        self.on_nudge_handle(dx, dy, event)
        return "break"

    def _sync_nudge_label(self) -> None:
        var = getattr(self, "nudge_var", None)
        if var is None:
            return
        s = self.plane_session
        if s is None or s.selected is None:
            var.set("no corner selected — click one on the canvas")
            return
        p = (s.corners.get(s.selected) if s.selected in plane_mod.CORNER_TAGS
             else s.side_midpoint(s.selected))
        where = "" if p is None else f"  ({p[0]:.2f}, {p[1]:.2f}) px"
        var.set(f"moving {s.selected}{where}")
    def _build_scoring(self) -> None:
        """Consolidated Review & Results tab."""
        tk, ttk = self.tk, self.ttk
        f = self.tab_scoring

        # Row 1: Quick Score Readout & Ledger Bar
        score_box = ttk.LabelFrame(f, text="Score & Ledger", padding=(8, 4))
        score_box.pack(fill="x", pady=(0, 4))

        score_row = ttk.Frame(score_box)
        score_row.pack(fill="x")

        readout_col = ttk.Frame(score_row)
        readout_col.pack(side="left", padx=(4, 8))

        self.readout = ttk.Label(readout_col, text="no run yet", font=("", 15, "bold"), foreground="#1f6feb")
        self.readout.pack(anchor="w")

        self.division_label = ttk.Label(readout_col, text="", font=("", 10, "bold"), foreground="#1f6feb")
        self.division_label.pack(anchor="w")

        self._confidence_expanded = False
        self._last_meas: dict | None = None
        self.confidence_badge = tk.Label(
            score_row, text="", font=("", 9, "bold"), padx=6, pady=2, relief="flat", cursor="hand2",
        )
        self.confidence_badge.pack(side="left", padx=(0, 12))
        self.confidence_badge.bind("<Button-1>", self._toggle_confidence_detail)

        ttk.Separator(score_row, orient="vertical").pack(side="left", fill="y", padx=8)

        ttk.Label(score_row, text="Dog:").pack(side="left", padx=(4, 2))
        self.dog_name_var = tk.StringVar()
        self.dog_name_box = ttk.Combobox(
            score_row, textvariable=self.dog_name_var, width=16, values=list(self.dog_names)
        )
        self.dog_name_box.pack(side="left", padx=2)
        self.dog_name_box.bind("<<ComboboxSelected>>", self.on_dog_name_change)
        self.dog_name_box.bind("<FocusOut>", self.on_dog_name_change)

        ttk.Label(score_row, text="Jump #:").pack(side="left", padx=(6, 2))
        self.jump_num_var = tk.IntVar(value=1)
        self.jump_spin = ttk.Spinbox(score_row, from_=1, to=20, textvariable=self.jump_num_var, width=4)
        self.jump_spin.pack(side="left", padx=2)

        # Primary Blue Save Button
        self.btn_save = self._blue_button(score_row, "Save Score", self.on_save_ledger)
        self.btn_save.pack(side="left", padx=(10, 4))

        ttk.Button(score_row, text="Open Excel", width=11, command=self.on_open_excel).pack(side="left", padx=2)
        ttk.Button(score_row, text="Accept", width=8, command=self.on_accept).pack(side="left", padx=2)

        self.save_label = ttk.Label(score_row, text="", font=("", 9))
        self.save_label.pack(side="left", padx=8)
        self.accept_label = ttk.Label(score_row, text="", font=("", 8), foreground="#666")

        self.confidence_detail_frame = ttk.Frame(score_box)
        self.confidence_detail_label = tk.Label(
            self.confidence_detail_frame,
            text="",
            font=("", 9),
            justify="left",
            anchor="w",
            bg="#f6f8fa",
            fg="#24292f",
            padx=8,
            pady=4,
            relief="groove",
            bd=1,
        )
        self.confidence_detail_label.pack(fill="x")

        # Row 2: Playback, Frame Scrubber & Entry Adjustment
        ctrl_row = ttk.Frame(f)
        ctrl_row.pack(fill="x", pady=2)

        for txt, delta in (("<<", -10), ("<", -5), ("prev", -1), ("next", +1), (">", +5), (">>", +10)):
            ttk.Button(ctrl_row, text=txt, width=5, command=lambda d=delta: self.on_nudge(d)).pack(side="left", padx=1)

        self.play_btn = ttk.Button(ctrl_row, text="\u25b6 Play 0.25\u00d7", width=12, command=self.on_play_toggle)
        self.play_btn.pack(side="left", padx=(6, 2))

        ttk.Separator(ctrl_row, orient="vertical").pack(side="left", fill="y", padx=6)

        self.marquee_btn = self._blue_button(ctrl_row, "Manual Deselection", self.on_toggle_marquee)
        self.marquee_btn.pack(side="left", padx=(6, 2))
        self.correct_btn = self._blue_button(ctrl_row, "Manual Entry Correction", self.on_toggle_correct)
        self.correct_btn.pack(side="left", padx=2)
        ttk.Button(ctrl_row, text="Reset Entry", command=self.on_clear_entry).pack(side="left", padx=2)

        # Row 3: Camera View Selector (locked to v4 scoring pipeline)
        self.space_var = tk.StringVar(value=measure_mod.SPACE_ARC)
        view_row = ttk.Frame(f)
        view_row.pack(fill="x", pady=(2, 0))
        ttk.Label(view_row, text="View:").pack(side="left", padx=(2, 4))
        self.camera_view_var = tk.StringVar(value="camera0")
        for cam_val, cam_lbl in (("camera0", "camera0"), ("camera1", "camera1")):
            ttk.Radiobutton(view_row, text=cam_lbl, value=cam_val, variable=self.camera_view_var, command=self.on_camera_view_change).pack(side="left", padx=(0, 8))
        self.space_note = ttk.Label(view_row, text="", font=("", 8))
        self.space_note.pack(side="left", padx=4)

        # Dynamic FIRST, numbered intermediate, and LAST detection buttons above the slider
        self.last_btn_strip = ttk.Frame(f, height=26)
        self.last_btn_strip.pack(fill="x", pady=(2, 0))
        self.last_btn_strip.pack_propagate(False)
        self.first_btn = ttk.Button(self.last_btn_strip, text="FIRST", width=6, command=self.on_jump_first_detection)
        self.last_btn = ttk.Button(self.last_btn_strip, text="LAST", width=6, command=self.on_jump_last_detection)
        self.entry_est_btn = ttk.Button(self.last_btn_strip, text="ENTRY (Estimated)", width=16, command=self.on_jump_landing_frame)
        self._det_jump_btns: list[ttk.Button] = []

        self.slider = tk.Scale(f, from_=0, to=1, orient="horizontal", length=880, command=self.on_slider)
        self.slider.pack(fill="x", pady=2)
        self.slider.bind("<Configure>", lambda _e: self._position_last_button())

        # Row 4: Main Split View (Video on Left, Side Dock on Right)
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)

        # Left: Zoomable Video Review Canvas
        self.review_view, _rev_holder = self._zoomable(body, 660, 400)
        _rev_holder.pack(side="left", fill="both", expand=True)
        self.review_view.overlay = self._draw_review_overlay
        self.review_canvas = self.review_view.canvas
        self.review_canvas.bind("<Button-1>", self.on_review_click)
        self.review_canvas.bind("<B1-Motion>", self.on_review_drag)
        self.review_canvas.bind("<ButtonRelease-1>", self.on_review_release)
        self.review_canvas.bind("<Motion>", self.on_review_motion)
        self.review_canvas.bind("<Leave>", self.on_review_leave)

        # Right: Sub-Notebook Dock
        side_dock = ttk.Notebook(body, width=420)
        side_dock.pack(side="right", fill="both", padx=(6, 0))

        tab_plan = ttk.Frame(side_dock, padding=4)
        tab_metrics = ttk.Frame(side_dock, padding=4)
        side_dock.add(tab_plan, text="Jump View & Points")
        side_dock.add(tab_metrics, text="Metrics & Export")

        # Side Tab 1: Top-Down Plan View & Points List
        plan_box = ttk.LabelFrame(tab_plan, text="Top-Down View of Jump", padding=4)
        plan_box.pack(fill="x")
        self.plan_canvas = tk.Canvas(plan_box, width=380, height=200, background="#101418", highlightthickness=1, highlightbackground="#2a3038")
        self.plan_canvas.pack(fill="x")
        self.plan_canvas.bind("<Configure>", lambda _e: self._redraw_plan())
        self.plan_note = ttk.Label(plan_box, text="", font=("", 8))
        self.plan_note.pack(anchor="w")

        pts_box = ttk.LabelFrame(tab_plan, text="Points", padding=4)
        pts_box.pack(fill="both", expand=True, pady=(4, 0))
        pbar = ttk.Frame(pts_box)
        pbar.pack(fill="x")
        self.pts_note = ttk.Label(pbar, text="all detections included", font=("", 8))
        self.pts_note.pack(side="left")
        ttk.Button(pbar, text="Include all", command=self.on_include_all).pack(side="right", padx=(2, 0))
        ttk.Button(pbar, text="Exclude", command=self.on_exclude_selected).pack(side="right")

        pholder = ttk.Frame(pts_box)
        pholder.pack(fill="both", expand=True)
        self.pts_tree = ttk.Treeview(pholder, columns=("keep", "frame", "x", "y", "conf"), show="headings", height=5, selectmode="extended")
        for col, txt, w in (("keep", "kept", 50), ("frame", "frame", 50), ("x", "x px", 55), ("y", "y px", 55), ("conf", "conf", 50)):
            self.pts_tree.heading(col, text=txt)
            self.pts_tree.column(col, width=w, anchor="w")
        self.pts_tree.tag_configure("out", foreground="#8a8f98")
        pscroll = ttk.Scrollbar(pholder, orient="vertical", command=self.pts_tree.yview)
        self.pts_tree.configure(yscrollcommand=pscroll.set)
        self.pts_tree.pack(side="left", fill="both", expand=True)
        pscroll.pack(side="right", fill="y")
        self.pts_tree.bind("<Button-1>", self.on_point_click)
        self.pts_tree.bind("<space>", self.on_point_space)
        self.pts_tree.bind("Double-1", self.on_point_goto)

        # Opacity Sliders
        op_bar = ttk.Frame(tab_plan)
        op_bar.pack(fill="x", pady=(4, 0))
        ttk.Label(op_bar, text="element %:").pack(side="left")
        self.entry_opacity = tk.DoubleVar(value=OPACITY_DEFAULT_PCT)
        self.opacity_scale = tk.Scale(op_bar, from_=0, to=100, orient="horizontal", variable=self.entry_opacity, showvalue=True, length=85, width=8, command=self.on_opacity)
        self.opacity_scale.pack(side="left", padx=2)

        ttk.Label(op_bar, text="grid %:").pack(side="left", padx=(6, 0))
        self.grid_opacity = tk.DoubleVar(value=GRID_OPACITY_DEFAULT_PCT)
        self.grid_opacity_scale = tk.Scale(op_bar, from_=0, to=100, orient="horizontal", variable=self.grid_opacity, showvalue=True, length=85, width=8, command=self.on_opacity)
        self.grid_opacity_scale.pack(side="left", padx=2)

        # Side Tab 2: Results Metrics & Artifact Exports
        self.res_tree = ttk.Treeview(tab_metrics, columns=("k", "v"), show="headings", height=8)
        self.res_tree.heading("k", text="field")
        self.res_tree.heading("v", text="value")
        self.res_tree.column("k", width=130, anchor="w")
        self.res_tree.column("v", width=250, anchor="w")
        self.res_tree.pack(fill="x", pady=(0, 4))

        self.res_warn = tk.Text(tab_metrics, height=3, wrap="word")
        self.res_warn.pack(fill="x", pady=2)

        exp_box = ttk.LabelFrame(tab_metrics, text="Export Artifacts", padding=4)
        exp_box.pack(fill="x", pady=4)
        for label, key, ext in (
            ("MP4…", "annotated", ".mp4"),
            ("Still…", "still", ".png"),
            ("JSON…", "result", ".json"),
            ("Report…", "report", ".txt"),
        ):
            ttk.Button(exp_box, text=label, width=8, command=lambda k=key, e=ext: self.on_export(k, e)).pack(side="left", padx=2)
        ttk.Button(exp_box, text="Folder", width=8, command=self.on_open_outdir).pack(side="left", padx=2)
        
    
    def _on_outcome(self, outcome: PipelineOutcome) -> None:
        self.run_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        if outcome.error:
            self.log(f"run FAILED: {outcome.error}")
            self.progress_label.configure(text="failed")
            return
        if outcome.cancelled:
            self.progress_label.configure(text="cancelled")
            self.log("run cancelled")
            return

        self.progress.configure(value=1.0)
        self.progress_label.configure(text="complete")
        if outcome.detect is not None:
            self.cache_label.configure(
                text=("using cached tracks" if outcome.detect.from_cache else "inference complete")
            )

        self._install_review(outcome)

        # Automatically switch straight to the Scoring tab!
        self.nb.select(self.tab_scoring)
        self.log("run complete — jumped to Scoring tab")
    """
    def _build_process(self) -> None:
        ttk = self.ttk
        f = self.tab_process
        # --- which .pt pose model the trajectory uses (2026-10-19) --------------
        # Taken from ``dog-diving-trajectory``'s app: a combobox over ``models/*.pt`` plus a browse
        # button and a per-path model cache.  The checkpoint is part of DetectConfig and therefore
        # of the detection cache key, so switching it invalidates warm ``tracks.json`` — which is
        # the correct behaviour, and the log says so rather than silently mixing checkpoints.
        mrow = ttk.Frame(f)
        mrow.pack(anchor="w", pady=(6, 0))
        ttk.Label(mrow, text="weights (.pt):").pack(side="left")
        self.model_var = self.tk.StringVar(value=str(detect_mod.MODEL_PATH))
        self.cmb_model = ttk.Combobox(mrow, textvariable=self.model_var, width=56,
                                      values=self._model_choices())
        self.cmb_model.pack(side="left", padx=4)
        self.cmb_model.bind("<<ComboboxSelected>>", self.on_model_pick)
        ttk.Button(mrow, text="…", width=3, command=self.on_model_browse).pack(side="left")
        self.model_status = ttk.Label(mrow, text=Path(str(detect_mod.MODEL_PATH)).name)
        self.model_status.pack(side="left", padx=6)

        # --- backbone scale: yolo26n or yolo26s (2026-10-22, operator request) -----
        # "The user can select whether detection is using YOLO26s weights or YOLO26n weights
        # alongside the existing selection of the model weights."  The scale resolves through
        # ``config.MODEL_REGISTRY`` — n -> yolo26n-pose_dogs_v5.pt (model of record), s ->
        # yolo26s-pose_dogs_clahe.pt — and moves the file selection above onto that scale's declared
        # checkpoint.  Picking a file moves this box, so the two controls can never disagree about
        # what will be loaded.  Only dog-family checkpoints are selectable here: the stock COCO pose
        # model has no tailset, so "the s weights" can never quietly mean the 17-keypoint person
        # model (that one stays reachable through the file combobox, marked a/b in the registry).
        srow = ttk.Frame(f)
        srow.pack(anchor="w", pady=(2, 0))
        ttk.Label(srow, text="base model:").pack(side="left")
        self.scale_var = self.tk.StringVar(value=self._scale_choice_for(detect_mod.MODEL_PATH))
        self.cmb_scale = ttk.Combobox(srow, textvariable=self.scale_var, width=40,
                                      state="readonly", values=self._scale_choices())
        self.cmb_scale.pack(side="left", padx=4)
        self.cmb_scale.bind("<<ComboboxSelected>>", self.on_scale_pick)
        self.scale_status = ttk.Label(srow, text=self._scale_status_text(detect_mod.MODEL_PATH))

        row = ttk.Frame(f)
        row.pack(anchor="w", pady=6)
        self.run_btn = ttk.Button(row, text="Run", command=self.on_run)
        self.run_btn.pack(side="left")
        self.cancel_btn = ttk.Button(row, text="Cancel", command=self.on_cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        ttk.Button(row, text="Preview on this frame",
                   command=self.on_preview).pack(side="left", padx=6)
        self.contact_mode = ttk.Label(f, text="contact frame: auto")
        self.contact_mode.pack(anchor="w")
        row2 = ttk.Frame(f)
        row2.pack(anchor="w", pady=(6, 0))
        ttk.Label(row2, text="minimum accepted points:").pack(side="left")
        # 0 = fixed thresholds, lifted from ``dog-diving-trajectory``: its app never lowers conf, and
        # the ladder is what produced "a cursor that moves up and diagonal with no attempt to look
        # for a dog" — it buys points of unknown provenance (measured: empty sky at kp 0.96, a
        # bystander at 0.995).  The ladder stays available as an explicit opt-in.
        self.min_points_var = self.tk.IntVar(value=0)
        ttk.Spinbox(row2, from_=0, to=500, width=5,
                    textvariable=self.min_points_var).pack(side="left", padx=4)
        self.progress = ttk.Progressbar(f, length=880, maximum=1.0)
        self.progress.pack(anchor="w", pady=8)
        self.progress_label = ttk.Label(f, text="idle")
        self.progress_label.pack(anchor="w")
        self.cache_label = ttk.Label(f, text="")
        self.cache_label.pack(anchor="w")
        # Detailed substep timing readout (2026-11-11): which part of detection is slow —
        # model load (cold first run), inference per frame, decode, CLAHE, extraction, cache.
        self.timing_text = self.tk.Text(f, height=9, width=92, wrap="none",
                                        font=("Consolas", 9), state="disabled")
        self.timing_text.pack(anchor="w", fill="x", pady=(6, 0))
"""
    def on_jump_last_detection(self) -> None:
        """Jump to the last accepted detection — the fork's ``jump_last``, ported."""
        if self.review is None:
            return
        self._position_last_button()
        pts = list(getattr(self.review.traj, "points", []) or [])
        if not pts:
            self.log("no accepted detections in this clip's trajectory")
            return
        frame = int(pts[-1]["frame"])
        self.review.choose(frame, "jump-last")
        self.log(f"jumped to the last accepted detection: frame {frame}")
        self._after_review_change()

    def on_jump_first_detection(self) -> None:
        """Jump to the first accepted detection."""
        if self.review is None:
            return
        self._position_last_button()
        pts = list(getattr(self.review.traj, "points", []) or [])
        if not pts:
            self.log("no accepted detections in this clip's trajectory")
            return
        frame = int(pts[0]["frame"])
        self.review.choose(frame, "jump-first")
        self.log(f"jumped to the first accepted detection: frame {frame}")
        self._after_review_change()

    def on_jump_detection_frame(self, frame: int, idx: int) -> None:
        """Jump to an intermediate accepted detection frame."""
        if self.review is None:
            return
        self._position_last_button()
        self.review.choose(int(frame), f"jump-det-{idx}")
        self.log(f"jumped to detection #{idx}: frame {int(frame)}")
        self._after_review_change()

    def _position_last_button(self) -> None:
        """Place FIRST, numbered intermediate detection buttons, and LAST above self.slider."""
        first_btn = getattr(self, "first_btn", None)
        last_btn = getattr(self, "last_btn", None)
        strip = getattr(self, "last_btn_strip", None)
        slider = getattr(self, "slider", None)
        if last_btn is None or strip is None or slider is None or self.review is None:
            return
        for b in getattr(self, "_det_jump_btns", []):
            b.destroy()
        self._det_jump_btns = []

        pts = list(getattr(self.review.traj, "points", []) or [])
        if not pts:
            if first_btn is not None:
                first_btn.place_forget()
            last_btn.place_forget()
            return

        lo = int(float(slider.cget("from")))
        hi = int(float(slider.cget("to")))
        w = max(1, slider.winfo_width())
        pad = 15

        def _x_for(frame_val: int, bw: int) -> int:
            frac = 0.0 if hi <= lo else max(0.0, min(1.0, (frame_val - lo) / float(hi - lo)))
            x = int(round(pad + frac * max(1, w - 2 * pad) - bw / 2))
            return max(0, min(max(0, w - bw), x))

        first_f = int(pts[0]["frame"])
        last_f = int(pts[-1]["frame"])
        bw_edge = 48
        fx = _x_for(first_f, bw_edge)
        lx = _x_for(last_f, bw_edge)
        if first_btn is not None:
            first_btn.place(x=fx, y=1)
        last_btn.place(x=lx, y=1)
        entry_est_btn = getattr(self, "entry_est_btn", None)
        if entry_est_btn is not None:
            bw_est = 116
            ex = min(max(0, w - bw_est), lx + bw_edge + 4)
            entry_est_btn.place(x=ex, y=1)

        # Place numbered intermediate buttons (2..N-1), nudging right if needed so none are skipped
        occupied = [(fx, fx + bw_edge), (lx, lx + bw_edge)]
        bw_mid = 22
        for idx, pt in enumerate(pts[1:-1], start=2):
            f_i = int(pt["frame"])
            mx = _x_for(f_i, bw_mid)
            for ox0, ox1 in sorted(occupied):
                if not (mx + bw_mid + 1 <= ox0 or mx >= ox1 + 1):
                    mx = ox1 + 1
            if mx + bw_mid > lx - 1:
                continue
            btn = self.ttk.Button(
                strip, text=str(idx), width=2,
                command=lambda fr=f_i, n=idx: self.on_jump_detection_frame(fr, n),
            )
            btn.place(x=mx, y=1)
            self._det_jump_btns.append(btn)
            occupied.append((mx, mx + bw_mid))

    @staticmethod
    def estimate_landing_frame(pts: list[dict], entry_xy: tuple[float, float] | None, max_frame: int | None = None) -> int | None:
        """Estimate the landing/water-entry frame by measuring frame-to-frame speed along detections."""
        if not pts or len(pts) < 2:
            return None
        def _xy(p: dict) -> tuple[float, float] | None:
            ts = p.get("tailset")
            if ts is not None and len(ts) >= 2:
                return float(ts[0]), float(ts[1])
            if p.get("x") is not None and p.get("y") is not None:
                return float(p["x"]), float(p["y"])
            return None

        ordered = [p for p in sorted(pts, key=lambda p: int(p["frame"])) if _xy(p) is not None]
        if len(ordered) < 2:
            return None
        speeds: list[float] = []
        for a, b in zip(ordered[-6:], ordered[-5:]):
            dt = int(b["frame"]) - int(a["frame"])
            if dt <= 0:
                continue
            pa, pb = _xy(a), _xy(b)
            if pa is None or pb is None:
                continue
            xa, ya = pa
            xb, yb = pb
            speeds.append(float(((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5) / dt)
        if not speeds:
            return None
        speed = float(sorted(speeds)[len(speeds) // 2])  # median px/frame
        if speed <= 1e-3:
            return int(ordered[-1]["frame"])
        last_pt = ordered[-1]
        last_frame = int(last_pt["frame"])
        if entry_xy is None:
            return last_frame
        lxy = _xy(last_pt)
        if lxy is None:
            return last_frame
        lx, ly = lxy
        dist = float(((float(entry_xy[0]) - lx) ** 2 + (float(entry_xy[1]) - ly) ** 2) ** 0.5)
        extra_frames = int(round(dist / speed))
        est = last_frame + max(0, extra_frames)
        if max_frame is not None:
            est = min(int(max_frame), est)
        return est

    def on_jump_landing_frame(self) -> None:
        """Extrapolate forward from the last detection to the estimated landing frame and jump there."""
        if self.review is None:
            return
        self._position_last_button()
        pts = list(getattr(self.review.traj, "points", []) or [])
        if len(pts) < 2:
            self.log("need at least 2 accepted detections to estimate landing frame")
            return
        meas_attr = getattr(self.review, "measurement", None)
        meas = (meas_attr() if callable(meas_attr) else meas_attr) or {}
        entry_xy = meas.get("water_crossing_px") or meas.get("entry_px")
        max_f = int(float(self.slider.cget("to"))) if hasattr(self, "slider") else None
        est = self.estimate_landing_frame(pts, entry_xy, max_frame=max_f)
        if est is None:
            self.log("could not estimate landing frame from trajectory")
            return
        self.review.choose(est, "landing-est")
        self.log(f"jumped to estimated landing frame: {est}")
        self._after_review_change()

    def on_camera_view_change(self) -> None:
        """Switch the 2 Scoring tab between camera0 and camera1."""
        cam = self.camera_view_var.get() if hasattr(self, "camera_view_var") else "camera0"
        self.log(f"camera view switched to {cam}")
        if hasattr(self, "review_view") and self.review_view is not None:
            self.review_view.redraw_overlay()
    """
    def _build_review(self) -> None:
        tk, ttk = self.tk, self.ttk
        f = self.tab_review
        row = ttk.Frame(f)
        row.pack(anchor="w")
        # land on a frame that HAS a detection (the fork's "jump last"), then step from there
        ttk.Button(row, text="last detection",
                   command=self.on_jump_last_detection).pack(side="left", padx=(10, 2))
        for txt, delta in (("<<", -10), ("<", -5), ("prev", -1), ("next", +1),
                           (">", +5), (">>", +10)):
            ttk.Button(row, text=txt, width=5,
                       command=lambda d=delta: self.on_nudge(d)).pack(side="left", padx=1)
        # Playback (step 4c): one toggle that runs the slider forward at REPLAY_SPEED of
        # real time, reusing on_slider so the overlay/measurement follow exactly as manual
        # scrubbing does.  The speed factor lives in replay.REPLAY_SPEED (a named constant).
        self.play_btn = ttk.Button(row, text="\u25b6 Play 0.25\u00d7", width=12,
                                   command=self.on_play_toggle)
        self.play_btn.pack(side="left", padx=(8, 0))
        ttk.Button(row, text="Set entry frame", command=self.on_set_entry).pack(side="left", padx=6)
        # The entry point is a 2D->3D translation, so the operator wants to see the number move as
        # they step frames: this ties the measured point to the slider until they pin it.
        self.entry_live_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="entry = slider frame", variable=self.entry_live_var,
                        command=self.on_entry_live).pack(side="left")
        # ttk.Button(row, text="Auto entry", command=self.on_clear_entry).pack(side="left", padx=4)
        # Group deselect: a mode, because a plain click already toggles one point and middle-drag pans.
        self.marquee_btn = ttk.Button(row, text="Deselect points", command=self.on_toggle_marquee)
        self.marquee_btn.pack(side="left", padx=(10, 0))
        self.correct_btn = ttk.Button(row, text="Correct Entry",
                                      command=self.on_toggle_correct)
        self.correct_btn.pack(side="left", padx=(4, 0))

        # --- the scoring-method switch (2026-11-01) ---------------------------
        # ONE switch for both jobs on purpose.  "Which curve is drawn" and "which number is scored"
        # used to be separate concerns with no control at all; giving them two toggles would let the
        # picture and the distance disagree, which is the failure mode this pane exists to prevent.
        self.space_var = tk.StringVar(value=measure_mod.SPACE_ARC)
        # meth = ttk.Frame(f)
        # meth.pack(anchor="w", pady=(4, 0))
        # ttk.Label(meth, text="scoring method:").pack(side="left", padx=(10, 4))
        # for value, text in ((measure_mod.SPACE_ARC, "Trajectory arc (2-D)"),
        #                     (measure_mod.SPACE_PLANE, "Trajectory plane (3-D)")):
        #     ttk.Radiobutton(meth, text=text, value=value, variable=self.space_var,
        #                     command=self.on_trajectory_space).pack(side="left", padx=(0, 12))
        # self.space_note = ttk.Label(meth, text="", font=("", 8))
        # self.space_note.pack(side="left", padx=(6, 0))
        # self._sync_space_note()

        self.slider = tk.Scale(f, from_=0, to=1, orient="horizontal", length=880,
                               label="frame", command=self.on_slider)
        self.slider.pack(anchor="w", pady=4)
        
        readout_row = ttk.Frame(f)
        readout_row.pack(anchor="w", pady=2)
        self.readout = ttk.Label(readout_row, text="no run yet", font=("", 17, "bold"))
        self.readout.pack(side="left", anchor="w")
        
        self.accept_btn = ttk.Button(readout_row, text="Accept Score", command=self.on_accept, state="disabled")
        self.accept_btn.pack(side="left", padx=16)
        self.accept_label = ttk.Label(readout_row, text="(nothing accepted)", font=("", 9))
        self.accept_label.pack(side="left", padx=4)

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True)
        self.review_view, _rev_holder = self._zoomable(body, 880, 420)
        _rev_holder.pack(side="left", fill="both", expand=True)
        self.review_view.overlay = self._draw_review_overlay
        self.review_canvas = self.review_view.canvas
        self.review_canvas.bind("<Button-1>", self.on_review_click)
        self.review_canvas.bind("<B1-Motion>", self.on_review_drag)
        self.review_canvas.bind("<ButtonRelease-1>", self.on_review_release)
        # Hover matters only in *Correct Entry* mode: the X turns into a small dot under the pointer
        # so the operator can see they have hold of it before they press (operator order 2026-10-21).
        self.review_canvas.bind("<Motion>", self.on_review_motion)
        self.review_canvas.bind("<Leave>", self.on_review_leave)

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        # The plan view lives here now (2026-10-21): it replaces the water-entry candidate table,
        # which the final-point rule had already made redundant.  Where the dog landed belongs next
        # to the frame it landed on.
        plan = ttk.LabelFrame(right, text="Top-Down View of Jump", padding=4)
        plan.pack(fill="both", expand=True)
        self.plan_canvas = tk.Canvas(plan, width=360, height=250, background="#101418",
                                     highlightthickness=1, highlightbackground="#2a3038")
        self.plan_canvas.pack(fill="both", expand=True)
        self.plan_canvas.bind("<Configure>", lambda _e: self._redraw_plan())
        self.plan_note = ttk.Label(plan, text="", font=("", 8))
        self.plan_note.pack(anchor="w")

        # The other-dog fix (2026-10-21): every accepted detection is listed and can be taken out of
        # the trajectory.  The canvas click and this list write the SAME set, so they cannot disagree.
        pts = ttk.LabelFrame(right, text="", padding=4)
        pts.pack(fill="both", expand=True, pady=(6, 0))
        bar = ttk.Frame(pts)
        bar.pack(fill="x")
        self.pts_note = ttk.Label(bar, text="all detections included")
        self.pts_note.pack(side="left")
        ttk.Button(bar, text="Include all", command=self.on_include_all).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="Exclude selected",
                   command=self.on_exclude_selected).pack(side="right")
        holder = ttk.Frame(pts)
        holder.pack(fill="both", expand=True)
        self.pts_tree = ttk.Treeview(holder, columns=("keep", "frame", "x", "y", "conf"),
                                     show="headings", height=9, selectmode="extended")
        for col, txt, w in (("keep", "kept", 58), ("frame", "frame", 56), ("x", "x px", 62),
                            ("y", "y px", 62), ("conf", "kp conf", 62)):
            self.pts_tree.heading(col, text=txt)
            self.pts_tree.column(col, width=w, anchor="w")
        self.pts_tree.tag_configure("out", foreground="#8a8f98")
        pts_scroll = ttk.Scrollbar(holder, orient="vertical", command=self.pts_tree.yview)
        self.pts_tree.configure(yscrollcommand=pts_scroll.set)
        self.pts_tree.pack(side="left", fill="both", expand=True)
        pts_scroll.pack(side="right", fill="y")
        # click the "kept" cell to toggle; Space toggles the selection; double-click jumps the frame
        self.pts_tree.bind("<Button-1>", self.on_point_click)
        self.pts_tree.bind("<space>", self.on_point_space)
        self.pts_tree.bind("Double-1", self.on_point_goto)

        # Element opacity, under the table (operator order 2026-10-21).  Review's trajectory, arc,
        # dots and the entry mark are drawn ON TOP of the frame, and at full strength they cover the
        # dog they are describing; the slider is the operator's own control over how much of the
        # picture they are willing to lose.  10 % to start: the elements are findable, the frame is
        # readable.
        op = ttk.Frame(right)
        op.pack(fill="x", pady=(6, 0))
        self.review_element_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(op, text="element", variable=self.review_element_var,
                        command=lambda: self.review_view.redraw_overlay() if self.review is not None else None).pack(side="left", padx=(0, 6))
        ttk.Label(op, text="element opacity:").pack(side="left")
        self.entry_opacity = tk.DoubleVar(value=OPACITY_DEFAULT_PCT)
        self.opacity_scale = tk.Scale(op, from_=0, to=100, orient="horizontal",
                                      variable=self.entry_opacity, showvalue=True,
                                      length=200, width=10,
                                      command=self.on_opacity)
        self.opacity_scale.pack(side="left", padx=(6, 0))
        ttk.Label(op, text="%").pack(side="left", padx=(2, 0))

        # The lattice gets a slider of its own (operator order 2026-10-28: *"add another opacity
        # slider for the grid and only the grid … the other should control the trajectory, points,
        # entry point"*).  The grid covers the entire pool; the elements sit on the dog.  Fading one
        # is not the same decision as fading the other, and before this the single slider forced it
        # to be.
        # The plane/grid overlay has a switch of its own (operator order 2026-11-11): the lattice is a
        # reference for where the pool is, not the thing being read, so it starts OFF.  It is a
        # separate control from both opacity sliders on purpose — the trajectory, the detections and
        # the final mark are drawn whatever this says; only the lattice follows it.
        self.review_plane_var = tk.BooleanVar(value=False)
        self.review_plane_btn = ttk.Checkbutton(op, text="plane/grid overlay",
                                                variable=self.review_plane_var,
                                                command=self.on_review_plane_toggle)
        self.review_plane_btn.pack(side="left", padx=(16, 0))
        ttk.Label(op, text="grid opacity:").pack(side="left", padx=(10, 0))
        self.grid_opacity = tk.DoubleVar(value=GRID_OPACITY_DEFAULT_PCT)
        self.grid_opacity_scale = tk.Scale(op, from_=0, to=100, orient="horizontal",
                                           variable=self.grid_opacity, showvalue=True,
                                           length=200, width=10,
                                           command=self.on_opacity)
        self.grid_opacity_scale.pack(side="left", padx=(6, 0))
        ttk.Label(op, text="%").pack(side="left", padx=(2, 0))
    """
    def on_export_more(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("More Export Options")
        win.geometry("300x200")
        f = ttk.Frame(win, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Additional Exports", font=("", 11, "bold")).pack(pady=(0, 10))
        for label, key, ext in (("result JSON…", "result", ".json"),
                                ("report TXT…", "report", ".txt"),
                                ("run meta JSON…", "meta", ".json")):
            ttk.Button(f, text=label, width=22,
                       command=lambda k=key, e=ext: (self.on_export(k, e), win.destroy())).pack(pady=4)
    """
    def _build_results(self) -> None:
        tk, ttk = self.tk, self.ttk
        f = self.tab_results
        self.res_tree = ttk.Treeview(f, columns=("k", "v"), show="headings", height=9)
        self.res_tree.heading("k", text="field")
        self.res_tree.heading("v", text="value")
        self.res_tree.column("k", width=200, anchor="w")
        self.res_tree.column("v", width=560, anchor="w")
        self.res_tree.pack(anchor="w")

        self.res_warn = tk.Text(f, height=6, wrap="word")
        self.res_warn.pack(fill="x", pady=6)

        # Step 5a — Save to ledger (placed above export)
        save = ttk.LabelFrame(f, text="save to ledger", padding=4)
        save.pack(fill="x", pady=6)
        ttk.Label(save, text="dog name").pack(side="left", padx=(0, 3))
        self.dog_name_var = tk.StringVar()
        self.dog_name_box = ttk.Combobox(save, textvariable=self.dog_name_var, width=18,
                                         values=list(self.dog_names))
        self.dog_name_box.pack(side="left", padx=3)
        ttk.Button(save, text="Save score", width=14,
                   command=self.on_save_ledger).pack(side="left", padx=3)
        ttk.Button(save, text="Open ledger CSV", width=16,
                   command=self.on_open_ledger).pack(side="left", padx=3)
        self.save_label = ttk.Label(save, text="")
        self.save_label.pack(side="left", padx=8)

        # Export group (placed below save to ledger)
        exp = ttk.LabelFrame(f, text="export", padding=4)
        exp.pack(fill="x", pady=6)
        for label, key, ext in (("annotated MP4…", "annotated", ".mp4"),
                                ("final frame PNG…", "still", ".png")):
            ttk.Button(exp, text=label, width=18,
                       command=lambda k=key, e=ext: self.on_export(k, e)).pack(side="left", padx=3)
        ttk.Button(exp, text="Open output folder",
                   command=self.on_open_outdir).pack(side="left", padx=6)
        ttk.Button(exp, text="Replay 0.25\u00d7", width=14,
                   command=self.on_replay_from_results).pack(side="left", padx=6)
        ttk.Button(exp, text="More...", width=10,
                   command=self.on_export_more).pack(side="left", padx=6)
    """
    # -- logging / status ---------------------------------------------------
    def log(self, msg: str) -> None:
        text = str(msg)
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.status.configure(text=text)
        # Mirror the pane into data/logs so a native ZED/Argus crash does not
        # take the operator's history with it.
        LOGGER.info("%s", text)

    # -- capture-duration setting ------------------------------------------
    def on_capture_seconds_change(self) -> None:
        """Apply the capture-duration spinbox to the live recorder (and button label)."""
        try:
            seconds = int(self.capture_seconds_var.get())
        except ValueError:
            return
        if seconds < 1:
            seconds = 1
        self.capture_seconds_var.set(str(seconds))
        self._update_live_button_text()
        if self.zed_recorder is not None:
            try:
                self.zed_recorder.set_capture_seconds(seconds)
            except Exception as exc:  # noqa: BLE001
                self.log(f"could not apply capture duration {seconds}s: {exc}")

    def _update_live_button_text(self) -> None:
        self.btn_live_score.configure(
            text=f"● Score Live Jump ({self.capture_seconds_var.get()}s SVO)"
        )

    # -- Score Live Jump ----------------------------------------------------
    def on_score_live_jump(self) -> None:
        """Called when the judge clicks the '● Score Live Jump' button."""
        if self.zed_recorder is None or not self.zed_recorder.running:
            from tkinter import messagebox
            messagebox.showinfo(
                "Camera Offline",
                "ZED X cameras are not connected (Offline Mode).\n\n"
                "Use 'Open clip…' to select a recorded video from data/clips/."
            )
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        prefix = f"live_jump_{timestamp}"

        duration = getattr(self.zed_recorder, "chunk_seconds", CAPTURE_SECONDS)
        self.log(f"capturing {duration}-second SVO2 rolling buffer: {prefix}…")
        self.status.configure(text=f"capturing {duration}s live buffer: {prefix}…")

        # Freeze the last-N SVO2 pair to disk & generate the last-N MP4
        clip_path = self.zed_recorder.trigger_capture(prefix)

        if clip_path and clip_path.is_file():
            self.log(f"live clip captured: {clip_path.name} — loading into pipeline…")
            # 1. Load the clip into the GUI
            self.load_clip(clip_path)

            # 2. Start the pipeline as soon as the automatic stability check
            #    has completed.  A fixed delay races that check: on_run
            #    returns early while self.stability is still None.
            self._auto_run_when_ready(clip_path)
        else:
            self.log(f"ERROR: failed to capture {duration}-second buffer from cameras")
            self.status.configure(text="capture failed — see log")
    def _auto_run_when_ready(self, clip_path: Path) -> None:
        """Arm the post-capture pipeline run and wait for the stability gate.

        ``load_clip`` resets ``self.stability = None`` and starts the check on
        a worker thread.  ``on_run`` refuses to run until that check lands on
        the UI thread.  Polling is deterministic where ``root.after(300, ...)``
        would still lose the race on a real clip.
        """
        self._auto_run_pending_clip = clip_path
        self._auto_run_attempts = 0
        self.root.after(50, self._poll_auto_run)

    def _poll_auto_run(self) -> None:
        pending = self._auto_run_pending_clip
        if pending is None:
            return

        # A different clip was opened (or the captured clip failed to load):
        # never run the pipeline against the wrong video.
        if self.clip != pending:
            if self.clip is None:
                self.log(f"auto-run cancelled — {pending.name} could not be loaded")
            else:
                self.log("auto-run cancelled — a different clip was opened")
            self._auto_run_pending_clip = None
            self._auto_run_attempts = 0
            return

        if self.stability is not None:
            self._auto_run_pending_clip = None
            self._auto_run_attempts = 0
            self.log("auto-run: stability check finished — starting pipeline")
            self.on_run()
            return

        self._auto_run_attempts += 1
        if self._auto_run_attempts > 1200:   # 1200 * 50 ms = 60 s
            self._auto_run_pending_clip = None
            self.log("auto-run cancelled — timed out waiting for the stability check")
            return

        self.root.after(50, self._poll_auto_run)

    # -- Calibrate Cameras (step 1a, DISTINCT from Score Live Jump) ----------
    def on_calibrate_capture(self) -> None:
        """Produce the two-camera Fusion JSON: two SVO2 -> extrinsics -> saved config.

        Not the live-capture path — this is the once-per-rig-setup operator action
        that populates ``config.FUSION_JSON_PATH`` for the runtime fusion.  Runs on a
        worker thread so the UI never blocks; the rig backend refuses cleanly when
        pyzed is absent.
        """
        from dog_diving.calibration_capture import (
            RigCalibrationCaptureBackend,
            default_prefix,
            run_calibration_capture,
        )
        from dog_diving.zed_recorder import HAS_ZED_SDK as _has_zed

        if not _has_zed:
            self.log("calibration capture unavailable: ZED SDK not installed (rig-only action)")
            return

        prefix = default_prefix()

        # Release the live rolling-buffer recorder first: it holds both ZED X
        # camera handles, and the calibration recorder opens the same two
        # serials in separate subprocesses.  Leaving the live recorder running
        # guarantees an Argus "already open/allocation" failure on the rig.
        live = getattr(self, "zed_recorder", None)
        if live is not None:
            try:
                live.stop_and_release()
            except Exception as exc:  # noqa: BLE001
                self.log(f"could not stop live recorder before calibration capture: {exc}")
            self.zed_recorder = None
            self.log("live recorder stopped — cameras released for calibration capture")

        self.log(f"calibration capture ({prefix}): recording two 5-second SVO2, then extrinsics…")
        self.btn_calibrate.configure(state="disabled")

        def _run() -> None:
            try:
                result = run_calibration_capture(
                    RigCalibrationCaptureBackend(),
                    prefix=prefix,
                    duration=5,
                )
                self.q.put(("log",
                            f"calibration complete — Fusion JSON: {result['fusion_path']} "
                            f"(ref SN {result['reference_serial']}, method {result['method']}, "
                            f"convention {result['rotation_convention']})"))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("log", f"calibration capture FAILED: {type(exc).__name__}: {exc}"))
            finally:
                # Re-enable the button immediately (calib_done), then attempt to
                # bring the live recorder back up on this worker thread.
                self.q.put(("calib_done", None))

            # Restore the rolling buffer after calibration, so Score Live Jump
            # keeps working without restarting the app.
            try:
                live_again = DualZEDXLiveBuffer(
                    output_dir="data/svo_recordings",
                    clips_dir="data/clips",
                    chunk_seconds=CAPTURE_SECONDS,
                    fps=30,
                )
                if live_again.start():
                    self.zed_recorder = live_again
                    self.q.put(("log",
                                "live recorder restarted after calibration capture — Score Live Jump ready"))
                else:
                    self.zed_recorder = None
                    self.q.put(("log",
                                "calibration done, but live recorder failed to restart (cameras offline)"))
            except Exception as exc:  # noqa: BLE001
                self.zed_recorder = None
                self.q.put(("log", f"calibration done, but live recorder restart failed: {exc}"))

        threading.Thread(target=_run, daemon=True).start()

    # -- Close window -------------------------------------------------------
    def cleanup(self) -> None:
        """Stops background threads and releases resources."""
        if getattr(self, "zed_recorder", None):
            try:
                self.zed_recorder.stop()
            except Exception:
                pass
        if getattr(self, "replay", None) is not None:
            self.replay.pause()

    def on_close(self) -> None:
        """Stops the background camera acquisition thread before closing."""
        self.log("closing window")
        self.cleanup()
        self.root.destroy()
    # -- Load ---------------------------------------------------------------
    def on_open(self) -> None:
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Open a dock-diving clip",
            initialdir=str(CLIP_DIR if Path(CLIP_DIR).is_dir() else Path.cwd()),
            filetypes=[("video", " ".join(f"*{s}" for s in VIDEO_SUFFIXES)), ("all", "*.*")],
        )
        if path:
            self.load_clip(Path(path))

    def load_clip(self, clip: Path) -> None:
        try:
            self.info = video_mod.probe(clip, count_frames=False)
            self.clip = clip
        except Exception as exc:  # noqa: BLE001
            self.log(f"could not open {clip}: {type(exc).__name__}: {exc}")
            return
        self._stop_replay()
        self.clip_label.configure(text=str(clip))
        # No Load pane to print the probe into: it goes to the session log, where it stays readable.
        self.log(
            f"clip: {self.info.width}x{self.info.height} @ {self.info.fps:.3f} fps · "
            f"{self.info.n_frames} frames · codec={self.info.codec} · "
            f"{self.info.duration_s:.2f}s")
        for w in self.info.warnings:
            self.log(f"clip warning: {w}")
        self.slider.configure(to=max(1, int(self.info.n_frames) - 1))
        self.stability = None
        self.stability_overridden = False
        # Competition model: ONE plane is set once after the rig is placed and reused for every
        # clip.  Opening a clip must NOT drop or re-match the plane — it only moves the overlay
        # onto this clip's frame.  ``_restore_plane_for_view`` re-applies the plane already active
        # (or the one remembered in ``data/active_plane.json``).
        self.pool_result = None
        self.seed_edges = None
        self.clip_sha = ""
        self._clip_sha()                     # still needed: it keys the waterline seed cache
        self._refresh_plane_choices()
        self._restore_plane_for_view()
        self._sync_plane_widgets()
        self.log(f"loaded {clip.name} ({self.info.n_frames} frames)")
        # Calibrate is where the work is, and the stability check no longer waits to be asked for:
        # it starts here, by itself, and only a FAILURE interrupts (order 2026-10-28).
        self.nb.select(self.tab_calib)
        self.root.after(2, self.on_stability)

    def on_stability(self) -> None:
        """Run the stability check automatically — the operator is told only when it FAILS."""
        if not self.clip:
            return
        self.log("stability check…")

        def work() -> None:
            try:
                rep = stability_mod.analyze(self.clip)
                self.q.put(("stability", rep))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("log", f"stability check failed: {type(exc).__name__}: {exc}"))

        threading.Thread(target=work, daemon=True).start()

    def _show_stability(self, rep) -> None:
        """Silent on a good clip; a popup on Calibrate when the check FAILS (order 2026-10-28).

        The check runs on every load, so the old two-button dance (run it, then override it) is gone.
        A failed check is still recorded against the run — the operator's acknowledgement of the
        popup *is* the override — so the artifacts keep the honest drift number.
        """
        self.stability = rep
        if rep.verdict != "unusable":
            self.stability_overridden = False
            self.log(f"stability: {rep.verdict} ({rep.max_drift_px:.2f} px)")
            # Stable ⇒ place the plane NOW, without waiting to be asked (order 2026-10-28).  An
            # active plane (already loaded, or restored from ``data/active_plane.json``) is kept;
            # this only fits a new one when none is selected.
            if self.plane_session is None and self.clip is not None:
                self.log("stable clip — placing the plane over the pool")
                self.on_new_plane()
            return
        self.log(f"STABILITY: {rep.verdict} ({rep.max_drift_px:.2f} px) — warned on Calibrate")
        try:
            self.stability_record = stability_mod.assert_usable(
                self.stability, override=True,
                note=f"operator warned on Calibrate ({rep.max_drift_px:.2f} px drift)")
            self.stability_overridden = True
            self.log(f"stability override logged: {self.stability_record}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"stability record failed: {exc}")
        self.nb.select(self.tab_calib)
        self.warn(
            "Stability check failed",
            f"This clip is not stable: {rep.summary()}\n\n"
            f"Drift is movement of the waterline between frames ({rep.max_drift_px:.2f} px). "
            "Distances measured from this clip carry that error. Calibration still works, and "
            "the warning is recorded with the run.")

    # -- Calibrate ----------------------------------------------------------
    # -- the pool plane (3-D) calibration (2026-10-19) ------------------------
    # One quad on the water surface replaces the four bars.  The geometry, the grid and the gates
    # live in ``dog_diving/pool/plane.py``; this is the wiring — one drag gesture on the pane's
    # zoomable canvas (which is padded, so corners can sit outside the frame) and the document build.
    # -- Calibrate canvas gestures (plane only; the 1-D sequence is archived) --
    def _draw_lock(self, c, x: float, y: float, locked: bool) -> None:
        """A small padlock: an 11x8 body with the shackle above it, open when unlocked.

        Drawn as shapes rather than a glyph because the Tk font on Windows has no reliable
        lock codepoint at this size.
        """
        col = "#ffd166" if locked else "#8a8f98"
        c.create_rectangle(x - 5, y - 1, x + 5, y + 7, outline=col, width=1,
                           fill=col if locked else "", tags="overlay")
        if locked:
            c.create_arc(x - 4, y - 8, x + 4, y + 1, start=0, extent=180, style="arc",
                         outline=col, width=1, tags="overlay")
        else:
            c.create_arc(x - 1, y - 9, x + 7, y + 1, start=0, extent=180, style="arc",
                         outline=col, width=1, tags="overlay")

    def _lock_at(self, event) -> str | None:
        """The edge whose lock icon is under the pointer, in CANVAS px (scroll aware)."""
        cx = float(self.calib_canvas.canvasx(event.x))
        cy = float(self.calib_canvas.canvasy(event.y))
        for name, (lx, ly) in self._lock_hotspots.items():
            if abs(cx - lx) <= 9.0 and abs(cy - ly) <= 9.0:
                return name
        return None

    def on_toggle_side_snap(self, side: str) -> None:
        """Lock or release ONE edge's hold on its detected waterline (order 2026-10-27).

        Locking pulls the edge back onto its line immediately — that is what the icon promises —
        and releasing leaves it free to be dragged or pulled.
        """
        var = self.snap_side_vars.get(side)
        if var is None:
            return
        var.set(not bool(var.get()))
        self.snap_on_var.set(True)
        label = dict(SNAP_SIDE_LABELS).get(side, side)
        if var.get():
            moved = self._maybe_snap_edges()
            self.log(f"{label} edge LOCKED to its detected waterline"
                     + (" (moved back onto it)" if moved else ""))
        else:
            self.log(f"{label} edge released — drag or pull it freely")
        self._redraw_plane()

    def on_calib_click(self, event) -> None:
        """Press: a lock icon first, then a corner/side handle, else place a missing corner.

        While a waterline ROI is armed the press starts that rectangle instead, and nothing else.
        """
        if self._roi_target is not None:
            x, y = self._roi_frame_point(event)
            self._roi_drag = (x, y, x, y)
            self.calib_canvas.focus_set()          # so Escape reaches the cancel binding
            self._redraw_plane()
            return
        lock = self._lock_at(event)
        if lock is not None:
            self.on_toggle_side_snap(lock)
            return
        if self.plane_session is None:
            return
        x, y = self.calib_view.to_image(event.x, event.y)
        if self.plane_session.click(x, y, zoom=self.calib_view.zoom):
            self.calib_canvas.focus_set()          # so the arrow keys reach on_arrow_key
            self._redraw_plane()
            self._sync_plane_widgets()

    def on_calib_drag(self, event) -> None:
        if self._roi_target is not None:
            if self._roi_drag is not None:
                x, y = self._roi_frame_point(event)
                self._roi_drag = (self._roi_drag[0], self._roi_drag[1], x, y)
                self._redraw_plane()
            return
        if self.plane_session is None or self.plane_session.dragging is None:
            return
        x, y = self.calib_view.to_image(event.x, event.y)
        self.plane_session.drag_to(x, y)
        self._maybe_snap_edges()
        self._redraw_plane()

    def on_calib_release(self, event) -> None:
        if self._roi_target is not None:
            if self._roi_drag is not None:
                x, y = self._roi_frame_point(event)
                self._roi_drag = (self._roi_drag[0], self._roi_drag[1], x, y)
                self._finish_waterline_roi()
            return
        if self.plane_session is None:
            return
        if self.plane_session.release() is not None:
            self._maybe_snap_edges()
            self._sync_plane_widgets()
            self._redraw_plane()

    # -- manual waterline ROI (order 2026-12-04) ------------------------------
    #: Smallest rectangle side (frame px) accepted as a deliberate ROI rather than a stray click.
    ROI_MIN_PX = 8

    def on_arm_waterline_roi(self, which: str) -> None:
        """Arm the next drag on the frame as the search rectangle for one waterline.

        ``which`` is ``"far"`` (top waterline) or ``"near"`` (bottom).  Pressing the same button
        again, or Escape, cancels.  On release detection runs at once for that waterline only.
        """
        label = "top" if which == "far" else "bottom"
        if self._roi_target == which:
            self._disarm_waterline_roi("cancelled")
            return
        if not self.clip:
            self.log("load a clip first")
            return
        if self.plane_session is None:
            self.log("press New Plane first — the ROI re-fit adjusts an existing plane")
            return
        if str(self.detect_btn.cget("state")) == "disabled":
            self.log("waterline detection is already running — wait for it to finish")
            return
        self._roi_target, self._roi_drag = which, None
        self.calib_canvas.configure(cursor="crosshair")
        self.calib_canvas.focus_set()
        self.log(f"drag a rectangle around the {label} waterline on the frame "
                 f"(Esc or the button again cancels); detection starts when you let go")

    def _disarm_waterline_roi(self, why: str | None = None) -> None:
        if self._roi_target is None:
            return
        label = "top" if self._roi_target == "far" else "bottom"
        self._roi_target, self._roi_drag = None, None
        self.calib_canvas.configure(cursor="")
        if why:
            self.log(f"{label} waterline ROI {why}")
        self._redraw_plane()

    def _roi_frame_point(self, event) -> tuple[float, float]:
        """Canvas event -> frame px, clamped to the frame (the ROI may not leave it)."""
        x, y = self.calib_view.to_image(event.x, event.y)
        s = self.plane_session
        if s is None:
            return x, y
        x, y = s.from_display(x, y)
        h, w = int(s.frame_shape[0]), int(s.frame_shape[1])
        return (min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0))

    def _finish_waterline_roi(self) -> None:
        """Release: turn the dragged rectangle into that waterline's ROI and detect at once."""
        which, rect = self._roi_target, self._roi_drag
        self._disarm_waterline_roi()
        if which is None or rect is None:
            return
        x0, y0, x1, y1 = rect
        label = "top" if which == "far" else "bottom"
        if abs(x1 - x0) < self.ROI_MIN_PX or abs(y1 - y0) < self.ROI_MIN_PX:
            self.log(f"{label} waterline ROI too small ({abs(x1 - x0):.0f} x {abs(y1 - y0):.0f} px) "
                     f"— press the button and drag again")
            return
        poly = waterline_mod.rect_poly(x0, y0, x1, y1)
        self.log(f"{label} waterline ROI: x {poly[0, 0]:.0f}-{poly[1, 0]:.0f}, "
                 f"y {poly[0, 1]:.0f}-{poly[2, 1]:.0f} px — re-fitting the {label} waterline only")
        self._start_waterline_detection(only=which, roi_rect=poly)

    def on_new_plane(self, seed: bool = True) -> None:
        """New Plane: make/reset the quad, detect the waterlines, snap to them, arm the toggle.

        Operator order (2026-10-21) — this one button replaces *New Plane*, *Make parallelogram* and
        *Fit to frame*, which were three ways of getting to the same starting shape:

        1. a plane exists already?  **Ask before resetting it** — the quad may be the result of ten
           minutes of dragging, and a stray click must not throw that away;
        2. build the quad (frame fit, so the pane is never empty while the detector runs);
        3. run the waterline detector on the clip's **first 90 frames**;
        4. snap the quad onto the detected waterlines, far edge short / near edge long;
        5. turn the *Snap to Waterline* toggle on, so subsequent edits stay on the lines.

        The detection is cached per clip sha256, so a second New Plane on the same clip is instant
        and only the reset prompt is work.
        """
        if not self.clip:
            self.log("load a clip first")
            return
        if self._plane_in_progress() and not self._confirm_reset_plane():
            self.log("new plane cancelled — the plane on screen is unchanged")
            return
        idx = int(self.calib_frame_idx.get())
        frame = read_frame(self.clip, idx)
        if frame is None:
            self.log(f"could not read frame {idx}")
            return
        _far, _near, Wd = self._plane_dims_or_default()
        self.pool_frame = frame
        # The session's world side is the full 0 -> 35 ft axis, not the anchors: the aspect the
        # default quad is drawn with, and the extent the seed fits to, are the POOL's, and the
        # anchors only relabel afterwards (order 2026-10-27).
        self.plane_session = plane_mod.PlaneSession(
            frame_shape=(int(frame.shape[0]), int(frame.shape[1])),
            length_ft=float(plane_mod.METRIC_LENGTH_FT), width_ft=Wd, dock_offset_ft=0.0)
        self.plane_session.fit_to_frame()
        # A new plane supersedes a loaded document: keeping both would let a run use a document that
        # no longer matches what is on screen.
        self.pool_calib = None
        self.pool_calib_path = None
        self._plane_setup_id = None
        self.pool_status.configure(text="new plane — not saved yet")
        # Snapping is armed and stays armed: the per-edge locks decide what actually moves.
        self.snap_on_var.set(True)
        self._sync_snap_btn()
        self._sync_plane_widgets()
        self._redraw_plane(reset_view=True)
        if not seed:
            self.log(f"pool plane started on frame {idx}: drag the corners onto the pool's corners "
                     f"(X = 0 is the dock lip); the canvas extends past the frame")
            return
        cached = self._seed_cache.get(self.clip_sha or "")
        if cached is not None:
            edges, res = cached
            self.log("plane opened from the cached waterline fit for this clip")
            self._apply_seed(edges, res)
            return
        self.log(f"pool plane started on frame {idx}: fitting the detected waterlines — "
                 f"drag from there; the canvas extends past the frame")
        self._start_waterline_detection()

    def _plane_in_progress(self) -> bool:
        """True when there is a plane on screen worth asking about before replacing it."""
        s = self.plane_session
        if s is None:
            return False
        return bool(s.placed or any(p is not None for p in s.corners.values()))

    def _confirm_reset_plane(self) -> bool:
        """Ask before discarding the plane on screen.  ``confirm_reset`` is the seam the tests use."""
        ask = getattr(self, "confirm_reset", None)
        if ask is not None:
            return bool(ask())
        from tkinter import messagebox
        return bool(messagebox.askyesno(
            "New Plane",
            "A plane is already on the canvas.\n\nReset it and fit a new one to the detected "
            "waterlines?",
            parent=self.root, icon="warning", default="no"))

    def on_toggle_snap(self) -> None:
        """The *Snap to Waterline* mode on/off (its own button, operator order 2026-10-21).

        Turning it on snaps immediately: a toggle that only affects the NEXT edit looks broken on a
        plane that is visibly off the lines.
        """
        on = not bool(self.snap_on_var.get())
        self.snap_on_var.set(on)
        self._sync_snap_btn()
        if not on:
            self.log("snap to waterline OFF — corners and edges move freely")
            return
        moved = self._maybe_snap_edges()
        if self.plane_session is not None:
            self._sync_plane_widgets()
            self._redraw_plane()
        held = ", ".join(label for side, label in SNAP_SIDE_LABELS
                         if self.snap_side_vars[side].get())
        self.log(f"snap to waterline ON (holding {held or 'nothing'}) — "
                 + ("edges slid onto the detected lines" if moved
                    else "no detected line has an edge to hold yet"))

    def _sync_snap_btn(self) -> None:
        on = bool(self.snap_on_var.get())
        self.snap_btn.configure(text=f"TOGGLE: Snap to Waterline ({'ON' if on else 'OFF'})")

    def on_make_parallelogram(self) -> None:
        """Rewrite the quad as the parallelogram with the same centre and edge directions.

        No longer a button (New Plane supersedes it, operator order 2026-10-21) but kept as a handler:
        it is the documented recovery from a quad whose edges were dragged separately.
        """
        s = self.plane_session
        if s is None or not s.placed:
            self.log("place the plane's four corners first (New Plane)")
            return
        s.make_parallelogram()
        moved = self._maybe_snap_edges()
        self._sync_plane_widgets()
        self._redraw_plane()
        self.log("plane made a parallelogram — drag from here"
                 + (" (edges held on the detected waterlines)" if moved else ""))

    def _snap_lines(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Detected waterline -> ``(point, direction)``, keyed by the PLANE side it belongs to.

        ``back``/``front`` are the far/near lines as detected.  ``left``/``right`` are the pool's two
        short ends.  Which of them is X = 0 is read off the **quad**, not off the detector: the X = 0
        edge is the one whose corners (``00``/``01``) sit on that side of the image, so the assignment
        survives both the orientation control and :meth:`PlaneSession.flip_x` without a second switch.
        Without that, a flip (which moves no pixel) would have the toggle drag the quad back to where
        it started.
        """
        edges = self.seed_edges
        s = self.plane_session
        if edges is None:
            return {}
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side, name in (("back", "far"), ("front", "near")):
            line = seed_mod.line_of(getattr(edges, name, None))
            if line is not None:
                if name == "near":
                    # The seed places the near edge NEAR_WALL_DROP_PX below the detected near
                    # waterline (the pool wall stands above the water), so that is the line the
                    # lock must hold it on — otherwise locking would undo the drop.
                    line = (line[0] + np.array([0.0, float(seed_mod.NEAR_WALL_DROP_PX)]),
                            line[1])
                out[side] = line

        # A short end does NOT hold a waterline.  The quad's short edges sit at the anchor X values
        # (10 / 15 ft by default), not on the pool walls, so the lock target is the plane's own
        # X = const line through that edge.  Holding them to the detected dock waterline instead
        # drags the whole band onto the wall (measured: a 60 px jump that lands X = 15 on X = 0).
        # At the full 0..35 fit the plane's X = 0 line IS the detected dock waterline, so nothing is
        # lost when the quad does sit on the walls (order 2026-10-27).
        try:
            H = s.homography()
        except Exception:
            H = None
        if H is None:
            return out
        w_ft = float(s.width_ft)
        for name, x_ft in (("left", float(s.dock_offset_ft)),
                           ("right", float(s.dock_offset_ft) + float(s.length_ft))):
            p0 = np.asarray(plane_mod.project(H, x_ft, 0.0), float)
            p1 = np.asarray(plane_mod.project(H, x_ft, w_ft), float)
            if np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)):
                out[name] = (p0, p1 - p0)
        return out

    @staticmethod
    def _x0_end_is_image_left(s) -> bool:
        """Which side of the image the quad's X = 0 edge is on.  Mirrors the corner tags exactly."""
        if s is None or not s.placed:
            return True
        lx = 0.5 * (float(s.corners["00"][0]) + float(s.corners["01"][0]))
        rx = 0.5 * (float(s.corners["10"][0]) + float(s.corners["11"][0]))
        return lx <= rx

    def _maybe_snap_edges(self) -> bool:
        """Hold every checked plane edge on its detected waterline, when the toggle says to.

        The detected lines are exactly what the seed was built from, so this is a real constraint on
        a real measurement, not a magnet to the nearest paint: an edge with no detected line is left
        alone rather than snapped somewhere invented.  Two passes, because a corner sits on two edges
        at once (``00`` is on Top and on Left), so the second pass cleans up what the first moved.
        """
        s = self.plane_session
        if s is None or not s.placed or not self.snap_on_var.get():
            return False
        lines = self._snap_lines()
        if not lines:
            return False
        moved = False
        for _pass in range(2):
            for side, _label in SNAP_SIDE_LABELS:
                if not self.snap_side_vars[side].get() or side not in lines:
                    continue
                point, direction = lines[side]
                moved = s.snap_side_to_line(side, point, direction) or moved
        return moved

    def on_plane_fit(self) -> None:
        if self.plane_session is None:
            self.log("start the plane first")
            return
        self.plane_session.fit_to_frame()
        self._sync_plane_widgets()
        self._redraw_plane()

    def on_plane_flip_x(self) -> None:
        """Change only the X numbering: every corner stays exactly where it is."""
        s = self.plane_session
        if s is None or not s.placed:
            self.log("place the plane's four corners first, then flip")
            return
        before = {t: s.corners[t] for t in plane_mod.CORNER_TAGS}
        s.flip_x()
        same = all(s.corners[t] == before[t] for t in plane_mod.CORNER_TAGS)
        self._sync_plane_widgets()
        self._redraw_plane()
        self.log(f"plane flipped left-right: X=0 is now the end at x={s.corners['00'][0]:.0f} px; "
                 f"the quad did not move{' (verified: every corner kept its pixel)' if same else ''}, "
                 f"only the number scale changed")

    # -- automatic placement from the detected waterlines (PLAN §17) ----------
    def _accepted_frames(self) -> list[int]:
        """Frame numbers the pose detector accepted, if a run has happened in this session.

        These are what pick the calm window: upstream's noise map is only valid where nothing is
        moving through the water, and the clip's own detections are the cheapest evidence of that.
        """
        det = getattr(self.outcome, "detect", None) if self.outcome is not None else None
        if det is None:
            return []
        try:
            return list(det.accepted_frames())
        except Exception:                                            # noqa: BLE001
            return []

    def _dock_hint_x(self) -> float | None:
        """Image x where the clip's dog starts — the best evidence of which side the dock is on.

        The dog runs down the dock and jumps *away* from it, so the first accepted tail-set points sit
        on the dock side.  Used for one thing: when X=0 has to be inherited from the quad instead of
        measured from a dock waterline, a mirror-flipped quad is the one wrong answer no gate can see.
        With no detections there is no hint, and S6 says so.
        """
        det = getattr(self.outcome, "detect", None) if self.outcome is not None else None
        if det is None:
            return None
        xs: list[float] = []
        for r in getattr(det, "records", []) or []:
            if r.get("accepted") and r.get("tailset"):
                xs.append(float(r["tailset"][0]))
                if len(xs) >= 3:
                    break
        return float(np.median(xs)) if xs else None

    def on_refit_waterline(self) -> None:
        """Re-fit: put the quad back on the waterlines that were detected for THIS clip.

        Not a re-detection.  The first fit is the reference — it is the shape the operator validated
        — so this restores it after hand edits instead of looking again and possibly landing
        somewhere else.  With nothing cached yet it simply does the first fit.  Order 2026-10-27.
        """
        if not self.clip:
            self.log("load a clip first")
            return
        if self.plane_session is None:
            self.on_new_plane()
            return
        cached = self._seed_cache.get(self.clip_sha or "")
        session = self.plane_session
        if cached is not None:
            edges, res = cached
            if res.corners:
                block = seed_mod.build_block(res, edges, upstream=waterline_mod.UPSTREAM,
                                             file_sha256=waterline_mod.vendored_sha256())
                session.apply_seed(res.corners, block)
                session.ensure_far_edge_short()
                self.seed_edges = edges
                self.log(f"re-fit: the quad is back on the waterlines detected for this clip "
                         f"({res.level}) — corners "
                         + ", ".join(f"{k} ({v[0]:.0f},{v[1]:.0f})"
                                     for k, v in res.corners.items()))
                self._sync_plane_widgets()
                self._redraw_plane()
                return
        self.log("no detected fit cached for this clip yet — fitting it now")
        self._start_waterline_detection()

    def on_detect_waterline(self) -> None:
        """Force a fresh waterline detection (the result is cached per clip, so New Plane is free).

        The heavy part (a temporal noise map over ~90 frames) runs on the worker thread; the UI is
        only touched from ``_apply_seed`` on the main thread.  The worker gets a *copy* of the session
        so a drag during the wait cannot be read half-written.
        """
        if not self.clip:
            self.log("load a clip first")
            return
        if self.plane_session is None:
            self.on_new_plane()
            if self.plane_session is None:
                return
        self._start_waterline_detection()

    def _start_waterline_detection(self, only: str | None = None,
                                   roi_rect: np.ndarray | None = None) -> None:
        """Run the detector on the clip's first frames and hand the result to ``_apply_seed``.

        ``only`` = ``"far"`` / ``"near"`` re-fits that one long waterline (the manual ROI tool):
        ``roi_rect`` (frame px) replaces its default search band, and the OTHER long waterline is
        carried over from the previous detection unchanged, if there is one.
        """
        s = self.plane_session
        if s is None or not self.clip:
            return
        prev = self.seed_edges if only in ("far", "near") else None
        # The FIT is the full metric axis: the quad snaps to the pool's corners at 0 ft (the dock)
        # and METRIC_LENGTH_FT (35 ft), whatever the anchor boxes say.  The anchors are a manual
        # label adjustment applied afterwards and are never read by the fit (order 2026-10-27).
        L, Wd = float(plane_mod.METRIC_LENGTH_FT), float(s.width_ft)
        shape = (int(s.frame_shape[0]), int(s.frame_shape[1]))
        snapshot = plane_mod.PlaneSession.from_doc({"plane": s.as_dict()})
        roi = self._seed_roi(snapshot)
        edge_rois = self._waterline_rois(shape)
        if only in ("far", "near") and roi_rect is not None:
            edge_rois[only] = np.asarray(roi_rect, dtype=float)
        needed = (only,) if only in ("far", "near") else ("far", "near")
        keep = {"far": "near", "near": "far"}.get(only or "")
        if keep is not None and prev is None:
            self.log(f"no earlier detection to keep the {'bottom' if keep == 'near' else 'top'} "
                     f"waterline from — it is detected in its default band this time")
        clip = Path(self.clip)
        window = (0, SEED_FRAME_COUNT)
        accepted = self._accepted_frames()
        forced = str(self.dock_side_var.get())
        if forced in ("left", "right"):
            hint = 0.0 if forced == "left" else float(shape[1]) - 1.0
            self.log(f"dock side forced to the {forced} by the pane control — X = 0 will be the "
                     f"{forced} short-end waterline")
        else:
            hint = self._dock_hint_x()
            if hint is None:
                self.log("no detections yet, so the dock side is unknown — set the dock-side control "
                         "or run the clip first; X = 0 will be whichever short end the detector picks")
        self._set_detect_buttons("disabled")
        self.log(f"detecting waterlines on {clip.name}: frames {window[0]}-{window[1] - 1} "
                 f"(the clip's opening {SEED_FRAME_COUNT}) — a second or two")
        for name, poly in edge_rois.items():
            if keep is not None and name == keep and prev is not None:
                continue
            full = poly[0, 0] <= 0.5 and poly[1, 0] >= shape[1] - 1.5
            self.log(f"  {name} waterline search region: rows y={poly[:, 1].min():.0f}-"
                     f"{poly[:, 1].max():.0f}, "
                     + ("full width" if full else
                        f"cols x={poly[:, 0].min():.0f}-{poly[:, 0].max():.0f}"))

        def work() -> None:
            try:
                edges = waterline_mod.detect_edges(clip, window=window, roi_poly=roi,
                                                   edge_rois=edge_rois)
                # The opening frames are the asked-for default, not a guarantee: on a clip whose first
                # 10 frames are still moving (the dog is often already in shot) the temporal map only
                # separates the near waterline.  When the long edges are not both there, one wider look
                # at the clip's calm stretch is bought and the operator is told why.
                if not all(getattr(edges, n).found for n in needed):
                    found = ", ".join(edges.found) or "none"
                    self.q.put(("log", f"the first {SEED_FRAME_COUNT} frames gave only: {found} — "
                                       f"widening the waterline window to the clip's calm stretch"))
                    edges = waterline_mod.detect_edges(clip, accepted_frames=accepted, roi_poly=roi,
                                                       edge_rois=edge_rois)
                if keep is not None and prev is not None:
                    # One-waterline re-fit: the other long edge stays exactly as it was.
                    edges = dataclasses.replace(edges, **{keep: getattr(prev, keep)})
                    self.q.put(("log", f"kept the previous "
                                       f"{'bottom' if keep == 'near' else 'top'} waterline; "
                                       f"re-fitted {'top' if only == 'far' else 'bottom'}: "
                                       f"{'found' if getattr(edges, only).found else 'NOT found'}"))
                res = seed_mod.seed_from_edges(edges, length_ft=L, width_ft=Wd,
                                               frame_shape=shape, current=snapshot,
                                               dock_side=forced if forced in ("left", "right") else None,
                                               dock_hint_x=hint)
                self.q.put(("seed", (edges, res)))
            except Exception as exc:                                 # noqa: BLE001
                self.q.put(("seed_error", f"{type(exc).__name__}: {exc}"))
            finally:
                self.q.put(("seed_done", None))

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _waterline_rois(shape: tuple[int, int]) -> dict[str, np.ndarray]:
        """Per-edge waterline search regions (original px) for a frame of ``shape`` = (h, w).

        Full-width bands from ``waterline_mod.WATERLINE_BANDS`` (order 2026-12-04): the near/bottom
        waterline in the bottom half of the frame, the far/top waterline in the quarter above it.
        The manual ROI tool replaces one of them per re-fit (``_start_waterline_detection``).
        """
        h, w = int(shape[0]), int(shape[1])
        return waterline_mod.band_rects(w, h)

    def _set_detect_buttons(self, state: str) -> None:
        """Enable/disable the Re-fit Waterline dropdown, which holds every detection control."""
        self.detect_btn.configure(state=state)

    @staticmethod
    def _seed_roi(session):
        """The session's quad grown 30 % about its centroid, as the detector's search region.

        The top of these frames is sky, roof, banners and arena lights: all high-noise, none of it
        water, and it is what drags the threshold. Growing the quad keeps the pool and the wall
        immediately above it inside the region while excluding the ceiling. A badly placed quad makes
        the region generous rather than restrictive, because the growth is outward.

        ``DD_SEED_ROI=0`` disables it.  Measured on video004 seg01: a fit-to-frame quad puts the
        region's right edge at x ~ 698 while the water runs to x = 958, so the dock side of the pool
        is outside the search region and no short-edge method can see it.

        OFF BY DEFAULT (order 2026-10-28): that measurement is the reason.  ``DD_SEED_ROI=1`` turns
        the clipped region back on for experiments.
        """
        if str(os.environ.get("DD_SEED_ROI", "0")).strip() == "0":
            return None
        if session is None or not session.placed:
            return None
        pts = np.array([session.corners[t] for t in plane_mod.CORNER_TAGS], dtype=float)
        centre = pts.mean(axis=0)
        grown = centre + (pts - centre) * 1.3
        h, w = int(session.frame_shape[0]), int(session.frame_shape[1])
        grown[:, 0] = np.clip(grown[:, 0], 0.0, max(0.0, w - 1.0))
        grown[:, 1] = np.clip(grown[:, 1], 0.0, max(0.0, h - 1.0))
        return grown

    def _apply_seed(self, edges, res) -> None:
        """Main thread: show what was found, and write it only if every gate passed."""
        self.seed_edges = edges
        s = self.plane_session
        gates = " ".join(("warn" if (v.get("pass") and v.get("warn")) else
                          "ok" if v.get("pass") else "FAIL") + f" {k}"
                         for k, v in res.gates.items())
        self.log(f"waterlines: {edges.level} (far {'ok' if edges.far.found else 'no'}, "
                 f"near {'ok' if edges.near.found else 'no'}, "
                 f"dock {'ok' if edges.dock.found else 'no'}, side {edges.dock_side}) · "
                 f"{edges.method} fisher {edges.fisher:.2f} · short-edge method "
                 f"{getattr(edges, 'short_method', 'current')} · frames "
                 f"{edges.window[0]}-{edges.window[1]} · {gates}")
        for name in ("left", "right"):
            e = getattr(edges, name, None)
            if e is not None:
                self.log(f"  short end {name}: {e.status} — {e.reason or 'fitted'}")
        for note in res.notes:
            self.log(f"  seed: {note}")
        for w in edges.warnings:
            self.log(f"  waterline warning: {w}")
        if s is None:
            return
        if res.refused or res.corners is None:
            self.log(f"seed REFUSED — {res.reason}")
            # On the status strip too (order 2026-10-28): a refused seed leaves the DEFAULT quad on
            # screen, and that looks like a plane that was placed and simply wrong.  The operator has
            # to know the fit did not happen before deciding to confirm it.
            self.status.configure(
                text=f"seed refused — the plane was NOT fitted ({res.reason.split(':')[0]})")
            # Even a refused reconstruction leaves real lines on the canvas, so the quad is still slid
            # onto them: "New Plane snaps the plane to the detected waterlines" is the promise, and a
            # refused anchor is a reason not to move the quad projectively, not a reason to ignore the
            # water.
            moved = self._maybe_snap_edges()
            self.log("the quad was left as it was"
                     + (" but its checked edges were slid onto the detected lines" if moved
                        else " and no edge could be snapped")
                     + "; the detected lines stay on the canvas for reference")
            self._sync_plane_widgets()
            self._redraw_plane()
            return
        block = seed_mod.build_block(res, edges, upstream=waterline_mod.UPSTREAM,
                                     file_sha256=waterline_mod.vendored_sha256())
        s.apply_seed(res.corners, block)
        # Far edge short, near edge long (operator order 2026-10-21): the pool is seen down its
        # length, so the far edge must subtend fewer pixels.  Swapping the Y ends keeps every corner
        # where it is and only exchanges which pair is "far", so the operator is not disturbed.
        swapped = s.ensure_far_edge_short()
        # The quad IS the full pool at this point: X = 0 on the dock short edge, X = 35 on the
        # inferred opposite one, the anchors reading 0 / 35.
        self.plane_near_var.set(f"{s.dock_offset_ft:g}")
        self.plane_len_var.set(f"{s.dock_offset_ft + s.length_ft:g}")
        self.log(f"plane placed over the full pool: X 0 → {s.dock_offset_ft + s.length_ft:g} ft")
        # Cache the whole detection against the clip, so New Plane on this clip is instant and the
        # operator is not made to sit through the temporal analysis twice.
        if self.clip_sha:
            self._seed_cache[self.clip_sha] = (edges, res)
        # A seeded plane supersedes a loaded document, exactly like New Plane: keeping both would
        # let a run use a matrix that no longer matches what is on screen.
        self.pool_calib = None
        self.pool_calib_path = None
        self._maybe_snap_edges()
        # ... and the 10 / 15 defaults follow IMMEDIATELY, with no button to press (order 2026-10-28:
        # "this step is critical for minimizing user input").  The plane does not move: apply_anchors
        # re-projects through the same homography, so only the selectable edges slide inward.
        self._place_default_anchors()
        self._sync_plane_widgets()
        self._redraw_plane()
        if swapped:
            self.log("far edge is now the short one (the seed had the pool the other way round)")
        if np.isfinite(res.px_per_ft_x) and np.isfinite(res.px_per_ft_y):
            scale_txt = (f"{res.px_per_ft_x:.1f} px/ft along X at the dock edge "
                         f"({res.px_per_ft_y:.1f} across)")
        else:
            scale_txt = "extent taken from the four detected lines — no px/ft involved"
        self.log(f"seed {res.level}: anchor {res.anchor_ft:g} ft · {scale_txt} · "
                 f"drag a corner or a side to correct it, then Plane Confirmed")

    def on_plane_dims(self) -> None:
        """Apply the two anchors and the width, then hold the checked edges if snapping is on.

        The labels are the operator's (2026-10-21): *Anchor (near dock)* is the X of the quad's
        DOCK-SIDE edge and *Anchor (opposite dock)* the X of its far edge.  The near anchor is where
        the operator types the distance of the visible pool marks (e.g. 6 ft) and puts the two
        dock-side corners on those marks, instead of reaching for a pool corner outside the frame.
        The distance is still measured from the dock, because the anchor composes with the axis
        rather than moving its origin.
        """
        if self.plane_session is None:
            self.log("start the plane first")
            return
        try:
            far = float(self.plane_len_var.get())
            near = float(self.plane_near_var.get() or 0.0)
            Wd = float(self.plane_wid_var.get())
            if Wd <= 0:
                raise ValueError("width must be positive")
            if near < 0:
                raise ValueError("the near-dock anchor cannot be before the dock (0 ft)")
            if far <= near:
                raise ValueError(f"the anchor opposite the dock ({far:g} ft) must be beyond the "
                                 f"near-dock anchor ({near:g} ft)")
            if far > plane_mod.METRIC_LENGTH_FT:
                raise ValueError(f"the +x axis only runs to {plane_mod.METRIC_LENGTH_FT:g} ft — "
                                 f"the far edge cannot be anchored beyond it")
        except ValueError as exc:
            self.log(f"plane size rejected: {exc}")
            return
        self.plane_session.width_ft = Wd
        try:
            info = self.plane_session.apply_anchors(near, far)
        except ValueError as exc:
            self.log(f"anchors not applied: {exc}")
            return
        self.plane_session.notes.append(
            f"anchors applied: {near:g} -> {far:g} ft, width {Wd:g} ft · the quad's short edges "
            f"moved {info['moved_px']:.1f} px, the plane {info['plane_shift_px']:.2e} px")
        self._maybe_snap_edges()
        self._sync_plane_widgets()
        self._redraw_plane()
        self.log(f"anchors {near:g} / {far:g} ft: the quad's short edges moved {info['moved_px']:.1f} px; "
                 f"the plane moved {info['plane_shift_px']:.1e} px (it does not move)")
        if near > 0:
            self.log(f"the quad's dock-side edge now sits at X = {near:g} ft on the fixed "
                     f"0 → {plane_mod.METRIC_LENGTH_FT:g} ft axis; the grid is unchanged")

    def _plane_dims_or_default(self) -> tuple[float, float, float]:
        """``(far anchor, near anchor, width)`` from the pane, defaulting politely."""
        def num(var, fallback: float, name: str) -> float:
            try:
                return float(var.get())
            except (TypeError, ValueError):
                self.log(f"plane {name} {var.get()!r} is not a number — using {fallback:g} ft")
                return fallback
        far = num(self.plane_len_var, SEED_ANCHOR_FAR_FT, "anchor opposite the dock")
        near = num(self.plane_near_var, SEED_ANCHOR_NEAR_FT, "anchor near the dock")
        Wd = num(self.plane_wid_var, float(plane_mod.DEFAULT_WIDTH_FT), "width")
        if far <= near:
            near = 0.0
        return far, near, Wd

    def _sync_plane_widgets(self) -> None:
        s = self.plane_session
        if s is None:
            self.plane_label.configure(text="no plane yet")
            self._sync_nudge_label()
            return
        n = sum(1 for v in s.corners.values() if v is not None)
        seed_tag = ""
        if s.seed:
            lvl = (s.seed.get("seed") or {}).get("level") or "?"
            seed_tag = f" · seed {lvl} ({s.seed.get('placement', 'auto')})"
        self.plane_label.configure(
            text=(f"anchors {s.dock_offset_ft:g} \u2192 "
                  f"{s.dock_offset_ft + s.length_ft:g} ft · axis 0\u2013"
                  f"{plane_mod.METRIC_LENGTH_FT:g} ft · {s.width_ft:g} ft wide · {n}/4 corners"
                  f"{seed_tag}")
                 + ("" if s.placed else " — click the missing ones"))
        # The two anchors are also the widget state: a loaded document (or a seed) puts its own
        # numbers here, so what is on screen and what will be rebuilt agree.
        try:
            self.plane_near_var.set(f"{s.dock_offset_ft:g}")
            self.plane_len_var.set(f"{s.dock_offset_ft + s.length_ft:g}")
            self.plane_wid_var.set(f"{s.width_ft:g}")
        except Exception:                                            # noqa: BLE001
            pass
        self._sync_plane_prompt()
        self._sync_nudge_label()

    def _redraw_plane(self, reset_view: bool = False) -> None:
        """Show the padded photo once, then keep the plane as a vector overlay on top of it.

        The old path re-rendered ``draw_plane`` (photo + grid + handles, all baked in) on every
        corner drag, which at 16x meant re-resizing a crop for each mouse move AND scaling a 3 px
        datum into a 48 px band.  Now the photo is rendered only when the frame or its padding
        changes; a drag or a nudge just re-draws canvas items.
        """
        s = self.plane_session
        if s is None or self.pool_frame is None:
            return
        base = plane_mod.padded_canvas(self.pool_frame, s.pad)
        # Fit on the PHOTO, not on the padded canvas: 35 % padding each side would otherwise make
        # fit-to-window show the frame at a quarter of the pane and leave the rest black.
        fh, fw = self.pool_frame.shape[:2]
        self.calib_view.content_box = (float(s.pad[0]), float(s.pad[1]),
                                       float(s.pad[0]) + float(fw),
                                       float(s.pad[1]) + float(fh))
        key = (id(s), base.shape)
        if reset_view or key != self._plane_shown_key:
            self._plane_shown_key = key
            self.calib_view.show(base, reset_view=reset_view)
        else:
            self.calib_view.redraw_overlay()
        self._sync_plane_prompt()

    def _draw_plane_overlay(self, view) -> None:
        """The plane, its 0-35 ft grid and the handles, as Tk items over the photo.

        Canvas line widths are **screen** pixels, so a 1 px grid line stays 1 px at 16x zoom
        instead of becoming 16 px.  Handles are drawn at a constant 4 px radius for the same
        reason: they are targets, and a target that grows with the zoom covers the pixels the
        operator is aligning to.
        """
        c = view.canvas
        c.delete("overlay")
        self._lock_hotspots = {}
        s = self.plane_session
        if s is None:
            return
        z = float(view.zoom or 1.0)
        ox, oy = float(s.pad[0]), float(s.pad[1])

        def P(p) -> tuple[float, float]:
            return ((float(p[0]) + ox) * z, (float(p[1]) + oy) * z)

        # The detected waterlines (PLAN §17), as dashed screen-px vectors: drawn even when the quad is
        # not placed — that is exactly the state in which the operator presses the button, and a
        # refused seed is only diagnosable if the lines it was refused on are visible.
        if self.seed_edges is not None:
            # Both short ends are drawn, not just the one that won the dock vote: they are what the
            # 2026-10-27 short-edge methods place, and a manual check needs to see both.
            for name, colour in (("left", "#8affc1"), ("right", "#ffb08a"),
                                 ("far", "#ffcc44"), ("near", "#ff8ce0"), ("dock", "#7cf0ff")):
                e = getattr(self.seed_edges, name, None)
                if e is None or not getattr(e, "found", False) or e.fit is None:
                    continue
                (ax, ay), (bx, by) = e.fit["endpoints"]
                x0, y0 = P((ax, ay))
                x1, y1 = P((bx, by))
                if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 1e5:
                    continue
                c.create_line(x0, y0, x1, y1, fill=colour, width=2, dash=(6, 4), tags="overlay")
                if e.points is not None and len(e.points) > 1:
                    step = max(1, len(e.points) // 40)
                    for q in e.points[::step]:
                        qx, qy = P(q)
                        c.create_rectangle(qx - 1.5, qy - 1.5, qx + 1.5, qy + 1.5,
                                           outline=colour, tags="overlay")

        # The manual waterline ROI being dragged, in that waterline's colour.
        if self._roi_target is not None and self._roi_drag is not None:
            colour = "#ffcc44" if self._roi_target == "far" else "#ff8ce0"
            rx0, ry0 = P(self._roi_drag[:2])
            rx1, ry1 = P(self._roi_drag[2:])
            c.create_rectangle(rx0, ry0, rx1, ry1, outline=colour, width=2, dash=(4, 3),
                               tags="overlay")
            c.create_text(min(rx0, rx1) + 4, min(ry0, ry1) + 4, anchor="nw", fill=colour,
                          text=f"{'top' if self._roi_target == 'far' else 'bottom'} waterline ROI",
                          tags="overlay")

        if not s.placed:
            for tag in plane_mod.CORNER_TAGS:
                p = s.corners.get(tag)
                if p is not None:
                    x, y = P(p)
                    c.create_oval(x - 4, y - 4, x + 4, y + 4, outline="#00dcff", width=1,
                                  tags="overlay")
            return

        try:
            H = s.homography()
        except Exception as exc:                                      # noqa: BLE001
            # A degenerate quad (four corners on one line) cannot produce a homography.  Raising
            # here would abort the canvas redraw and take the whole UI down on the next zoom or
            # flip, which is how a bad seed used to present — the lines are drawn above either way.
            c.create_text(12, 12, anchor="nw", fill="#ff8a8a", tags="overlay",
                          text=f"plane not drawable: {exc}"[:160])
            return
        Wd = float(s.width_ft)
        L = float(s.length_ft)
        off = float(s.dock_offset_ft)

        def seg(X0: float, Y0: float, X1: float, Y1: float, colour: str, width: int,
                dash: tuple[int, int] | None = None) -> None:
            a = plane_mod.project(H, X0, Y0)
            b = plane_mod.project(H, X1, Y1)
            if not (_finite2(a) and _finite2(b)):
                return
            (x0, y0), (x1, y1) = P(a), P(b)
            # Skip absurd endpoints: past the vanishing point the projection flips sign and a
            # "line" would be drawn across the whole canvas, which reads as a plane error.
            lim = 1e5
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) > lim:
                return
            kw = {"fill": colour, "width": width, "tags": "overlay"}
            if dash:
                kw["dash"] = dash
            c.create_line(x0, y0, x1, y1, **kw)

        if bool(self.grid_var.get()):
            minor, major = plane_mod.MINOR_FT, plane_mod.MAJOR_FT
            for i in range(int(round(plane_mod.METRIC_LENGTH_FT / minor)) + 1):
                X = i * minor
                is_major = abs(X / major - round(X / major)) < 1e-9
                seg(X, 0.0, X, Wd, "#78d278" if is_major else "#44804a", 1)
                if is_major:
                    a = plane_mod.project(H, X, 0.0)
                    if _finite2(a):
                        x, y = P(a)
                        if abs(x) < 1e5 and abs(y) < 1e5:
                            c.create_text(x + 3, y - 5, text=f"{X:g}'", fill="#96f096",
                                          anchor="sw", font=("", 8), tags="overlay")
            for j in range(int(round(Wd / minor)) + 1):
                Y = j * minor
                is_major = abs(Y / major - round(Y / major)) < 1e-9
                seg(0.0, Y, plane_mod.METRIC_LENGTH_FT, Y,
                    "#63a063" if is_major else "#456b4f", 1)

        # X = 0 is the dock lip: the datum, and the only line that earns 2 px.  It is drawn even when
        # the near anchor puts the quad's own edge further down-pool.
        seg(0.0, 0.0, 0.0, Wd, "#3c78ff", 2)
        # The two +x anchors: dashed, because they are placement aids, not metric facts.
        seg(off, 0.0, off, Wd, "#ff9f43", 1, dash=(2, 3))
        seg(off + L, 0.0, off + L, Wd, "#e6d24a", 1, dash=(4, 3))
        seg(off, 0.0, off + L, 0.0, "#00c8ff", 1)
        seg(off, Wd, off + L, Wd, "#00c8ff", 1)

        placed_pts = [p for p in s.corners.values() if p is not None]
        cx0 = sum(p[0] for p in placed_pts) / max(1, len(placed_pts))
        cy0 = sum(p[1] for p in placed_pts) / max(1, len(placed_pts))
        for tag in plane_mod.CORNER_TAGS:
            p = s.corners.get(tag)
            if p is None:
                continue
            x, y = P(p)
            c.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#ffffff", outline="#3c78ff",
                          width=1, tags="overlay")
            # Tag well outside the quad and clear of the 5 ft labels, which sit ~10 px off the line
            right, below = p[0] >= cx0, p[1] >= cy0
            anchor = ("nw" if right and below else "ne" if below else "sw" if right else "se")
            c.create_text(x + (18 if right else -18), y + (20 if below else -20), text=tag,
                          fill="#dfe7ff", anchor=anchor, font=("", 7), tags="overlay")
        for name in plane_mod.SIDE_TAGS:
            m = s.side_midpoint(name)
            if m is None:
                continue
            x, y = P(m)
            if name in ("back", "front"):
                # The two LONG edges get a solid centreline handle you can pull (order 2026-10-27):
                # dragging it moves the edge along its own normal only, so the waterline cannot be
                # slid sideways or rotated by accident.
                c.create_oval(x - 6, y - 6, x + 6, y + 6, fill="#00c8ff", outline="#ffffff",
                              width=1, tags="overlay")
            else:
                c.create_oval(x - 3, y - 3, x + 3, y + 3, outline="#c8c8c8", width=1,
                              tags="overlay")
            # The lock, just outside the quad on this edge's own normal.  Clicking it holds or
            # releases THIS edge on its detected waterline; all four start locked (order 2026-10-27).
            cxq, cyq = P((cx0, cy0))
            ddx, ddy = x - cxq, y - cyq
            dn = float(np.hypot(ddx, ddy)) or 1.0
            lx, ly = x + 21.0 * ddx / dn, y + 21.0 * ddy / dn
            self._draw_lock(c, lx, ly, bool(self.snap_side_vars[name].get()))
            self._lock_hotspots[name] = (lx, ly)
        for handle in {s.selected, s.dragging}:
            if handle is None:
                continue
            p = (s.corners.get(handle) if handle in plane_mod.CORNER_TAGS
                 else s.side_midpoint(handle))
            if p is None:
                continue
            x, y = P(p)
            c.create_oval(x - 9, y - 9, x + 9, y + 9,
                          outline="#ffee66" if handle == s.selected else "#ffffff",
                          width=2, tags="overlay")

    def _sync_plane_prompt(self) -> None:
        """No-op since 2026-10-27: the "pool plane: drag corners…" label was removed from the pane.

        The plane panel and the log already say what state the quad is in; the duplicated prompt was
        the text the operator asked to have taken off the screen.
        """
        return

    def on_build_plane(self) -> None:
        """Plane Confirmed: commit the plane, then hand the operator the inner anchor pair.

        The document is built from the FULL-pool quad — that is the fit, and it is what the
        measurement uses.  Only afterwards do the anchors move to their 10 / 15 ft defaults, so the
        next drag starts inside the pool instead of at its walls.  ``apply_anchors`` re-projects
        through the same homography, so the plane itself does not move (measured: ~1e-12 px).
        """
        s = self.plane_session
        # Pressing the button twice must not turn the 10/15 band into the document: if the quad is
        # sitting on the post-confirmation defaults, restore the pool-wide labels first.
        if s is not None and s.placed and                 abs(s.dock_offset_ft - SEED_ANCHOR_NEAR_FT) < 1e-9 and                 abs(s.length_ft - (SEED_ANCHOR_FAR_FT - SEED_ANCHOR_NEAR_FT)) < 1e-9:
            try:
                s.apply_anchors(0.0, float(plane_mod.METRIC_LENGTH_FT))
            except Exception:                                        # noqa: BLE001
                pass
        doc = self._build_pool_doc()
        if doc is not None:
            from tkinter import messagebox
            choice = messagebox.askyesnocancel(
                "Plane Confirmed",
                "Save this plane to disk?\n\n"
                "Yes = save it (you name it next), No = use it without saving, Cancel = abort")
            if choice is True:
                # Single save path: prompts for a prefix and writes
                # planes/<prefix>_<timestamp>.pool.json, set as the active plane.
                self.on_save_pool()
            elif choice is False:
                self._show_pool_doc(doc, source="aligned plane")
                self.log("plane calibration applied (not saved)")
            else:
                return

            self._place_default_anchors()
            self._refresh_plane_choices()

    def _place_default_anchors(self) -> None:
        """Switch the selectable quad to the 10 / 15 ft defaults, leaving the plane where it is."""
        s = self.plane_session
        if s is None or not s.placed:
            return
        try:
            info = s.apply_anchors(SEED_ANCHOR_NEAR_FT, SEED_ANCHOR_FAR_FT)
        except ValueError as exc:
            self.log(f"default anchors not placed: {exc}")
            return
        except Exception as exc:                                     # noqa: BLE001
            self.log(f"default anchors not placed: {type(exc).__name__}: {exc}")
            return
        self._sync_plane_widgets()
        self._redraw_plane()
        self.log(f"anchors now {SEED_ANCHOR_NEAR_FT:g} / {SEED_ANCHOR_FAR_FT:g} ft: the quad's short "
                 f"edges moved {info['moved_px']:.1f} px, the plane "
                 f"{info['plane_shift_px']:.1e} px (it does not move)")

    def _plane_id(self) -> str:
        """The plane's id: its saved prefix, else a neutral placeholder until it is saved.

        Competition model: the id is never derived from the clip — a plane is not clip-bound.
        """
        if self._plane_setup_id:
            return str(self._plane_setup_id)
        return "plane"

    def _build_pool_doc(self) -> dict | None:
        """Build the document from the quad as it stands, or log why it could not be built."""
        s = self.plane_session
        if s is None:
            self.log("start the plane first")
            return None
        try:
            return s.build(self._plane_id(), lens=self.pool_lens,
                           notes="water-surface plane (app_gui)")
        except Exception as exc:  # noqa: BLE001 - a bad quad must not kill the pane
            self.log(f"plane document not buildable: {type(exc).__name__}: {exc}")
            return None

    def _show_pool_doc(self, doc: dict, *, source: str, path: str | Path | None = None) -> None:
        """Adopt a pool document and say so in one line.

        The old 12-line gate/mapping dump is gone (operator order 2026-10-21: *"this is too much
        information to display"*).  What decides anything is still evaluated — a plane document's
        delivery gate is P1-P4 — but it is reduced to ``gates PASS`` / ``GATES FAIL`` in the status
        label, with the failing detail in the session log where it can be read on demand.
        """
        gates = doc.get("gates") or pool_calib_mod.validate_gates(doc)
        ok = pool_calib_mod.gates_pass(gates)
        pgates = doc.get("plane_gates") or {}
        pok = all(g["pass"] for g in pgates.values()) if pgates else True
        plane_doc = bool(doc.get("plane"))
        delivery_ok = pok if plane_doc else (ok and pok)

        self.pool_calib = doc
        self.pool_calib_path = None if path is None else Path(path)
        # No route and no gate verdict on the status line (order 2026-10-28: "remove ... route
        # A_correspondences gates PASS").  The gate detail still goes to the log, where a failure can
        # be read; the strip is a state line, not a report.
        self.pool_status.configure(text=f"{doc.get('setup_id')}")
        for name, g in list(pgates.items()) + list(gates.items()):
            if not g.get("pass"):
                # Only P1-P4 can fail delivery on this route; a W gate grades the pose that route A
                # reconstructs as a by-product (with an assumed lens), so it is labelled, not trusted.
                tag = "" if name.startswith("P") else " (informational, not a delivery gate)"
                self.log(f"  gate {name}{tag} FAIL: {g.get('detail')}")
        if plane_doc and gates:
            self.log("  the W gates grade the reconstructed pose — informational on this route: the "
                     "answer is the plane homography, so they can fail while every distance is right")
        if not delivery_ok:
            self.log("this document fails its own gate — any distance it produces is wrong by an "
                     "unmeasured amount; fix the plane before using it")
        mp = doc.get("mapping") or {}
        if mp.get("probe"):
            worst = max(r["roundtrip_error_ft"] for r in mp["probe"])
            at0 = mp.get("px_per_ft_along_at_0")
            self.log(f"  mapping: {'n/a' if at0 is None else f'{at0:.1f} px/ft along X at 0 ft'}, "
                     f"round-trip worst {worst:.1e} ft")
        self.log(f"pool calibration from {source}")
        self._redraw_plan()

    def on_save_pool(self, prefix: str | None = None) -> None:
        """Save the current plane as ``planes/<prefix>_<timestamp>.pool.json``.

        Competition model: a plane is **not** tied to a clip.  The operator names it with a
        prefix (e.g. the event or pool) and that one plane is reused for every clip.  A
        timestamp is always appended so a new save can never overwrite an older plane.
        """
        if self.plane_session is None or not self.plane_session.placed:
            self.log("nothing to save — make a plane and place its four corners first")
            return
        if prefix is None:
            from tkinter import simpledialog
            prefix = simpledialog.askstring(
                "Save Plane", "Plane name prefix (e.g. event or pool):",
                initialvalue=(self._plane_setup_id or "plane"))
            if not prefix:
                self.log("plane save cancelled")
                return
        prefix = str(prefix).strip().replace(" ", "_") or "plane"
        doc = self._build_pool_doc()
        if doc is None:
            return
        from datetime import datetime
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = f"{prefix}_{stamp}"
        path = pool_calib_mod.setup_path(base, self.plane_dir)
        k = 2
        while path.exists() and k <= 99:   # never overwrite: a same-second clash gets a counter
            base = f"{prefix}_{stamp}_{k}"
            path = pool_calib_mod.setup_path(base, self.plane_dir)
            k += 1
        setup_id = base
        doc["setup_id"] = setup_id
        doc.pop("clips", None)
        try:
            pool_calib_mod.save(doc, path)
        except Exception as exc:  # noqa: BLE001
            self.log(f"plane save failed: {type(exc).__name__}: {exc}")
            self.pool_status.configure(text="SAVE FAILED — see the log")
            return
        self._plane_setup_id = setup_id
        self.pool_calib = doc
        self.pool_calib_path = path
        self._set_active_plane(path)
        self._refresh_plane_choices()
        if hasattr(self, "plane_pick_var"):
            self.plane_pick_var.set(setup_id)
        self.pool_status.configure(text=f"plane saved — {path.name}")
        self.log(f"plane saved to {path} (setup id {setup_id}) — reused for every clip")
        self._redraw_plan()

    def _clip_sha(self) -> str:
        """The clip's sha256, computed once and kept (it keys the waterline seed cache only)."""
        if not self.clip_sha and self.clip is not None:
            try:
                self.clip_sha = video_mod.sha256(self.clip)
            except Exception as exc:                                 # noqa: BLE001
                self.log(f"could not hash the clip ({type(exc).__name__}: {exc})")
                self.clip_sha = ""
        return self.clip_sha or ""

    # -- the remembered active plane (one per competition, no per-clip matching) ----------
    def _read_active_plane_path(self) -> Path | None:
        """The plane path remembered from a previous session, if it still exists."""
        try:
            data = json.loads(Path(self.active_plane_path).read_text(encoding="utf-8"))
            p = Path(str(data.get("path") or ""))
            return p if p.is_file() else None
        except Exception:                                            # noqa: BLE001
            return None

    def _set_active_plane(self, path: str | Path) -> None:
        """Remember ``path`` as the one active plane and persist it for the next session."""
        self._active_plane_path = Path(path)
        try:
            self.active_plane_path.parent.mkdir(parents=True, exist_ok=True)
            self.active_plane_path.write_text(
                json.dumps({"path": str(Path(path))}), encoding="utf-8")
        except Exception as exc:                                     # noqa: BLE001
            self.log(f"could not remember the active plane ({type(exc).__name__}: {exc})")

    def _restore_plane_for_view(self) -> None:
        """Keep the one active plane across clip opens (competition model).

        Called when a clip is opened.  It does NOT match a plane to the clip: if a plane is
        already active it stays and is simply redrawn on this clip's frame; otherwise the plane
        remembered in ``data/active_plane.json`` is restored; otherwise the pane says none.
        """
        if self.plane_session is not None:
            if self.clip:
                try:
                    self.pool_frame = read_frame(self.clip, int(self.calib_frame_idx.get()))
                except Exception:                                    # noqa: BLE001
                    self.pool_frame = None
                if (self.pool_frame is not None and self.plane_session.frame_shape[0]
                        and tuple(self.plane_session.frame_shape[:2])
                        != tuple(self.pool_frame.shape[:2])):
                    self.log("WARNING: the active plane was placed on a different frame size "
                             f"({tuple(self.plane_session.frame_shape[:2])} vs "
                             f"{tuple(self.pool_frame.shape[:2])}) — re-place it if the camera moved")
            self._sync_plane_widgets()
            self._redraw_plane(reset_view=False)
            self.pool_status.configure(text=f"{self._plane_setup_id or 'plane'} (active)")
            return
        if self._active_plane_path is not None and Path(self._active_plane_path).is_file():
            try:
                doc = pool_calib_mod.load(self._active_plane_path)
            except Exception as exc:                                 # noqa: BLE001
                self.log(f"could not restore the active plane ({type(exc).__name__}: {exc})")
                self.pool_status.configure(text="no plane selected")
                return
            self._apply_plane_doc(doc, self._active_plane_path)
            return
        self.pool_status.configure(text="no plane selected")

    def _apply_plane_doc(self, doc: dict, path: str | Path | None = None) -> None:
        """Adopt a loaded plane document, restoring its editable quad when it has one."""
        self._show_pool_doc(doc, source=str(path or "saved plane"), path=path)
        self._plane_setup_id = doc.get("setup_id")
        if path is not None:
            self._set_active_plane(path)
        self._refresh_plane_choices()
        try:
            display = str(doc.get("setup_id") or "")
            if not display and path is not None:
                display = Path(path).stem
            self.plane_pick_var.set(display)
        except Exception:                                            # noqa: BLE001
            pass
        try:
            self.plane_session = plane_mod.PlaneSession.from_doc(doc)
        except Exception as exc:  # noqa: BLE001
            self.plane_session = None
            self.log(f"no editable plane in this document ({exc}) — it can still be used as input")
        if self.plane_session is not None:
            if self.clip:
                self.pool_frame = read_frame(self.clip, int(self.calib_frame_idx.get()))
                if self.pool_frame is not None and not self.plane_session.frame_shape[0]:
                    self.plane_session.frame_shape = self.pool_frame.shape[:2]
            self._sync_plane_widgets()
            self._redraw_plane(reset_view=True)
            self.log("plane loaded — it is reused for every clip (no per-clip matching)")

    def on_pick_plane(self, _event=None) -> None:
        """Adopt the chosen saved plane; it becomes the one active plane for every clip."""
        sid = str(self.plane_pick_var.get())
        if not sid:
            return

        # Check if plane is different
        if self.plane_session is not None and self.plane_session.placed:
            from tkinter import messagebox
            response = messagebox.askyesnocancel("Warning", "You have an unsaved plane on screen. Do you want to save it before loading a new one?")
            if response is True:
                # Save current
                self.on_build_plane()
            elif response is False:
                # Discard current
                pass
            else:
                # Cancel
                # Reset dropdown to previous or empty
                return

        # Load selected plane (match by setup id or filename stem).
        found = False
        for path in pool_calib_mod.list_setups(self.plane_dir):
            try:
                doc = pool_calib_mod.load(path)
            except Exception:
                continue
            stem = path.stem
            if stem.endswith(".pool"):
                stem = stem[:-5]
            if str(doc.get("setup_id")) == sid or stem == sid or path.stem == sid:
                self._apply_plane_doc(doc, path)
                found = True
                break

        if found:
            self.log(f"plane {sid} adopted")
        else:
            self.log(f"saved plane {sid!r} is no longer on disk")
    def _refresh_plane_choices(self) -> None:
        """The saved-plane list: every ``*.pool.json`` in ``self.plane_dir``, newest first.

        Competition model: the dropdown shows **all** previously saved planes and nothing else —
        no ``auto`` entry.  Selecting one makes it the single active plane for every clip.
        """
        pick = getattr(self, "plane_pick", None)
        if pick is None:
            return

        plane_paths: list[Path] = []
        try:
            for p in pool_calib_mod.list_setups(self.plane_dir):
                pp = Path(p)
                if pp.exists():
                    plane_paths.append(pp)
        except Exception:
            pass

        seen_paths: set = set()
        unique_planes: list[tuple[float, Path]] = []
        for p in plane_paths:
            try:
                resolved = p.resolve()
            except Exception:
                resolved = p
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            try:
                mtime = resolved.stat().st_mtime
            except Exception:
                mtime = 0.0
            unique_planes.append((mtime, resolved))

        unique_planes.sort(key=lambda x: x[0], reverse=True)

        values: list[str] = []
        for _mtime, p in unique_planes:
            sid = p.stem
            if sid.endswith(".pool"):
                sid = sid[:-5]
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                # Only real pool-plane documents belong in the picker (a stray JSON, or an old
                # 1-D calibration, must not appear as a selectable plane).
                pool_calib_mod.require_schema(doc)
                sid = str(doc.get("setup_id") or sid)
            except Exception:
                continue
            if sid and sid not in values:
                values.append(sid)

        try:
            pick.configure(values=values)
        except Exception:                                            # noqa: BLE001
            pass
        current = str(self.plane_pick_var.get() or "")
        if current and current not in values:
            # The selection points at a plane that is no longer on disk (or a placeholder): clear
            # it rather than silently showing an unrelated plane as if it were selected.
            self.plane_pick_var.set("")

    def _setup_capture_tab(self) -> None:
        pass
        """
        import tkinter as tk
        from tkinter import ttk
        
        for widget in self.tab_capture.winfo_children():
            widget.destroy()
            
        wip_label = ttk.Label(self.tab_capture, text="WIP", font=("Arial", 48, "bold"), anchor="center")
        wip_label.pack(expand=True, fill="both")
        """

    def _update_video_stream(self) -> None:
        pass

    def on_capture_jump(self) -> None:
        if not self.zed_recorder:
            self.on_toggle_camera()
            # Wait for camera to initialize
            time.sleep(2.0)
            
        if self.zed_recorder:
            self.zed_recorder.trigger_capture("captured_jump")
            self.log("Capture triggered for last 10 seconds.")
            # Auto-turn off
            self.root.after(11000, self.on_toggle_camera)
        else:
            self.log("ZED recorder not available.")



    def on_toggle_camera(self) -> None:
        if self.zed_recorder:
            self.zed_recorder.stop_and_release()
            self.zed_recorder = None
            self.camera_toggle_btn.configure(text="CAMERA LIVE")
            self.video_label.configure(image="", text="CAMERA OFFLINE", background="black")
        else:
            # Re-initialize
            from dog_diving.zed_recorder import DualZEDXLiveBuffer
            self.zed_recorder = DualZEDXLiveBuffer(
                output_dir="data/svo_recordings",
                clips_dir="data/clips",
                chunk_seconds=CAPTURE_SECONDS,
                fps=30
            )
            if self.zed_recorder.start():
                self.camera_toggle_btn.configure(text="CAMERA OFFLINE")
                self.video_label.configure(text="")
            else:
                self.zed_recorder = None
                self.log("Failed to start ZED cameras.")

    # -- Process ------------------------------------------------------------
    def _model_choices(self) -> list[str]:
        """Every .pt in ``models/``, current selection first — the trajectory fork's behaviour."""
        import glob
        try:
            found = sorted(glob.glob(str(Path(MODELS_DIR) / "*.pt")))
        except Exception:  # noqa: BLE001
            found = []
        cur = str(self.model_var.get()) if getattr(self, "model_var", None) else ""
        return list(dict.fromkeys(([cur] if cur else []) + found))

    # -- backbone scale (n / s), driven by the config registry ----------------
    @staticmethod
    def _scale_choice_for(spec_or_path) -> str:
        """Combobox label for a registry spec (or a checkpoint path), e.g. ``n — yolo26n · dogs v5``.

        An undeclared checkpoint returns :data:`SCALE_CUSTOM_LABEL` — never a parsed guess from the
        file name, because ``yolo26s-pose.pt`` and ``yolo26s-pose_dogs_clahe.pt`` share a backbone
        name and mean completely different keypoints.
        """
        spec = (spec_or_path if hasattr(spec_or_path, "filename")
                else spec_for_path(spec_or_path))
        if spec is None:
            return SCALE_CUSTOM_LABEL
        return f"{spec.scale} — {spec.label}"

    def _scale_specs(self) -> dict[str, object]:
        """Label -> ``ModelSpec`` for every selectable (dog-family) checkpoint, in registry order."""
        return {self._scale_choice_for(spec): spec for spec in dog_specs()}

    def _scale_choices(self) -> list[str]:
        return list(self._scale_specs()) + [SCALE_CUSTOM_LABEL]

    def _scale_status_text(self, model_path) -> str:
        """What the scale box resolved to, with the registry's role — or ``custom``."""
        spec = spec_for_path(model_path)
        if spec is None:
            return "custom checkpoint — not declared in the registry"
        return f"{spec.scale}-scale · {spec.role}"

    def on_scale_pick(self, _event=None) -> None:
        """Backbone choice: move the pose-model file onto that scale's declared checkpoint.

        The file stays the thing that runs (``DetectConfig.model_path``, and therefore the cache
        key); the scale is a selector into the registry, not a second source of truth.
        """
        spec = self._scale_specs().get(self.scale_var.get())
        if spec is None:
            self.log("base model: custom — the weights file above decides the checkpoint")
            return
        if not spec.is_file():
            self.scale_status.configure(text=f"{spec.scale}-scale · MISSING")
            self.log(f"backbone {spec.scale}: declared checkpoint is missing ({spec.filename})")
            return
        self.model_var.set(str(spec.path))
        self.cmb_model.configure(values=self._model_choices())
        self.on_model_pick()

    def on_model_pick(self, _event=None) -> None:
        path = Path(str(self.model_var.get()))
        if not path.is_file():
            self.log(f"pose model not found: {path}")
            self.model_status.configure(text="missing")
            return
        self.model_status.configure(text=path.name)
        # keep the backbone box honest: a file pick re-answers "n or s?"
        spec = spec_for_path(path)
        if hasattr(self, "scale_var"):
            self.scale_var.set(self._scale_choice_for(spec))
            self.cmb_scale.configure(values=self._scale_choices())
        if hasattr(self, "scale_status"):
            self.scale_status.configure(text=self._scale_status_text(path))
        self.log(f"weights: {path.name} — switching checkpoints invalidates warm tracks; the "
                 f"next Run re-runs inference")
        if spec is not None:
            measured = spec.measured_line()
            self.log(f"  registry: {spec.scale}-scale, {spec.role}, layout {spec.layout}"
                     + (f" — measured on the 46-frame set: {measured}" if measured
                        else " — not measured on the labelled set"))
        else:
            self.log("  registry: undeclared checkpoint — its keypoint layout is resolved at load "
                     "and its accuracy has not been measured here")

    def on_model_browse(self) -> None:
        from tkinter import filedialog
        start = Path(str(self.model_var.get())).parent
        p = filedialog.askopenfilename(
            title="Choose a .pt pose checkpoint",
            initialdir=str(start if start.is_dir() else MODELS_DIR),
            filetypes=[("ultralytics checkpoint", "*.pt"), ("all", "*.*")],
        )
        if not p:
            return
        self.model_var.set(p)
        self.cmb_model.configure(values=self._model_choices())
        self.on_model_pick()

    def _model_for(self, cfg: "detect_mod.DetectConfig"):
        """Load (or reuse) the checkpoint for ``cfg``, verifying it has a known keypoint layout."""
        key = str(cfg.model_path)
        model = self._models.get(key)
        if model is None:
            model = detect_mod.load_model(cfg)          # load_model calls verify_checkpoint
            self._models[key] = model
            try:
                layout = detect_mod.verify_checkpoint(model)
                shape, names = list(layout.kpt_shape), dict(layout.names)
            except Exception as exc:  # noqa: BLE001
                layout, shape, names = None, ["?"], {}
                self.q.put(("log", f"MODEL REFUSED: {exc}"))
            if layout is not None:
                self.q.put(("log", f"model OK: {Path(key).name} layout={layout.key} "
                                   f"kpt_shape={shape} names={names}"))
                if layout.tailset_derived:
                    self.q.put(("log", f"WARNING: {layout.key} has no tailset keypoint — the tailset "
                                       f"is derived as {layout.tailset_source}. On Dog Diving footage "
                                       f"this checkpoint sees the person, not the dog."))
        return model

    def _model_load_failed(self, exc: BaseException) -> None:
        """Report a checkpoint-load failure in the log, not as a dead worker thread.

        ``_model_for`` runs *outside* ``run_pipeline``, so its exceptions used to escape the
        worker: the thread died with only a stderr traceback, no outcome was queued, and Run
        stayed disabled for the rest of the session.  A missing ``ultralytics`` is the common
        case (wrong interpreter — see ``run_app.cmd``), so it gets its own message.
        """
        msg = f"{type(exc).__name__}: {exc}"
        missing = getattr(exc, "name", None) or ""
        if isinstance(exc, ModuleNotFoundError) and missing.split(".")[0] == "ultralytics":
            msg = (f"pose model cannot load — no 'ultralytics' in {sys.executable}. "
                   f"Install requirements.txt into that interpreter, or start the app with "
                   f"run_app.cmd so the project venv is used.")
        app_logging.write_crash(
            f"MODEL LOAD FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        )
        self.q.put(("run_error", msg))

    def _run_worker(self, fn: Callable[[], None]) -> None:
        """Run a worker; an uncaught failure reaches the crash log, not just stderr."""
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a dead thread must not disable Run
            app_logging.write_crash(
                f"PIPELINE WORKER CRASHED\n{traceback.format_exc()}"
            )
            try:
                self.q.put(("run_error",
                            f"{type(exc).__name__}: {exc} (full traceback in crash.log)"))
            except Exception:  # noqa: BLE001
                pass
    def on_run(self) -> None:
        if not self.clip:
            self.log("load a clip first")
            return
        if self.pool_calib is None:
            self.log("no plane selected — pick one in the 'plane' dropdown (or make one with New Plane)")
            return
        if self.stability is None:
            self.log("run the stability check first (PLAN §5 step 1)")
            return
        try:
            stability_mod.assert_usable(self.stability, override=self.stability_overridden,
                                        note="GUI run")
        except Exception as exc:  # noqa: BLE001
            self.log(f"BLOCKED: {exc}")
            return

        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.cancel_event = threading.Event()
        self.progress.configure(value=0.0)
        self.progress_label.configure(text="starting…")
        self.contact_mode.configure(
            text=f"contact frame: {self.outcome_frame_spec()}")
        contact_spec = self.contact_spec()
        clip, calib = self.clip, self.calib
        pool_calib, pool_path = self.pool_calib, (
            None if self.pool_calib_path is None else str(self.pool_calib_path))

        min_points = int(self.min_points_var.get())
        self.log(f"minimum accepted points: {min_points}"
                 + ("" if min_points > 0 else "  (ladder off — fixed thresholds)"))

        selection = Path(str(self.model_var.get()))
        export_target = detect_mod.engine_export_target(selection)
        build_engine = False
        if export_target is not None:
            if "pytest" in sys.modules:
                build_engine = False
            else:
                from tkinter import messagebox
                build_engine = bool(messagebox.askyesno(
                    "Build TensorRT engine?",
                    f"No TensorRT engine for {selection.name}.\n\n"
                    f"Build {export_target.name} now? This runs on the GPU and "
                    f"takes roughly 30-90 s; detection starts once it is built.",
                    parent=self.root,
                ))
            if not build_engine:
                self.log(f"engine build declined — using the .pt checkpoint {selection.name}")

        model_path, note = detect_mod.resolve_runtime_model(selection)
        if note and not build_engine:
            self.log(note)
        if not model_path.is_file():
            self.log(f"pose model not found: {model_path} — pick one before running")
            return
        if hasattr(self, "model_status"):
            self.model_status.configure(text=model_path.name)
        self.log(f"weights: {model_path.name}")

        def work() -> None:
            if build_engine and export_target is not None:
                try:
                    self.q.put(("log", f"building TensorRT engine {export_target.name}…"))
                    detect_mod.export_engine(selection, imgsz=DEFAULT_IMGSZ)
                    self._models.pop(str(selection), None)  # reload through resolve (engine exists)
                    self.q.put(("log", f"engine built: {export_target.name}"))
                except Exception as exc:  # noqa: BLE001
                    self.q.put(("log", f"engine build FAILED: {exc} — using the .pt"))
            cfg = detect_mod.DetectConfig(model_path=selection, imgsz=DEFAULT_IMGSZ,
                                          conf=DEFAULT_CONF, kp_conf=DEFAULT_KP_CONF)
            try:
                model = self._model_for(cfg)
            except Exception as exc:  # noqa: BLE001 — a dead thread must not leave Run disabled
                self._model_load_failed(exc)
                return
            outcome = run_pipeline(
                clip, calib=calib, pool_calib=pool_calib, pool_calib_path=pool_path,
                cfg=cfg, model=model,
                out_dir=OUT_DIR, contact=contact_spec, draw=True,
                cancel_event=self.cancel_event,
                on_progress=lambda p: self.q.put(("progress", p)),
                min_points=min_points,
            )
            self.q.put(("outcome", outcome))

        self.worker = threading.Thread(
            target=self._run_worker, args=(work,), name="pipeline-run", daemon=True
        )
        self.worker.start()
        self.log("run started (worker thread)")

    def contact_spec(self) -> str:
        """The Run button always uses candidate #1 (PLAN §5's preselected pick).

        The operator changes it afterwards in Review, which re-measures without
        re-running inference — that is the whole point of the two-step design.
        """
        return "auto"

    def outcome_frame_spec(self) -> str:
        """What the contact frame will be — no parenthetical, no advice (order 2026-10-28).

        The old value was ``"auto (PLAN §5 candidate #1); adjust in Review"``: a document section
        number and a pointer at a control the operator can already see.
        """
        return "auto"

    def on_cancel(self) -> None:
        self.cancel_event.set()
        self.log("cancel requested — this reaches the inference loop only")
        self.cancel_btn.configure(state="disabled")

    def on_preview(self) -> None:
        if not self.clip:
            return
        idx = int(self.calib_frame_idx.get()) if self.review is None else (
            self.review.frame or 0)
        vis = annotated_frame(self.clip, idx, traj=None, contact=None, calib=self.calib,
                              measurement=None, show_grid=bool(self.grid_var.get()),
                              pool_doc=self.pool_calib, pool_result=self.pool_result)
        if vis is None:
            self.log(f"could not read frame {idx}")
            return
        self.process_view.show(vis)
        self.log(f"preview rendered for frame {idx} (no inference)")

    # -- Review -------------------------------------------------------------
    def _install_review(self, outcome: PipelineOutcome) -> None:
        assert outcome.run is not None
        run = outcome.run
        self.outcome = outcome
        # A new run is a new timeline: stop any in-flight playback before replacing review.
        self._stop_replay()
        # The 3-D route's per-clip result, when one ran.  Read back from the run rather than from
        # anything cached, so the overlay can only ever show a translation this run actually produced.
        self.pool_result = run.get("pool_translation")
        # The adaptive-threshold ladder this run's detection actually used (None when the fixed
        # thresholds applied throughout).  Read back from the run, like the pool result above.
        self.ladder = (run.get("result") or {}).get("detection_ladder")
        if self.ladder:
            for label, value in ladder_rows(self.ladder):
                self.log(f"{label}: {value}")
        if self.pool_result is not None:
            notes = self.pool_result.get("notes") or []
            self.log(f"pool translation: {self.pool_result.get('route')} route, "
                     f"{self.pool_result.get('n_track_points')} track points, "
                     f"{len(notes)} note(s)")
            cc = self.pool_result.get("cross_check") or {}
            if cc.get("compared"):
                self.log(f"cross-check: 3-D {cc['d3d_in']:.2f} in vs 1-D {cc['d1d_in']:.2f} in "
                         f"({cc['diff_in']:+.2f} in, {'AGREE' if cc['agree'] else 'DISAGREE'})")
        self.review = ReviewState(
            clip=Path(run["clip"]), traj=run["trajectory"], contact=run["contact"],
            calib=self.calib, pool_doc=self.pool_calib,
            image_size=(run["video"].width, run["video"].height),
            n_frames=int(run["video"].n_frames),
        )
        # Playback (step 4c): a fresh scheduler for this run's fps + frame count.  ``on_frame``
        # lands in on_slider, so playback and the manual slider share one code path.
        self.replay = replay_mod.ReplayScheduler(
            float(run["video"].fps), speed=replay_mod.REPLAY_SPEED,
            n_frames=int(run["video"].n_frames),
            after=self.root.after, after_cancel=self.root.after_cancel,
        )
        self.replay.on_frame = self._replay_frame
        self.replay.on_finish = self._replay_finish
        self._sync_play_btn()
        # A new run re-derives the entry point from its own detections: carrying the old frame over
        # would silently measure a point this run may not even have.
        self.review.entry_frame = None
        self.review.entry_live = False
        # A pending accept belongs to the run it was captured from; a new run leaves nothing pending.
        self.pending_accept = None
        if hasattr(self, "accept_label"):
            self.accept_label.configure(text="(nothing accepted)")
        # The scoring method is the operator's choice, not the run's: keep whatever the switch is
        # set to, so a run started after picking "Trajectory plane" is scored that way.
        if hasattr(self, "space_var"):
            self.review.set_space(self.space_var.get())
        self._last_space = self.review.space
        self._last_space_number = None
        if hasattr(self, "entry_live_var"):
            self.entry_live_var.set(False)
        # Order 2026-10-28: the list opens on the detections the arc actually uses — the last
        # trajectory.LAST_N_POINTS — instead of reading "55 of 55" while the fit used 20.  The
        # measurement is unaffected (it takes the final KEPT detection, which is still included).
        dropped = self.review.focus_trajectory_window()
        if dropped:
            rows = self.review.point_rows()
            self.log(f"points: {sum(1 for r in rows if r['included'])} of {len(rows)} kept — the "
                     f"trajectory uses the last {trajectory_mod.LAST_N_POINTS} detection(s); the "
                     f"other {dropped} were deselected (Include all brings them back)")
        self.slider.configure(to=max(1, self.review.n_frames - 1))
        if self.review.frame is not None:
            self._syncing = True
            try:
                self.slider.set(int(self.review.frame))
            finally:
                self._syncing = False
        self._redraw_review()
        self._refresh_points()
        self._refresh_results()
        self._redraw_plan()
        self._sync_space_note()

    def on_nudge(self, delta: int) -> None:
        if self.review is None:
            return
        self._position_last_button()
        self.review.nudge(delta)
        self._after_review_change()

    # -- playback (step 4c): slow-motion replay of the loaded clip -------------
    def on_play_toggle(self) -> None:
        """Start / pause 0.25\u00d7 playback.  One button, one state, no second control to
        disagree with.  The scheduler emits frame indices on ``root.after``; each lands in
        ``_replay_frame`` -> ``on_slider``, the SAME path the frame slider uses, so the
        overlay, measurement and plan view follow playback exactly as they follow a drag."""
        if self.review is None:
            self.log("no run to replay")
            return
        rp = self.replay
        if rp is None:
            self.log("replay not available for this run")
            return
        if rp.playing:
            rp.pause()
        else:
            start_frame = 0
            if self.review and hasattr(self.review, "traj") and self.review.traj:
                pts = getattr(self.review.traj, "points", [])
                for pt in pts:
                    if pt.get("frame") is not None:
                        start_frame = int(pt["frame"])
                        break
            rp.on_frame = self._replay_frame
            rp.on_finish = self._replay_finish
            rp.start(from_frame=start_frame)
        self._sync_play_btn()

    def _replay_frame(self, frame: int) -> None:
        """Advance one frame — the same call the slider's command makes on a manual drag."""
        self.on_slider(str(frame))

    def _replay_finish(self) -> None:
        """Playback reached the last frame; the button flips back to Play."""
        self._sync_play_btn()

    def _sync_play_btn(self) -> None:
        if not hasattr(self, "play_btn"):
            return
        playing = self.replay is not None and self.replay.playing
        self.play_btn.configure(text="\u23f8 Pause" if playing else "\u25b6 Play 0.25\u00d7")

    def _stop_replay(self) -> None:
        """Halt playback when the clip or the run changes (a new run is a new timeline)."""
        if getattr(self, "replay", None) is not None:
            self.replay.pause()
        self._sync_play_btn()

    # -- Results-pane Replay / Accept (step 4b) ------------------------------
    def on_replay_from_results(self) -> None:
        """Replay from the Results pane: jump to Review and start 0.25\u00d7 playback.

        A thin second entry point into 4c's player — the playback loop itself lives in
        ``on_play_toggle`` and is not duplicated here.  Same guard the rest of Review uses:
        no run means nothing to replay, logged and returned.
        """
        if self.review is None:
            self.log("no run to replay")
            return
        self.nb.select(self.tab_scoring)
        self.on_play_toggle()

    def on_accept(self) -> None:
        """Capture the current measurement into a pending-accept state.

        The distance is ``ReviewState.measurement()`` — the operator's rule (PLAN \u00a716): the
        final accepted detection, assumed on the plane.  ``display`` / ``total_inches`` + clip +
        timestamp are parked in ``self.pending_accept``.  The persistence (dog name + the score
        ledger) is step 5a's job and is deliberately NOT half-built here: 5a's design names
        ``src/dog_diving/ledger.py`` + a ``data/dog_names.json`` names list, and the CSV-vs-.xlsx
        and ledger-location choices are still open.
        """
        if self.review is None:
            self.log("no run to accept")
            return
        meas = self.review.measurement()
        self.pending_accept = {
            "clip": str(self.clip) if self.clip is not None else None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "display": meas.get("display"),
            "total_inches": meas.get("total_inches"),
            "measurement": meas,
        }
        label = f"{self.pending_accept['display']} @ {self.pending_accept['clip']}"
        if hasattr(self, "accept_label"):
            self.accept_label.configure(text=f"pending: {label}")
        self.log(f"accept \u2192 5a (persist pending): {label}")

    # -- Results-pane Save-to-ledger (step 5a) -------------------------------
    def on_save_ledger(self) -> None:
        """Persist the accepted score (with a dog name) to the step-5a CSV ledger.

        Reads ``pending_accept`` when it is still live; if a new run has cleared it, the
        measurement is re-captured directly from ``ReviewState.measurement()`` so the Save
        button is self-sufficient (Accept is a convenience, not a precondition).  An empty
        dog name is refused rather than silently recording an unnamed score.
        """
        if self.review is None:
            self.log("no run to save")
            return
        name = (self.dog_name_var.get() if hasattr(self, "dog_name_var") else "").strip()
        if not name:
            self.log("enter a dog name to save")
            return
        pending = self.pending_accept
        if pending is None:
            meas = self.review.measurement()
            pending = {
                "clip": str(self.clip) if self.clip is not None else None,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "display": meas.get("display"),
                "total_inches": meas.get("total_inches"),
                "measurement": meas,
            }
        row = ledger_mod.ledger_row(name, pending)
        try:
            ledger_mod.append_ledger_row(self.ledger_path, row)
        except Exception as exc:  # noqa: BLE001
            self.log(f"ledger write failed: {type(exc).__name__}: {exc}")
            return
        self.dog_names = ledger_mod.remember_dog_name(self.dog_names_path, name)
        if hasattr(self, "dog_name_box"):
            self.dog_name_box.configure(values=list(self.dog_names))
        if hasattr(self, "save_label"):
            self.save_label.configure(text=f"saved: {row['display']} ({name})")
        self.log(f"saved \u2192 ledger: {name} @ {row['display']}")
        
    def on_dog_name_change(self, _event=None) -> None:
        """Auto-calculate and set the next jump number when a dog is selected/typed."""
        dog_name = (self.dog_name_var.get() if hasattr(self, "dog_name_var") else "").strip()
        if dog_name and hasattr(self, "jump_num_var"):
            try:
                if hasattr(ledger_mod, "get_next_jump_number"):
                    next_jump = ledger_mod.get_next_jump_number(self.excel_ledger_path, dog_name)
                    self.jump_num_var.set(next_jump)
            except Exception:
                pass

    def on_open_excel(self) -> None:
        """Open the score ledger Excel spreadsheet with the OS default application."""
        path = Path(getattr(self, "excel_ledger_path", Path("data/score_ledger.xlsx")))
        try:
            if path.exists():
                if sys.platform == "win32":
                    try:
                        os.startfile(str(path))
                    except Exception:
                        import subprocess
                        subprocess.Popen(["explorer.exe", str(path)], shell=False)
                else:
                    import subprocess
                    opener = "xdg-open" if sys.platform.startswith("linux") else "open"
                    subprocess.Popen([opener, str(path)], shell=False)
            else:
                self.log(f"Excel ledger not yet created: {path}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"could not open Excel file: {exc}")
            
    def on_open_ledger(self) -> None:
        """Open the score ledger CSV with the OS default."""
        path = Path(self.ledger_path)
        try:
            if path.exists():
                if sys.platform == "win32":
                    try:
                        os.startfile(str(path))
                    except Exception:
                        import subprocess
                        subprocess.Popen(["explorer.exe", str(path)], shell=False)
                else:
                    import subprocess
                    opener = "xdg-open" if sys.platform.startswith("linux") else "open"
                    subprocess.Popen([opener, str(path)], shell=False)
            else:
                self.log(f"ledger not yet written: {path}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"could not open ledger: {type(exc).__name__}: {exc}")

    # -- the scoring-method switch (2026-11-01) ------------------------------
    def on_trajectory_space(self, space: str | None = None) -> str:
        """Switch Review between the **trajectory arc** (2-D) and the **trajectory plane** (3-D).

        One control for three things that must move together: the curve drawn on the canvas, the
        number in the readout/Results, and the ``arc`` handed to every export.  They all read
        ``ReviewState.space``, so a switch cannot leave one of them behind.

        Returns the space actually in force — validated by ``ReviewState.set_space`` rather than
        trusted from the widget, because a stale or hand-set ``StringVar`` would otherwise silently
        select a method that does not exist.
        """
        want = str(space if space is not None else
                   (self.space_var.get() if hasattr(self, "space_var") else "arc"))
        if self.review is None:
            # Before a run there is nothing to score; remember the choice so the first run obeys it.
            if hasattr(self, "space_var"):
                self.space_var.set(want if want in measure_mod.SPACES else measure_mod.SPACE_ARC)
            self._sync_space_note()
            return str(self.space_var.get()) if hasattr(self, "space_var") else want

        got = self.review.set_space(want)
        if hasattr(self, "space_var"):
            self.space_var.set(got)
        label = ("trajectory plane (3-D)" if got == measure_mod.SPACE_PLANE
                 else "trajectory arc (2-D)")
        meas = self.review.measurement()
        if meas.get("total_inches") is None:
            why = (meas.get("warnings") or ["no number"])[0]
            self.log(f"scoring method: {label} — no distance: {why}")
        else:
            old = getattr(self, "_last_space_number", None)
            note = ""
            if old is not None and got != getattr(self, "_last_space", got):
                note = f" (the other method gave {old})"
            self.log(f"scoring method: {label} — {meas.get('display')}{note}")
            self._last_space_number = meas.get("display")
        self._last_space = got
        self._sync_space_note()
        self._after_review_change()
        return got

    def _sync_space_note(self) -> None:
        """The one-line explanation next to the radio buttons, including why there is no number."""
        note = getattr(self, "space_note", None)
        if note is None:
            return
        space = (str(self.space_var.get()) if hasattr(self, "space_var")
                 else measure_mod.SPACE_ARC)
        try:
            if space == measure_mod.SPACE_PLANE:
                if self.review is None:
                    text = ("fits one vertical flight plane in world feet and scores where Z(t) "
                            "meets the water — needs a plane calibration and a run")
                else:
                    fit = self.review.plane_fit()
                    if fit.get("status") == "ok":
                        rms = fit.get("rms_ft")
                        text = ("world arc; entry where Z(t) = water"
                                + ("" if rms is None else f" (plane RMS {float(rms):.2f} ft)")
                                + " — cross-check, see the notes")
                    else:
                        text = f"not available: {fit.get('status')} — {fit.get('detail', '')}"[:140]
            else:
                text = ""
        except Exception as exc:                                    # noqa: BLE001
            text = f"(method note unavailable: {exc})"
        note.configure(text=text)

    def on_slider(self, value) -> None:
        # tk.Scale.set() fires this callback too, so a programmatic sync would
        # otherwise recurse through _after_review_change -> slider.set -> here.
        if self.review is None or getattr(self, "_syncing", False):
            return
        target_frame = int(float(value))
        self._pending_slider_frame = target_frame
        job = getattr(self, "_slider_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
        self._slider_job = self.root.after(16, self._flush_slider)

    def _flush_slider(self) -> None:
        self._slider_job = None
        if self.review is None:
            return
        self._position_last_button()
        frame = getattr(self, "_pending_slider_frame", None)
        if frame is None or frame == self.review.frame:
            return
        self.review.choose(frame, "manual")
        self._after_review_change(redraw=True)


    # -- the entry frame (what the distance is measured at) -------------------
    def on_set_entry(self) -> None:
        """Pin the entry point to the current frame — the operator's 2D->3D choice.

        The frame is snapped to the nearest KEPT detection, so the number always comes from a real
        point; the arc and the drawn trajectory stop there.
        """
        if self.review is None:
            return
        self._position_last_button()
        asked = self.review.frame
        if asked is None:
            self.log("no frame selected")
            return
        got = self.review.set_entry_frame(int(asked))
        if hasattr(self, "entry_live_var"):
            self.entry_live_var.set(False)
        self.review.entry_live = False
        if got is None:
            self.log("no accepted detection to use as the entry point")
        else:
            self.log(f"entry frame {got}"
                     + ("" if got == int(asked) else f" (nearest detection to frame {asked})")
                     + " — the distance is measured at this point")
        self._after_review_change()

    def on_clear_entry(self) -> None:
        """Back to the PLAN §16.2 rule: the final accepted detection decides the point.

        The manual (dragged) point is cleared as well as the entry frame — "Auto entry" has to mean
        automatic, and a leftover manual point would keep overriding the rule invisibly.
        """
        if self.review is None:
            return
        self._position_last_button()
        had_manual = self.review.manual_point is not None
        self.review.set_entry_frame(None)
        self.review.manual_point = None
        self.review.entry_live = False
        self._set_entry_mode(False)
        if hasattr(self, "entry_live_var"):
            self.entry_live_var.set(False)
        self.log("entry frame cleared — measuring the final accepted detection again"
                 + (" (the dragged tailset point was dropped too)" if had_manual else ""))
        self._after_review_change()

    def on_entry_live(self) -> None:
        """Tie the measured point to the frame slider, so stepping frames shows the 3-D result."""
        if self.review is None:
            return
        self._position_last_button()
        if not hasattr(self, "entry_live_var"):
            return
        self.review.entry_live = bool(self.entry_live_var.get())
        if self.review.entry_live:
            self.review.entry_frame = None
            self.log("entry follows the slider — step frames and watch the distance move")
        else:
            got = self.review.set_entry_frame(self.review.frame)
            self.log(f"entry pinned at frame {got}")
        self._after_review_change()

    def on_toggle_marquee(self) -> None:
        """Arm/disarm the group-deselect band (a mode: a click already toggles one point)."""
        self.marquee_mode = not getattr(self, "marquee_mode", False)
        if hasattr(self, "marquee_btn"):
            self.marquee_btn.configure(
            text="Deselect points (ARMED — drag a box)" if self.marquee_mode else "Deselect points")
        self.log("drag a box over the points to take out of the trajectory"
                 if self.marquee_mode else "group deselect off")

    def on_toggle_correct(self) -> None:
        """Arm/disarm *Correct Entry*: drag the tailset X onto the real contact point."""
        if self.review is None:
            self.log("run the clip first — there is no trajectory to correct yet")
            return
        self._set_entry_mode(not self.correct_entry_mode)

    def _set_entry_mode(self, on: bool) -> None:
        """Enter/leave the drag mode.  One place, so the button, the cursor and the flag agree."""
        self.correct_entry_mode = bool(on)
        if not on:
            self._entry_drag = None
            self.entry_cursor = None
        self.correct_btn.configure(
            text="Correct Entry (ARMED — drag the X)" if on else "Correct Entry")
        try:
            self.review_canvas.configure(cursor="crosshair" if on else "")
        except Exception:                                            # noqa: BLE001
            pass
        if self.review is not None:
            self.review_view.redraw_overlay()
        self.log("drag the X onto the tailset — the trajectory is cut where you drop it" if on
                 else "entry correction off — the measurement is unchanged")

    @property
    def correct_point_mode(self) -> bool:
        """Back-compat read of :attr:`correct_entry_mode` (the button read "Correct point")."""
        return bool(getattr(self, "correct_entry_mode", False))

    def on_opacity(self, _value=None) -> None:
        """Opacity slider moved: repaint the vector overlay.  The photo is untouched."""
        if self.review is not None:
            self.review_view.redraw_overlay()

    def on_review_motion(self, event) -> None:
        """Pointer over the canvas: while armed, the dot preview follows it and the X goes hot."""
        if self.review is None or not self.correct_entry_mode:
            return
        self.entry_cursor = self.review_view.to_image(event.x, event.y)
        self.review_view.redraw_overlay()

    def on_review_leave(self, _event=None) -> None:
        if self.entry_cursor is None:
            return
        self.entry_cursor = None
        if self.review is not None:
            self.review_view.redraw_overlay()

    def _toggle_frame(self, frame: int) -> bool:
        """Include/exclude one detection, then repaint.  Shared by the canvas and the point list."""
        assert self.review is not None
        now_out = self.review.toggle_point(int(frame))
        arc = self.review.arc()
        rms = arc.get("rms_px")
        self.log(f"frame {int(frame)}: {'EXCLUDED from' if now_out else 'back in'} the trajectory — "
                 f"{arc['n']} point(s) kept, "
                 + (f"arc rms {float(rms):.1f} px" if rms is not None
                    else "too few points for an arc"))
        self._after_review_change()
        return now_out

    def on_review_click(self, event) -> None:
        if self.review is None:
            return
        self._position_last_button()
        x, y = self.review_view.to_image(event.x, event.y)
        if getattr(self, "marquee_mode", False):
            # Arm the band.  The rectangle is drawn on the canvas; the points it covers are decided
            # on release, in IMAGE space, so zoom and pan cannot change which points were picked.
            self._band0 = (x, y)
            self._band1 = (x, y)
            self.review_canvas.delete("band")
            self._draw_band()
            return
        if self.correct_entry_mode:
            # Take hold of the mark: it follows the press and the drag, and the release commits
            # (see _finish_entry_drag), so a stray press can be dragged back off the tailset.
            self._entry_drag = (x, y)
            self.review.manual_point = (x, y)
            self.review_view.redraw_overlay()
            return

        # Otherwise: click a detection to take it in or out of the trajectory.  Without a mode to arm,
        # the click has to be forgiving — the grab radius is ~12 *screen* px, so it behaves the same at
        # every zoom instead of demanding a pixel-perfect hit on a 3 px dot.
        hit = self.review.nearest_point(x, y)
        if hit is None:
            self.log("no accepted detections to toggle")
            return
        reach = max(6.0, 12.0 / max(0.2, float(self.review_view.zoom or 1.0)))
        if hit[0] > reach:
            self.log(f"no trajectory point within {reach:.0f} px of the click (nearest "
                     f"{hit[0]:.0f} px) — nothing toggled")
            return
        self._toggle_frame(int(hit[1]["frame"]))

    # -- group deselect: a band, then the points it covers --------------------
    def _draw_band(self) -> None:
        c = self.review_canvas
        c.delete("band")
        if getattr(self, "_band0", None) is None or getattr(self, "_band1", None) is None:
            return
        z = float(self.review_view.zoom or 1.0)
        (x0, y0), (x1, y1) = self._band0, self._band1
        c.create_rectangle(x0 * z, y0 * z, x1 * z, y1 * z,
                           outline="#ffe14d", dash=(4, 3), width=2, tags="band")

    def on_review_drag(self, event) -> None:
        if self.review is None:
            return
        self._position_last_button()
        if self._entry_drag is not None:
            # Dragging the tailset: move it with the pointer (the X is a dot while it travels).
            x, y = self.review_view.to_image(event.x, event.y)
            self._entry_drag = (x, y)
            self.entry_cursor = (x, y)
            self.review.manual_point = (x, y)
            self.review_view.redraw_overlay()
            return
        if getattr(self, "_band0", None) is None:
            return
        self._band1 = self.review_view.to_image(event.x, event.y)
        self._draw_band()

    def on_review_release(self, event) -> None:
        """Commit the dragged tailset, or take every detection inside the band out of the trajectory."""
        if self.review is None:
            return
        self._position_last_button()
        if self._entry_drag is not None:
            self._finish_entry_drag(event)
            return
        if getattr(self, "_band0", None) is None:
            return
        x0, y0 = self._band0
        x1, y1 = self.review_view.to_image(event.x, event.y)
        self._band0 = self._band1 = None
        self.review_canvas.delete("band")
        lo_x, hi_x = sorted((x0, x1))
        lo_y, hi_y = sorted((y0, y1))
        if abs(hi_x - lo_x) < 2.0 and abs(hi_y - lo_y) < 2.0:
            return                                  # a click, not a band: nothing to do
        pts = list(getattr(self.review.traj, "points", None) or [])
        inside = [int(p["frame"]) for p in pts
                  if lo_x <= float(p["x"]) <= hi_x and lo_y <= float(p["y"]) <= hi_y]
        if not inside:
            self.log("no detections inside the box")
            return
        # Group toggle: if every point in the box is already out, the box puts them back — otherwise
        # a second sweep over the same area could only ever add exclusions, with no way back.
        if all(f in self.review.excluded for f in inside):
            self.review.excluded.difference_update(inside)
            verb = "back into"
        else:
            self.review.excluded.update(inside)
            verb = "out of"
        self.log(f"{len(inside)} of {len(pts)} point(s) {verb} the trajectory")
        self._after_review_change()

    def _finish_entry_drag(self, event) -> None:
        """Commit a dragged tailset: the point, and the frame the trajectory is cut at.

        Operator order (2026-10-21): *"override the trajectory and X marker to place the location of
        the tailset"* — so the drop point becomes the measured one AND the trajectory stops at the
        detection nearest it, instead of the two disagreeing about where the dog entered.
        """
        s = self.review
        x, y = self.review_view.to_image(event.x, event.y)
        self._entry_drag = None
        self.entry_cursor = (x, y)
        s.manual_point = (x, y)
        hit = s.nearest_point(x, y)
        cut = None if hit is None else s.set_entry_frame(int(hit[1]["frame"]))
        self._set_entry_mode(False)
        self.log(f"tailset placed at ({x:.1f}, {y:.1f}) px"
                 + (f" — the trajectory and the arc stop at frame {cut}" if cut is not None
                    else " — no detection near it, so the trajectory is unchanged"))
        self._after_review_change()

    # -- the point list (same excluded set as the canvas) ---------------------
    def _refresh_points(self) -> None:
        tree = getattr(self, "pts_tree", None)
        if tree is None:
            return
        rows = self.review.point_rows() if self.review is not None else []
        tree.delete(*tree.get_children())
        for r in rows:
            conf = r.get("kp_conf")
            tree.insert("", "end", iid=str(r["frame"]), values=(
                "— EXCLUDED —" if not r["included"] else "include",
                r["frame"], f"{r['x']:.1f}", f"{r['y']:.1f}",
                "—" if conf is None else f"{float(conf):.2f}",
            ), tags=() if r["included"] else ("out",))
        n_out = len(self.review.excluded) if self.review is not None else 0
        if hasattr(self, "pts_note"):
            # Say which points the ARC uses, not just how many are included (order 2026-10-28): the
            # fit takes the last 20 of the included points, so "55 of 55 included" alone reads as if
            # all 55 were fitted.
            self.pts_note.configure(text=(
                f"{len(rows) - n_out} of {len(rows)} point(s) included"
                + (f"   ·   {n_out} deselected" if n_out else "")
                + f"   ·   arc fits the last {int(getattr(trajectory_mod, 'LAST_N_POINTS', 20))}"))
        # keep the row under the frame slider visible, so the list and the picture agree
        if self.review is not None and self.review.frame is not None:
            iid = str(int(self.review.frame))
            if tree.exists(iid):
                tree.see(iid)

    def on_point_click(self, event) -> str | None:
        """A click on the ``kept`` cell toggles that detection; elsewhere it just selects the row."""
        if self.review is None:
            return None
        col = self.pts_tree.identify_column(event.x)
        iid = self.pts_tree.identify_row(event.y)
        if not iid or col != "#1":
            return None
        self._toggle_frame(int(iid))
        return "break"

    def on_point_space(self, _event=None) -> str:
        if self.review is None:
            return
        return "break"
        frames = [int(i) for i in self.pts_tree.selection()]
        if not frames:
            self.log("select one or more points first (Space toggles the selection)")
            return "break"
        for f in frames:
            self.review.toggle_point(f)
        # one repaint for the whole batch, not one per row
        arc = self.review.arc()
        self.log(f"{len(frames)} point(s) toggled — {arc['n']} kept")
        self._after_review_change()
        return "break"

    def on_point_goto(self, event) -> None:
        if self.review is None:
            return
        self._position_last_button()
        iid = self.pts_tree.identify_row(event.y)
        if not iid:
            return
        self.review.choose(int(iid), "point-list")
        self._after_review_change()

    def on_exclude_selected(self) -> None:
        if self.review is None:
            return
        self._position_last_button()
        frames = [int(i) for i in self.pts_tree.selection()]
        if not frames:
            self.log("select points in the list first, then Exclude selected")
            return
        self.review.excluded.update(frames)
        self.log(f"{len(frames)} point(s) excluded from the trajectory")
        self._after_review_change()

    def on_include_all(self) -> None:
        if self.review is None:
            return
        self._position_last_button()
        n = len(self.review.excluded)
        self.review.include_all()
        self.log(f"all points re-included ({n} restored)")
        self._after_review_change()

    def _after_review_change(self, redraw: bool = True) -> None:
        if self.review is not None:
            meas = self.review.measurement()
            dist = meas.get("distance_ft") or meas.get("distance")
            has_score = (dist is not None and str(dist).lower() != "nan" and "no run" not in str(self.readout.cget("text")).lower())
            if hasattr(self, "accept_btn"):
                self.accept_btn.configure(state="normal" if has_score else "disabled")
        else:
            if hasattr(self, "accept_btn"):
                self.accept_btn.configure(state="disabled")
        if self.review is None:
            return
        self._position_last_button()
        if self.review.frame is not None and not self.correct_point_mode:
            self._syncing = True
            try:
                self.slider.set(int(self.review.frame))
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._syncing = False
        self._redraw_review() if redraw else None
        self._refresh_points()
        self._refresh_results()

    # -- the Review overlay: opacity, zoom-dependent stroke, the entry marker --
    def _opacity(self) -> float:
        """The element opacity as a 0..1 factor, from the slider under the point table."""
        try:
            pct = float(self.entry_opacity.get())
        except Exception:                                            # noqa: BLE001
            pct = OPACITY_DEFAULT_PCT
        return max(0.0, min(1.0, pct / 100.0))

    def _grid_opacity(self) -> float:
        """The GRID's opacity as a 0..1 factor, from its own slider (order 2026-10-28).

        Independent of :meth:`_opacity`, which now governs only the trajectory, the points and the
        entry mark.  The grid is the element that covers the whole pool; the elements are the ones
        that sit on the dog.
        """
        try:
            pct = float(self.grid_opacity.get())
        except Exception:                                            # noqa: BLE001
            pct = GRID_OPACITY_DEFAULT_PCT
        return max(0.0, min(1.0, pct / 100.0))

    def review_plane_on(self) -> bool:
        """Is the plane/grid overlay switched on?  HEADLESS-SAFE: absent var reads as OFF.

        The switch starts OFF (order 2026-11-11), which is why the fallback is ``False`` and not
        ``True``: a Review canvas built without the checkbox must not draw a lattice the operator
        never asked for.
        """
        var = getattr(self, "review_plane_var", None)
        try:
            return bool(var.get()) if var is not None else False
        except Exception:                                            # noqa: BLE001
            return False

    def on_review_plane_toggle(self) -> None:
        """Plane/grid switch moved: repaint the vector overlay.  Nothing else in the pane changes.

        Only the lattice is gated on this — the trajectory, the accepted detections and the final
        detection mark are drawn whatever the switch says, so hiding the plane never hides the jump.
        """
        on = self.review_plane_on()
        if self.review is not None:
            self.review_view.redraw_overlay()
        self.log(f"plane/grid overlay {'shown' if on else 'hidden'}")

    def _bg_at(self, at) -> tuple[int, int, int]:
        """The frame's own RGB under an image point — the backdrop the alpha blend is computed over."""
        src = getattr(self.review_view, "_src", None)
        if src is None or at is None:
            return (128, 128, 128)
        h, w = int(src.shape[0]), int(src.shape[1])
        x = int(min(max(0, round(float(at[0]))), w - 1))
        y = int(min(max(0, round(float(at[1]))), h - 1))
        r, g, b = src[y, x][:3]
        return int(r), int(g), int(b)

    def _blend(self, colour: str, at=None, alpha: float | None = None) -> str:
        """``colour`` at the element opacity over the frame pixel at ``at``.

        Tk canvas items have no alpha, so transparency is applied as the same arithmetic an alpha
        blend is: ``ink*a + backdrop*(1-a)``.  Sampling the frame under each segment (rather than
        against one flat grey) is what makes 10 % read as *see-through* on water and on deck alike.
        """
        a = self._opacity() if alpha is None else max(0.0, min(1.0, float(alpha)))
        if a >= 0.999:
            return colour
        ir, ig, ib = _hex_rgb(colour)
        br, bg, bb = self._bg_at(at)

        def mix(c: int, d: int) -> int:
            return max(0, min(255, int(round(a * c + (1.0 - a) * d))))

        return f"#{mix(ir, br):02x}{mix(ig, bg):02x}{mix(ib, bb):02x}"

    @staticmethod
    def _review_stroke(k: float) -> tuple[int, tuple[int, int] | None, float]:
        """``(line width, dash, dot radius)`` for a zoom factor ``k = zoom / fit``.

        Operator order (2026-10-21): *"make the line style dynamic and dependent on zoom level,
        currently it obstructs the view of important elements."*  At fit the whole 960x600 frame is
        on an 880-px canvas, so the trajectory, the arc and the X all lie over the dog: a 2 px solid
        stroke there is a bar across the subject.  So at fit it is a 1 px dashed hairline; past 1.5x
        it becomes a closed 2 px stroke and past 4x 3 px, because at those zooms the same width covers
        a small part of the picture and hiding it behind dashes would only hurt reading.
        """
        if k < 1.5:
            return 1, (3, 3), 2.0
        if k < 4.0:
            return 2, (5, 2), 2.5
        return 3, None, 3.5

    def _ink_polyline(self, c, pts, P, colour: str, width: int,
                      dash: tuple[int, int] | None, alpha: float) -> None:
        """Draw a polyline on the canvas, blended per segment below full opacity.

        One item at full opacity (cheap); per-segment items when faded, because the backdrop — and
        so the blended colour — changes along the line.
        """
        if len(pts) < 2:
            return
        if alpha >= 0.999:
            flat: list[float] = []
            for p in pts:
                flat.extend(P(p))
            kw: dict[str, Any] = {"fill": colour, "width": width, "tags": "overlay"}
            if dash:
                kw["dash"] = dash
            c.create_line(*flat, **kw)
            return
        for a, b in zip(pts, pts[1:]):
            (x0, y0), (x1, y1) = P(a), P(b)
            mid = (0.5 * (float(a[0]) + float(b[0])), 0.5 * (float(a[1]) + float(b[1])))
            kw = {"fill": self._blend(colour, mid, alpha), "width": width, "tags": "overlay"}
            if dash:
                kw["dash"] = dash
            c.create_line(x0, y0, x1, y1, **kw)

    def _draw_review_overlay(self, view) -> None:
        """Trajectory, points and the tailset mark as CANVAS items at the operator's opacity.

        Two operator orders meet here (2026-10-21): the transparency slider (every item is drawn
        through :meth:`_blend`) and the zoom-dependent line style (:meth:`_review_stroke`).  Both are
        properties of the *overlay*, not of the photo, so the photo is never re-rendered for them.
        """
        c = view.canvas
        c.delete("overlay")
        r = self.review
        if r is None:
            return
        z = float(view.zoom or 1.0)
        fit = max(1e-6, float(getattr(view, "fit_zoom", 1.0) or 1.0))
        k = max(1.0, z / fit)
        line_w, dash, dot_r = self._review_stroke(k)
        alpha = self._opacity()
        armed = bool(self.correct_entry_mode)

        def P(p) -> tuple[float, float]:
            return (float(p[0]) * z, float(p[1]) * z)

        # The lattice has its OWN opacity (order 2026-10-28), so it is drawn outside the elements'
        # gate: element opacity 0 hides the trajectory, the points and the entry mark, and leaves the
        # grid exactly where its own slider put it.
        # It also has its own on/off switch (order 2026-11-11), OFF to start: hidden, the pane keeps
        # the trajectory, the detections and the final mark — the lattice is the only thing it hides.
        if self.review_plane_on() and self._grid_opacity() > 0.0:
            self._draw_review_grid(c, P, self._grid_opacity(), None)

        elem_on = bool(getattr(self, "review_element_var", None).get()) if hasattr(self, "review_element_var") else True
        if elem_on and alpha > 0.0:
            raw_pts = getattr(getattr(r, "traj", None), "points", None) or []
            traj_pts = [
                (float(p["tailset"][0]), float(p["tailset"][1]))
                for p in raw_pts
                if p.get("tailset") is not None
            ]
            if not traj_pts:
                traj_pts = [(float(p["x"]), float(p["y"])) for p in r.draw_points()]
            self._ink_polyline(c, traj_pts, P, "#ff5cff", line_w, dash, alpha)

            # Opposite-camera trajectory overlay: single line from launch point to opposite camera's entry point
            cam_view = self.camera_view_var.get() if hasattr(self, "camera_view_var") else "camera0"
            opp_key = "camera1_entry_px" if cam_view == "camera0" else "camera0_entry_px"
            meas_attr = getattr(r, "measurement", None)
            meas = (meas_attr() if callable(meas_attr) else meas_attr) or {}
            opp_entry = (meas.get(opp_key) if isinstance(meas, dict) else None) or getattr(r, opp_key, None)
            if opp_entry is not None and traj_pts:
                x0, y0 = traj_pts[0]
                x1, y1 = float(opp_entry[0]), float(opp_entry[1])
                # Build a smooth parabolic trajectory from launch point to opposite camera's entry point
                xm = 0.5 * (x0 + x1)
                ym = min(y0, y1) - 0.18 * max(40.0, abs(x1 - x0))
                opp_traj = []
                n_seg = 24
                for i in range(n_seg + 1):
                    t = i / float(n_seg)
                    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * xm + t ** 2 * x1
                    by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * ym + t ** 2 * y1
                    opp_traj.append((bx, by))
                self._ink_polyline(c, opp_traj, P, "#00e5ff", max(2, line_w), (6, 4), alpha)

            arc = r.arc()
            # The fork's parabola first: ``curve`` is what Final_pipeline_w_json.py draws — the
            # pixel-space y = Ax²+Bx+C walked to the bottom edge.  ``predict`` is the older
            # time-domain arc, kept only for trajectories built before this existed.
            fit_coeffs = ((meas.get("fit") or {}).get("coeffs") if isinstance(meas, dict) else None) or {}
            has_yx_parabola = all(k in fit_coeffs for k in ("a", "b", "c")) and len(traj_pts) >= 2
            if has_yx_parabola:
                pa, pb, pc = float(fit_coeffs["a"]), float(fit_coeffs["b"]), float(fit_coeffs["c"])
                x0, x_last = float(traj_pts[0][0]), float(traj_pts[-1][0])
                curve = [
                    (x0 + (x_last - x0) * i / 40.0,
                     pa * (x0 + (x_last - x0) * i / 40.0) ** 2 + pb * (x0 + (x_last - x0) * i / 40.0) + pc)
                    for i in range(41)
                ]
            else:
                curve = [(float(p[0]), float(p[1])) for p in (arc.get("curve") or [])]
                if not curve:
                    coeffs, span = arc.get("coeffs"), arc.get("frame_range")
                    if coeffs and span:
                        curve = [(float(q[0]), float(q[1]))
                                 for q in (trajectory_mod.predict(coeffs, f)
                                           for f in range(int(span[0]), int(span[1]) + 1))]
            entry_px = (
                (meas.get("water_crossing_px") or meas.get("entry_px") or meas.get("crossing_px"))
                if isinstance(meas, dict) else None
            )
            if entry_px is None and isinstance(meas, dict) and meas.get("x_px") is not None and meas.get("y_px") is not None:
                entry_px = (meas["x_px"], meas["y_px"])
            if entry_px is None and hasattr(r, "entry_point"):
                try:
                    ep = r.entry_point()
                    if ep is not None:
                        entry_px = (ep[0], ep[1])
                except Exception:
                    pass
            doc = (self.review.pool_doc if self.review is not None else None) or getattr(self, "pool_calib", None)
            x_ft = meas.get("distance_ft") if isinstance(meas, dict) else None
            plane_p0 = plane_p1 = plane_center = None
            if x_ft is not None and isinstance(doc, dict) and doc.get("homography") is not None:
                try:
                    from dog_diving.pool import homography as pool_h
                    from dog_diving.pool.lens import distort_points
                    H = np.asarray(doc["homography"], dtype=float).reshape(3, 3)
                    width_ft = float((doc.get("plane") or {}).get("width_ft") or plane_mod.DEFAULT_WIDTH_FT)
                    try:
                        lens = pool_calib_mod.lens_from_document(doc)
                    except Exception:
                        lens = None

                    def _proj(wx: float, wy: float) -> tuple[float, float] | None:
                        pt = pool_h.apply_homography(H, np.array([[float(wx), float(wy)]]))[0]
                        if not np.all(np.isfinite(pt)):
                            return None
                        if lens is not None:
                            pt = distort_points(np.asarray([pt], dtype=float), lens)[0]
                        if not np.all(np.isfinite(pt)):
                            return None
                        return float(pt[0]), float(pt[1])

                    plane_p0 = _proj(float(x_ft), 0.0)
                    plane_p1 = _proj(float(x_ft), width_ft)
                    plane_center = _proj(float(x_ft), width_ft / 2.0)
                except Exception:
                    pass
            if plane_center is not None:
                entry_px = plane_center
            if curve and entry_px is not None:
                # Extend from the end of the trajectory curve to the estimated entry position on the centerline
                ex, ey = float(entry_px[0]), float(entry_px[1])
                lx, ly = curve[-1]
                if has_yx_parabola:
                    pa, pb, pc = float(fit_coeffs["a"]), float(fit_coeffs["b"]), float(fit_coeffs["c"])
                    ext_curve = [
                        (lx + (ex - lx) * i / 24.0,
                         pa * (lx + (ex - lx) * i / 24.0) ** 2 + pb * (lx + (ex - lx) * i / 24.0) + pc)
                        for i in range(25)
                    ]
                else:
                    ext_curve = [(lx, ly), (ex, ey)]
                self._ink_polyline(c, ext_curve, P, "#3cf03c", line_w, (6, 4), alpha)
            if entry_px is not None:
                ex, ey = float(entry_px[0]), float(entry_px[1])
                # Draw entry line along the calibrated plane y-axis if calibration is available
                if plane_p0 is not None and plane_p1 is not None:
                    vx0, vy0 = P(plane_p0)
                    vx1, vy1 = P(plane_p1)
                    c.create_line(vx0, vy0, vx1, vy1, fill=self._blend("#00008b", (ex, ey), alpha), width=1, dash=(4, 4), tags=("overlay",))
                else:
                    img_h = int(view._src.shape[0]) if getattr(view, "_src", None) is not None else 720
                    vx0, vy0 = P((ex, 0.0))
                    vx1, vy1 = P((ex, float(img_h)))
                    c.create_line(vx0, vy0, vx1, vy1, fill=self._blend("#00008b", (ex, ey), alpha), width=1, dash=(4, 4), tags=("overlay",))
                cx_m, cy_m = P((ex, ey))
                c.create_oval(cx_m - dot_r, cy_m - dot_r, cx_m + dot_r, cy_m + dot_r, fill="", outline=self._blend("#ff2222", (ex, ey), alpha), width=max(1, line_w - 1), tags=("overlay",))
                self._ink_polyline(c, curve, P, "#3cf03c", max(1, line_w - 1), dash, alpha)
            contact = arc.get("contact")
            if contact:
                cx, cy = P(contact)
                rr = max(3.0, float(dot_r) * 1.4)
                c.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, tags="overlay",
                              width=2, outline=self._blend("#3cf03c", contact, alpha))
            for p in (arc.get("inliers") or []):
                at = (float(p["x"]), float(p["y"]))
                x, y = P(at)
                c.create_oval(x - dot_r, y - dot_r, x + dot_r, y + dot_r,
                              outline=self._blend("#ff5cff", at, alpha),
                              width=1, tags="overlay")
            # Deselected detections stay visible (hollow, struck through): the operator has to be
            # able to find the one they clicked out, which a vanished point would not allow.
            for p in (getattr(r.traj, "points", None) or []):
                if int(p["frame"]) not in r.excluded:
                    continue
                at = (float(p["x"]), float(p["y"]))
                x, y = P(at)
                ink = self._blend("#9aa0a6", at, alpha)
                c.create_oval(x - dot_r, y - dot_r, x + dot_r, y + dot_r,
                              outline=ink, width=1, tags="overlay")
                c.create_line(x - dot_r, y, x + dot_r, y, fill=ink, tags="overlay")

        self._draw_entry_marker(c, P, line_w, dot_r, alpha, armed)
        if armed:
            self._draw_entry_hover(c, P, dot_r)

    def _review_grid(self) -> dict | None:
        """The metric lattice for the Review canvas, cached until the plane document changes.

        Cached because the overlay is re-drawn on every mouse move in *Correct Entry* mode, and the
        lattice is ~55 projected lines: recomputing them per motion event would be pure waste when
        neither the document nor the lens can change mid-drag.
        """
        doc = (self.review.pool_doc if self.review is not None else None) or None
        if not doc or not (doc.get("plane") or {}):
            return None
        block = doc["plane"]
        try:
            length = float(block.get("length_ft") or plane_mod.DEFAULT_LENGTH_FT)
            width = float(block.get("width_ft") or plane_mod.DEFAULT_WIDTH_FT)
        except (TypeError, ValueError):
            return None
        key = (id(doc), round(length, 6), round(width, 6))
        if getattr(self, "_grid_key", None) == key:
            return self._grid_cache
        lens = None
        try:
            lens = pool_calib_mod.lens_from_document(doc)
        except Exception:                                            # noqa: BLE001
            lens = None
        try:
            spec = plane_mod.grid_spec(doc["homography"], length_ft=length, width_ft=width,
                                       lens=lens)
        except Exception:                                            # noqa: BLE001
            spec = None
        self._grid_key, self._grid_cache = key, spec
        return spec

    def _draw_review_grid(self, c, P, alpha: float, fade_y) -> None:
        """The 1-ft lattice as canvas items, at the GRID's own opacity (order 2026-10-28).

        ``alpha`` is :meth:`_grid_opacity`, not the element opacity: the lattice covers the whole
        pool while the trajectory and points sit on the dog, so the two are separate sliders.

        The lattice used to be baked into the photo, which meant the opacity slider could not touch
        it — the one element that covers the most picture was the one element the slider missed.  It
        comes from :func:`PlaneSession`'s own ``grid_spec``, so this canvas lattice and the lattice
        in an exported still are the same lattice.

        ``fade_y`` keeps the earlier rule that the lattice is see-through ABOVE the landing row, so
        the dog on its final frame is not covered by the grid behind it.
        """
        spec = self._review_grid()
        if not spec:
            return
        far = alpha * GRID_FADE_ALPHA

        def seg(a, b, colour: str, width: int, a_here: float) -> None:
            if a_here <= 0.0:
                return
            (x0, y0), (x1, y1) = P(a), P(b)
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 1e5:
                return
            mid = (0.5 * (float(a[0]) + float(b[0])), 0.5 * (float(a[1]) + float(b[1])))
            c.create_line(x0, y0, x1, y1, width=width, tags=("overlay", "grid"),
                          fill=self._blend(colour, mid, a_here))

        fy = None if fade_y is None else float(fade_y)
        for ln in spec["lines"]:
            a, b = ln["a"], ln["b"]
            colour = GRID_MAJOR if ln["major"] else GRID_MINOR
            width = 2 if ln["major"] else 1
            if fy is None or abs(float(b[1]) - float(a[1])) < 1e-6:
                seg(a, b, colour, width, far if (fy is not None and float(a[1]) < fy) else alpha)
                continue
            above_a, above_b = float(a[1]) < fy, float(b[1]) < fy
            if above_a == above_b:
                seg(a, b, colour, width, far if above_a else alpha)
                continue
            t = (fy - float(a[1])) / (float(b[1]) - float(a[1]))
            cross = (float(a[0]) + t * (float(b[0]) - float(a[0])), fy)
            if above_a:
                seg(a, cross, colour, width, far)
                seg(cross, b, colour, width, alpha)
            else:
                seg(a, cross, colour, width, alpha)
                seg(cross, b, colour, width, far)
        for lab in spec["labels"]:
            at = lab["at"]
            here = far if (fy is not None and float(at[1]) < fy) else alpha
            if here <= 0.0:
                continue
            x, y = P(at)
            if max(abs(x), abs(y)) > 1e5:
                continue
            c.create_text(x + 3, y - 6, text=lab["text"], anchor="sw", font=("", 8),
                          tags=("overlay", "grid"), fill=self._blend(GRID_LABEL, at, here))
        datum = spec.get("datum")
        if datum:
            seg(datum["a"], datum["b"], GRID_DATUM, 2, alpha)

    def _entry_point(self) -> tuple[float, float] | None:
        """Where the tailset mark sits now, in image px: the measurement point, else the manual one."""
        r = self.review
        if r is None:
            return None
        m = r.measurement()
        if m.get("x_px") is not None and m.get("y_px") is not None:
            return float(m["x_px"]), float(m["y_px"])
        return r.manual_point

    def _entry_at(self, x: float, y: float) -> bool:
        """Is the pointer within the grab radius of the tailset mark?  Screen px, so zoom-proof."""
        cur = self.entry_cursor
        if cur is None:
            return False
        z = max(1e-6, float(self.review_view.zoom or 1.0))
        return float(np.hypot(float(cur[0]) - x, float(cur[1]) - y)) * z <= ENTRY_GRAB_PX

    def _draw_entry_marker(self, c, P, line_w: int, dot_r: float,
                           alpha: float, armed: bool) -> None:
        """The tailset mark: an **X**, or a small dot once the pointer is on it and dragging.

        The X is the one the exported still draws (``annotate``'s tilted cross, same red), so the
        pane and the artifact no longer show two different marks for one quantity.  ``armed`` keeps
        it findable down to 0 % opacity — an invisible handle cannot be grabbed.
        """
        at = self._entry_point()
        if at is None:
            return
        a = max(alpha, 0.35) if armed else alpha
        if a <= 0.0:
            return
        x, y = P(at)
        ink = self._blend(ENTRY_INK, at, a)
        if armed and (self._entry_drag is not None or self._entry_at(*at)):
            rr = max(2.5, float(dot_r) * 1.15)
            c.create_oval(x - rr, y - rr, x + rr, y + rr, fill=ink, outline=ink, tags="overlay")
            return
        s = float(dot_r)
        c.create_oval(x - s, y - s, x + s, y + s, fill="", outline=self._blend("#ff5cff", at, a), tags="overlay")
        # One caption, carrying both facts the old baked label carried: which frame the entry is on
        # and where on the plane it lands, in feet.
        cut = self.review.cutoff() if self.review is not None else None
        bits: list[str] = []
        if cut is not None:
            bits.append(f"entry f{cut}")
        meas = self.review.measurement() if self.review is not None else {}
        if meas.get("distance_ft") is not None and meas.get("transverse_ft") is not None:
            bits.append(f"({float(meas['distance_ft']):.1f}, {float(meas['transverse_ft']):.1f}) ft")
        if bits:
            c.create_text(x + s + 4, y - s - 2, anchor="sw", fill=self._blend("#ffdede", at, a),
                          font=("", 8), tags="overlay", text="  ".join(bits))

    def _draw_entry_hover(self, c, P, dot_r: float) -> None:
        """A small dashed dot under the pointer while armed: exactly where the X will land."""
        cur = self.entry_cursor
        if cur is None or self._entry_drag is not None:
            return
        x, y = P(cur)
        rr = max(2.0, float(dot_r) * 0.9)
        c.create_oval(x - rr, y - rr, x + rr, y + rr, dash=(2, 2), width=1, tags="overlay",
                      outline=self._blend(ENTRY_INK, cur, max(0.35, self._opacity())))

    def _toggle_confidence_detail(self, _event=None) -> None:
        self._confidence_expanded = not getattr(self, "_confidence_expanded", False)
        self._sync_confidence_badge(getattr(self, "_last_meas", None))

    def _sync_confidence_badge(self, meas: dict | None) -> None:
        self._last_meas = meas
        if not hasattr(self, "confidence_badge"):
            return
        badge = confidence_badge_spec(None if meas is None else meas.get("sigma_in"))
        arrow = " \u25be" if getattr(self, "_confidence_expanded", False) else " \u25b8"
        self.confidence_badge.configure(
            text=f"{badge['text']}{arrow}", fg=badge["fg"], bg=badge["bg"],
        )
        if not hasattr(self, "confidence_detail_frame"):
            return
        if getattr(self, "_confidence_expanded", False):
            self.confidence_detail_label.configure(text=format_sigma_breakdown(meas))
            self.confidence_detail_frame.pack(fill="x", pady=(4, 0))
        else:
            self.confidence_detail_frame.pack_forget()

    def _redraw_review(self) -> None:
        if self.review is None:
            return
        self._position_last_button()
        meas = self.review.measurement()
        # The frame carries the PHOTO only.  Everything the operator can fade or drag — the lattice,
        # the trajectory, the points and the tailset X — is a canvas item now, so the opacity slider
        # and the zoom can reach it (operator order 2026-10-21: the grid did not follow the opacity,
        # and the entry mark was drawn twice: once baked here, once on the canvas).
        vis = annotated_frame(self.review.clip, self.review.frame or 0,
                              traj=None, contact=self.review.contact,
                              calib=self.review.calib, measurement=None,
                              show_grid=False,
                              pool_doc=None, pool_result=None, entry_mark=False,
                              fade_above_y=meas.get("y_px"),
                              arc=None, excluded=())
        self.review_view.show(vis)
        self.readout.configure(text=self.review.readout())
        if hasattr(self, "division_label"):
            self.division_label.configure(text=ledger_mod.score_division(meas.get("total_inches")))
        self._sync_confidence_badge(meas)
        self._redraw_plan()

    # -- Results ------------------------------------------------------------
    def _refresh_results(self) -> None:
        for iid in self.res_tree.get_children():
            self.res_tree.delete(iid)
        if self.review is not None:
            meas = self.review.measurement()
            rows = measurement_rows(meas)
            for k, v in rows:
                self.res_tree.insert("", "end", values=(k, v))
            def _xy(pt: dict) -> tuple[float, float] | None:
                ts = pt.get("tailset")
                if ts is not None and len(ts) >= 2:
                    return float(ts[0]), float(ts[1])
                if pt.get("x") is not None and pt.get("y") is not None:
                    return float(pt["x"]), float(pt["y"])
                return None

            pts_xy = [xy for p in (getattr(self.review.traj, "points", None) or []) if (xy := _xy(p)) is not None]
            if len(pts_xy) >= 2:
                x0, y0 = pts_xy[0]
                x1, y1 = pts_xy[1]
                if abs(x1 - x0) > 1e-6 or abs(y1 - y0) > 1e-6:
                    import math
                    deg = math.degrees(math.atan2(-(y1 - y0), abs(x1 - x0)))
                    self.res_tree.insert("", 0, values=("Takeoff Trajectory", f"{deg:.1f}\u00b0"))
            self.res_warn.delete("1.0", "end")
            for w in (meas.get("warnings") or []):
                self.res_warn.insert("end", f"- {w}\n")
            if not (meas.get("warnings") or []):
                self.res_warn.insert("end", "(no measurement warnings)\n")
        if self.stability is not None:
            self.res_tree.insert("", "end", values=("stability", self.stability.summary()))
        for label, detail, ok in gate_rows(self.calib):
            self.res_tree.insert("", "end", values=(f"gate {label}", detail))
        if self.calib:
            self.res_tree.insert("", "end", values=(
                "calibration RMS", f"{self.calib['fit']['residual_rms_in']:.3f} in"))
        for label, value in pool_rows(self.pool_result, self.pool_calib):
            self.res_tree.insert("", "end", values=(label, value))
        for label, value in ladder_rows(getattr(self, "ladder", None)):
            self.res_tree.insert("", "end", values=(label, value))
        self._redraw_plan()

    # -- the Plan view: the plane flattened to a rectangle (2026-10-21) ------
    def _redraw_plan(self) -> None:
        """The simplest thing that answers 'where on the pool did it land?'.

        The plane is already a metric rectangle, so the plan view needs no perspective trick: map
        ``(X, Y)`` feet straight onto a rectangle with one equal scale on both axes, and put a dot at
        the landing point.  It lives in the Review pane now (2026-10-21) and sizes itself to its
        slot, so it is drawn at whatever the pane actually gives it.
        """
        c = getattr(self, "plan_canvas", None)
        if c is None:
            return
        c.delete("all")
        plane = ((self.pool_calib or {}).get("plane") or {})
        if not plane:
            c.create_text(12, 12, anchor="nw", fill="#c8d0d8", width=280,
                          text="no plane yet — align one in Calibrate")
            if hasattr(self, "plan_note"):
                self.plan_note.configure(text="")
            return

        off = float(plane.get("dock_offset_ft") or 0.0)
        L = float(plane.get("metric_length_ft") or 35.0)
        Wd = float(plane.get("width_ft") or 16.0)
        cw = float(c.winfo_width() if c.winfo_width() > 1 else 360)
        ch = float(c.winfo_height() if c.winfo_height() > 1 else 250)
        margin = 34.0
        scale = min((cw - 2 * margin) / max(L, 1e-6), (ch - 2 * margin) / max(Wd, 1e-6))
        ox, oy = margin, ch - margin                     # X = 0 at the left, Y = 0 at the bottom

        def P(X: float, Y: float):
            return ox + X * scale, oy - Y * scale

        # The quad the operator placed covers [off, off + span], not the whole axis: the axis still
        # runs 0 -> 35 ft because that is the range a distance may be reported over.
        span = float(plane.get("length_ft") or L)
        c.create_rectangle(*P(off, 0), *P(min(L, off + span), Wd), outline="#78d278", width=2)
        step = 5 if L > 12 else 2
        for X in range(0, int(L) + 1, step):
            a, b = P(X, 0), P(X, Wd)
            c.create_line(*a, *b, fill="#3c78ff" if X == 0 else "#3f6b47",
                          width=2 if X == 0 else 1)
            c.create_text(a[0], oy + 10, text=f"{X:g}'", fill="#9fd89f", font=("", 7))
        for Y in range(0, int(Wd) + 1, max(2, step)):
            a, b = P(0, Y), P(L, Y)
            c.create_line(*a, *b, fill="#47664f", width=1)
            c.create_text(ox - 5, a[1], text=f"{Y:g}'", fill="#9fd89f", anchor="e", font=("", 7))
        c.create_text(ox + 2, 10, anchor="nw", fill="#7fb2ff", font=("", 7),
                      text="dock edge (X = 0) \u2192")

        meas = self.review.measurement() if self.review is not None else {}
        X = meas.get("distance_ft")
        Y = float(Wd) / 2.0 if X is not None else None
        if X is None or Y is None:
            c.create_text(ox + 6, oy - 14, anchor="sw", fill="#c8d0d8", width=160,
                          text="no landing point yet")
            if hasattr(self, "plan_note"):
                self.plan_note.configure(text="")
            return
        x, y = P(float(X), float(Y))
        c.create_line(x - 7, y, x + 7, y, fill="#ff4040", width=2)
        c.create_line(x, y - 7, x, y + 7, fill="#ff4040", width=2)
        c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#ff4040", outline="#ffffff")
        c.create_text(x + 8, y - 8, anchor="sw", fill="#ffdede", font=("", 8),
                      text=f"X {float(X):.2f} ft \u00b7 Y {float(Y):.2f} ft")
        if hasattr(self, "plan_note"):
            self.plan_note.configure(
                text=f"{L:g}\u00d7{Wd:g} ft · {scale:.1f} px/ft · {meas.get('display', '')}")

    # -- export -------------------------------------------------------------
    #: Artifacts that must be re-rendered (not copied) when Review has deselections: the pipeline's
    #: own files still describe every detection, and copying them would silently drop the fix.
    REVIEW_EXPORT_KEYS = ("annotated", "still", "result", "report")

    def _review_snapshot(self) -> dict[str, Any] | None:
        """Plain data for a worker thread: what Review currently changed, and the run it edits."""
        if self.review is None or self.outcome is None or self.outcome.run is None:
            return None
        # The 3-D method's numbers are not in the run's artifacts (the run scored the arc method), so
        # an export in that mode must re-render even when nothing was deselected.
        if (not self.review.excluded and self.review.cutoff() is None
                and self.review.space == measure_mod.SPACE_ARC):
            return None
        run = self.outcome.run
        result = run.get("result") or {}
        frame = self.review.frame
        still = (int(frame) if frame is not None
                 else int(getattr(self.review.traj, "last_arc_frame", None) or 0))
        return {
            "clip": Path(run["clip"]), "clip_id": run.get("clip_id"),
            "traj": self.review.traj, "contact": self.review.contact,
            "calib": self.calib, "measurement": self.review.measurement(),
            "arc": self.review.arc(), "excluded": set(self.review.excluded),
            "entry_frame": self.review.cutoff(),
            # which method produced the numbers in this export — a report that cannot say that
            # cannot be reviewed
            "space": self.review.space,
            "still_frame": still, "show_grid": bool(self.grid_var.get()),
            "pool_doc": self.pool_calib if self.pool_result is not None else None,
            "pool_result": self.pool_result,
            "detect": run.get("detect"), "video": run.get("video"),
            "calib_path": (result.get("calibration") or {}).get("path"),
            "detect_config": result.get("config"), "ladder": self.ladder,
            "artifacts": run.get("artifact_names") or {},
            "clip_sha": (result.get("clip") or {}).get("sha256"),
            "clip_name": (result.get("clip") or {}).get("name"),
        }

    def _reviewed_result(self, snap: dict[str, Any]) -> dict:
        """``result.json`` as it stands after the operator's deselections."""
        return report_mod.build_result(
            clip_id=snap["clip_id"], clip_sha=snap["clip_sha"], clip_name=snap["clip_name"],
            video=snap["video"], detect=snap["detect"], traj=snap["traj"], contact=snap["contact"],
            measurement=snap["measurement"], calib=snap["calib"], calib_path=snap["calib_path"],
            detect_config=snap["detect_config"], artifacts=snap["artifacts"],
            still_frame=snap["still_frame"], ladder=snap["ladder"],
            excluded_frames=sorted(snap["excluded"]), arc_after_exclusion=snap["arc"],
            entry_frame=snap.get("entry_frame"),
        )

    def _write_reviewed(self, key: str, dst: Path, snap: dict[str, Any]) -> Path:
        """Render one export with the deselections applied.  Runs in a worker thread."""
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if key == "annotated":
            annotate_mod.write_video(
                snap["clip"], dst, traj=snap["traj"], contact=snap["contact"],
                calib=snap["calib"], measurement=snap["measurement"],
                show_grid=snap["show_grid"], pool_doc=snap["pool_doc"],
                pool_result=snap["pool_result"], arc=snap["arc"],
                excluded=snap["excluded"])
        elif key == "still":
            annotate_mod.write_still(
                snap["clip"], dst, snap["still_frame"], traj=snap["traj"],
                contact=snap["contact"], calib=snap["calib"],
                measurement=snap["measurement"], show_grid=snap["show_grid"],
                pool_doc=snap["pool_doc"], pool_result=snap["pool_result"],
                arc=snap["arc"], excluded=snap["excluded"])
        elif key == "result":
            report_mod.write_result_json(dst, self._reviewed_result(snap))
        elif key == "report":
            report_mod.write_report_txt(dst, self._reviewed_result(snap))
        else:  # pragma: no cover - guarded by the caller
            raise ValueError(f"{key!r} is not a review-aware export")
        return dst

    def on_export(self, key: str, ext: str) -> None:
        from tkinter import filedialog
        if self.outcome is None or self.outcome.run is None:
            self.log("nothing to export yet")
            return
        src = self.outcome.run["artifacts"].get(key)
        if not src or not Path(src).is_file():
            self.log(f"artifact {key!r} is not present on disk")
            return
        dst = filedialog.asksaveasfilename(
            title=f"Export {key}", defaultextension=ext,
            initialfile=Path(src).name)
        if not dst:
            return

        snap = self._review_snapshot()
        if snap is not None and key in self.REVIEW_EXPORT_KEYS:
            # Re-render instead of copying: the pipeline artifact has no idea about the
            # deselections, and a video/JSON that quietly ignored them would re-report the
            # other dog's point as the jump.
            n = len(snap["excluded"])
            self.log(f"exporting {key} with {n} point(s) deselected — rendering…")
            self.status.configure(text=f"rendering {key} with {n} deselected point(s)")

            def work() -> None:
                try:
                    out = self._write_reviewed(key, Path(dst), snap)
                    self.q.put(("log", f"exported {key} (review applied, {n} deselected) -> {out}"))
                except Exception as exc:  # noqa: BLE001
                    self.q.put(("log", f"export failed: {type(exc).__name__}: {exc}"))

            threading.Thread(target=work, daemon=True).start()
            return

        try:
            shutil.copy2(src, dst)
            self.log(f"exported {Path(src).name} -> {dst}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"export failed: {type(exc).__name__}: {exc}")

    def on_open_outdir(self) -> None:
        if self.outcome is None or self.outcome.run is None:
            return
        import subprocess
        d = self.outcome.run["out_dir"]
        try:
            subprocess.Popen(["explorer", str(Path(d))], shell=False)
        except Exception:  # noqa: BLE001
            self.log(f"output directory: {d}")

    # -- worker -> UI pump --------------------------------------------------
    def _drain(self) -> None:
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "progress":
                    self._on_progress(payload)
                elif kind == "outcome":
                    self._on_outcome(payload)
                elif kind == "run_error":
                    self.run_btn.configure(state="normal")
                    self.cancel_btn.configure(state="disabled")
                    self.progress_label.configure(text="failed")
                    self.log(f"run FAILED: {payload}")
                elif kind == "stability":
                    self._show_stability(payload)
                elif kind == "log":
                    self.log(str(payload))
                elif kind == "seed":
                    self._apply_seed(*payload)
                elif kind == "seed_error":
                    self._set_detect_buttons("normal")
                    self.log(f"waterline detection failed: {payload}")
                elif kind == "seed_done":
                    self._set_detect_buttons("normal")
                elif kind == "calib_done":
                    self.btn_calibrate.configure(state="normal")
        except queue.Empty:
            pass
        self.root.after(80, self._drain)
        self._refresh_plane_choices()

    def _show_timings(self, det) -> None:
        """Render the detection substep breakdown into the Process tab.

        ``det`` is the ``DetectResult``; its ``timings`` dict carries wall-clock seconds per
        substep (hash, model load, per-frame decode/CLAHE/inference/extract, cache write).
        Aligned monospace so the operator can read off which stage dominated the run — and
        whether the GPU was actually used.
        """
        t = dict(getattr(det, "timings", None) or {})
        n = int(getattr(det, "n_frames_processed", 0) or 0)

        def _sec(key: str) -> str:
            v = t.get(key)
            if v is None:
                return ""
            try:
                return f"{float(v):8.2f} s"
            except (TypeError, ValueError):
                return f"{v:>8}"

        def _line(label: str, key: str, per_frame: bool = False) -> str:
            cell = _sec(key)
            if not cell:
                return ""
            suffix = (f"   ({float(t[key]) / n * 1000.0:6.1f} ms/frame)"
                      if (per_frame and n) else "")
            return f"  {label:<13}{cell}{suffix}\n"

        if t.get("cache_hit"):
            lines = [
                "cache hit — detection skipped (no inference this run)\n",
                _line("hash", "hash_s"),
                _line("cache lookup", "cache_lookup_s"),
                _line("total", "total_s"),
            ]
        else:
            lines = [
                f"detection substeps — {n} frames\n",
                _line("hash", "hash_s"),
                _line("cache lookup", "cache_lookup_s"),
                _line("model load", "model_load_s"),
                _line("decode", "read_s", per_frame=True),
                _line("CLAHE", "clahe_s", per_frame=True),
                _line("inference", "predict_s", per_frame=True),
                _line("extract", "extract_s", per_frame=True),
                _line("cache write", "cache_write_s"),
                _line("total", "total_s"),
            ]
            fps = t.get("fps")
            if fps is not None:
                try:
                    lines.append(f"  fps           {float(fps):8.1f}\n")
                except (TypeError, ValueError):
                    pass
        cuda = t.get("cuda_available")
        if cuda is not None:
            try:
                lines.append(f"  device        "
                             f"{'CUDA available' if float(cuda) else 'CPU only (no CUDA)'}\n")
            except (TypeError, ValueError):
                pass

        if not hasattr(self, "timing_text"):
            return
        self.timing_text.configure(state="normal")
        self.timing_text.delete("1.0", "end")
        self.timing_text.insert("1.0", "".join(lines))
        self.timing_text.configure(state="disabled")

    def _on_progress(self, p: Progress) -> None:
        self.progress.configure(value=min(1.0, p.fraction))
        self.progress_label.configure(text=p.label() + (f"   [{p.message}]" if p.message else ""))
        if p.stage == "detect" and p.from_cache is not None:
            self.cache_label.configure(
                text="using cached tracks" if p.from_cache else "running inference (cold cache)")

    def _on_outcome(self, outcome: PipelineOutcome) -> None:
        self.run_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        if outcome.error:
            self.log(f"run FAILED: {outcome.error}")
            if outcome.tb:
                # The pane only shows/keeps one line; the crash log gets the whole stack.
                app_logging.write_crash(f"PIPELINE FAILED\n{outcome.tb}")
            self.progress_label.configure(text="failed")
            return
        if outcome.cancelled:
            self.progress_label.configure(text="cancelled")
            self.log("run cancelled — no cache written, so this can never be mistaken "
                     "for a complete run")
            return
        self.progress.configure(value=1.0)
        self.progress_label.configure(text="complete")
        if outcome.detect is not None:
            self.cache_label.configure(
                text=("using cached tracks" if outcome.detect.from_cache
                      else "inference complete"))
            self._show_timings(outcome.detect)
        self._install_review(outcome)
        self.nb.select(self.tab_review)
        self.log("run complete — Review tab populated")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip", type=Path, default=None, help="open this clip at startup")
    ap.add_argument("--no-logging", action="store_true",
                    help="do not write data/logs (crash capture and file logs disabled)")
    args = ap.parse_args(argv)

    # Start durable logging before Tk: anything that fails during window or App
    # construction is then captured by the excepthooks/faulthandler it installs.
    session = None if args.no_logging else app_logging.setup_logging()

    app = None
    try:
        import tkinter as tk
        root = tk.Tk()
        if session is not None:
            app_logging.install_tk_exception_handler(root)
        app = App(root, clip=args.clip)
        LOGGER.info("GUI ready (clip=%s)", args.clip)
        root.mainloop()
    finally:
        if app is not None:
            app.cleanup()
        if session is not None:
            app_logging.shutdown_logging()
    return 0





if __name__ == "__main__":
    raise SystemExit(main())