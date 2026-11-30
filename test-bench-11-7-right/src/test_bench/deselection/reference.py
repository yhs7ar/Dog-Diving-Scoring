"""The three-fit reference protocol (``PLAN-autodeselection.md`` §2).

Exactly three fits per clip, no convergence loop:

``ref0``
    the clip's own accepted points **before** any rejection — (B) reads its arc and its
    frame range, and nothing else does;
``ref1``
    the accepted points **minus** the (A)/(B) rejections — (C) reads this one when it decides
    about a new row;
``ref2``
    the final fit on the baked set (``ref1`` plus the new rows (C) kept) — the fit whose
    coefficients end up in ``trajectory.json``.

A reference is *absent*, never faked: fewer than ``MIN_POINTS`` points, a fit that refuses, or a
degenerate x-span all yield ``None``.  Absence is a rule instruction — without ``ref0`` only the
rules that need no trajectory apply, and (C) keeps nothing, because there is no flight to
justify a keep (§2, §10).

No clip id appears here, and the fit is the *actual scoring fit*
(``dog_diving.trajectory.fit_centerline``, ``traj_centerline_1.0``), so a pixel residual in a
rule means what the scorer's residual means.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .features import Reference, accepted_points, reference_from_points

#: The plan's hard budget: a fourth fit is a convergence loop by another name (§2).
MAX_FITS = 3
#: A fit narrower than this in x is not a flight — the quadratic is extrapolating everywhere.
MIN_X_SPAN_PX = 10.0


def fit_reference(points: Sequence[dict], frame_size: Sequence[int]) -> Reference | None:
    """Fit one reference through ``points``, applying the degeneracy guard."""
    ref = reference_from_points(points, frame_size)
    if ref is None:
        return None
    if (ref.x1 - ref.x0) < MIN_X_SPAN_PX:
        return None
    return ref


@dataclass(frozen=True)
class ThreeFit:
    """``ref0``/``ref1``/``ref2`` for one clip, with what was fitted and what was refused."""

    ref0: Reference | None = None
    ref1: Reference | None = None
    ref2: Reference | None = None
    n_fits: int = 0
    n_rejected: int = 0
    n_kept_new: int = 0
    notes: tuple[str, ...] = ()

    def named(self, name: str) -> Reference | None:
        """``"ref0"``/``"ref1"``/``"ref2"`` — the configs name a fit, they never index one."""
        if name not in ("ref0", "ref1", "ref2"):
            raise KeyError(f"unknown reference {name!r}")
        return getattr(self, name)

    def as_dict(self) -> dict:
        def _r(r: Reference | None) -> dict | None:
            if r is None:
                return None
            return {"rms_px": round(r.rms_px, 3), "x0": round(r.x0, 1), "x1": round(r.x1, 1),
                    "frame0": r.frame0, "frame1": r.frame1, "n_points": r.n_points,
                    "coeffs": {k: round(float(v), 6) for k, v in r.coeffs.items()}}
        return {"n_fits": self.n_fits, "n_rejected": self.n_rejected,
                "n_kept_new": self.n_kept_new, "notes": list(self.notes),
                "ref0": _r(self.ref0), "ref1": _r(self.ref1), "ref2": _r(self.ref2)}


def _point(frame: int, x: float, y: float, kp_conf: float | None = None) -> dict:
    return {"frame": int(frame), "x": float(x), "y": float(y), "kp_conf": kp_conf}


def three_fit(records: Sequence[dict], frame_size: Sequence[int], *,
              rejected_frames: Iterable[int] = (), kept: Iterable[dict] = ()
              ) -> ThreeFit:
    """Build ``ref0``/``ref1``/``ref2`` for one clip (§2).

    ``rejected_frames`` are the frames of old accepted rows that (A)/(B) rejected; ``kept`` are
    the new rows (C) admitted, as ``{frame, x, y, kp_conf}`` points.  Every fit is attempted
    once; the counter makes the three-fit budget checkable in a test rather than a promise.
    """
    acc = accepted_points(records)                       # trajectory's own accepted set
    rej = {int(f) for f in rejected_frames}
    notes: list[str] = []
    n_fits = 0

    ref0 = None
    if acc:
        ref0 = fit_reference(acc, frame_size)
        n_fits += 1
        if ref0 is None:
            notes.append("ref0_absent")

    survivors = [p for p in acc if int(p["frame"]) not in rej]
    ref1 = None
    if survivors:
        ref1 = fit_reference(survivors, frame_size)
        n_fits += 1
        if ref1 is None:
            notes.append("ref1_absent")

    new_pts = [_point(p["frame"], p["x"], p["y"], p.get("kp_conf")) for p in kept]
    baked = sorted([*survivors, *new_pts], key=lambda p: int(p["frame"]))
    ref2 = None
    if baked:
        ref2 = fit_reference(baked, frame_size)
        n_fits += 1
        if ref2 is None:
            notes.append("ref2_absent")

    if n_fits > MAX_FITS:                               # pragma: no cover - structural guard
        raise RuntimeError(f"three-fit budget exceeded: {n_fits} fits")
    return ThreeFit(ref0=ref0, ref1=ref1, ref2=ref2, n_fits=n_fits, n_rejected=len(rej),
                    n_kept_new=len(new_pts), notes=tuple(notes))
