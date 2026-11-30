"""Standardized scoring contract for versioned scoring methods."""
from __future__ import annotations

from typing import Any, Sequence

SCHEMA = "dog_diving.scoring/1"
METHODS = (
    "arc_2d",
    "arc_2d_centerline",
    "traj_centerline_1_1",
    "traj_v2",
    "traj_1_2",
    "traj_time_2d",
    "arc_3d",
    "pc_route",
)
STATUS_OK = "ok"
STATUSES = ("ok", "no_calibration", "few_points", "no_fit", "no_crossing", "error")
REQUIRED_KEYS = (
    "method", "route", "config", "status",
    "entry_px", "entry_frame", "distance_in", "distance_ft",
    "x_px", "y_px", "warnings", "fit",
)
FAILURE_KEYS = ("code", "reason", "action")


def failure_info(code: str, reason: str, action: str) -> dict[str, str]:
    """Structured operator metadata for a non-``ok`` ScoreResult."""
    return {"code": str(code), "reason": str(reason), "action": str(action)}


def new_result(method: str, config: dict[str, Any],
               *, failure: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a blank, schema-valid ScoreResult dict."""
    return {
        "schema": SCHEMA,
        "method": method,
        "route": method,
        "config": dict(config),
        "status": STATUS_OK,
        "entry_px": None,
        "entry_frame": None,
        "distance_in": None,
        "distance_ft": None,
        "x_px": None,
        "y_px": None,
        "warnings": [],
        "fit": {},
        "failure": dict(failure) if failure is not None else None,
    }


def _validate_failure(failure: Any, location: str) -> list[str]:
    if failure is None:
        return []
    if not isinstance(failure, dict):
        return [f"{location} must be a dict"]
    bad = [k for k in FAILURE_KEYS if not isinstance(failure.get(k), str) or not failure.get(k)]
    return [f"{location} missing or invalid string key(s): {bad}"] if bad else []


def validate(result: dict[str, Any]) -> list[str]:
    """Return list of schema problems (empty == valid)."""
    problems: list[str] = []
    if not isinstance(result, dict):
        return ["result is not a dict"]
    for key in REQUIRED_KEYS:
        if key not in result:
            problems.append(f"missing key {key!r}")
    if result.get("method") not in METHODS:
        problems.append(f"method {result.get('method')!r} not in {METHODS}")
    if result.get("status") not in STATUSES:
        problems.append(f"status {result.get('status')!r} not in {STATUSES}")
    ep = result.get("entry_px")
    if ep is not None:
        ok = (isinstance(ep, (list, tuple)) and len(ep) == 2
              and all(isinstance(v, (int, float)) for v in ep))
        if not ok:
            problems.append(f"entry_px {ep!r} is not a [x, y] pair")
    if not isinstance(result.get("warnings"), Sequence) or isinstance(result.get("warnings"), (str, bytes)):
        problems.append("warnings must be a list")
    if not isinstance(result.get("config"), dict):
        problems.append("config must be a dict")
    problems.extend(_validate_failure(result.get("failure"), "failure"))
    fit = result.get("fit")
    if isinstance(fit, dict):
        problems.extend(_validate_failure(fit.get("failure"), "fit.failure"))
    return problems
