"""Pluggable scoring-method registry."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from . import contract

MethodFunc = Callable[[Sequence[dict], dict | None, dict[str, Any]], dict[str, Any]]
_registry: dict[str, MethodFunc] = {}


def register(method: str, func: MethodFunc) -> None:
    """Register ``func`` under ``method``."""
    if method not in contract.METHODS:
        raise ValueError(f"method {method!r} is not in {contract.METHODS}")
    if method in _registry:
        raise ValueError(f"method {method!r} is already registered")
    _registry[method] = func


def get(method: str) -> MethodFunc:
    try:
        return _registry[method]
    except KeyError:
        raise KeyError(f"method {method!r} is not registered; available: {list(_registry)}") from None


def list_methods() -> list[str]:
    return sorted(_registry)


def run(method: str, points: Sequence[dict], plane_doc: dict | None,
        config: dict[str, Any]) -> dict[str, Any]:
    """Dispatch to ``method`` and validate its ScoreResult contract."""
    result = get(method)(list(points), plane_doc, dict(config))
    problems = contract.validate(result)
    if problems:
        raise RuntimeError(f"{method} returned an invalid ScoreResult: {problems}")
    return result
