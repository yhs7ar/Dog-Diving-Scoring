"""Versioned pipeline configuration loader (``v1``, ``v2``, ``v4``, and ``v5``)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .config import PROJECT_ROOT

CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_PIPELINE_VERSION = "v5"

SCHEMA_V1 = "dog_diving.pipeline_config/1"
SCHEMA_V2 = "dog_diving.pipeline_config/2"
SCHEMA_V4 = "dog_diving.pipeline_config/4"
SCHEMA_V5 = "dog_diving.pipeline_config/5"
SUPPORTED_SCHEMAS = (
    SCHEMA_V1,
    SCHEMA_V2,
    "test_bench.pipeline_config/2",
    SCHEMA_V4,
    "test_bench.pipeline_config/4",
    SCHEMA_V5,
    "test_bench.pipeline_config/5",
)

_VERSION_ALIASES = {
    "1": "v1", "v1": "v1", "pipeline_v1": "v1", SCHEMA_V1: "v1",
    "2": "v2", "v2": "v2", "pipeline_v2": "v2", SCHEMA_V2: "v2",
    "test_bench.pipeline_config/2": "v2",
    "4": "v4", "v4": "v4", "pipeline_v4": "v4", SCHEMA_V4: "v4",
    "test_bench.pipeline_config/4": "v4",
    "5": "v5", "v5": "v5", "pipeline_v5": "v5", SCHEMA_V5: "v5",
    "test_bench.pipeline_config/5": "v5",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable, schema-versioned scoring pipeline configuration (defaults to v5)."""

    config_id: str = "pipeline_v5"
    schema: str = SCHEMA_V5
    version: str = "v5"
    method: str = "traj_1_2"
    selection: str = "poly_t_inliers"
    n_points: int = 20
    takeoff_prior: bool = True
    fail_closed_routing: bool = True
    two_view: str = "prefer_cam0"
    triangulate_y: bool = False
    output_calibration: str = "scale"
    single_view_flags: bool = True
    calibration_target: str = "judge_in"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


V1_DEFAULTS = PipelineConfig(
    config_id="pipeline_v1",
    schema=SCHEMA_V1,
    version="v1",
    method="plane_distance",
    selection="all",
    n_points=20,
    takeoff_prior=False,
    fail_closed_routing=False,
    two_view="camera0_only",
    triangulate_y=False,
    output_calibration="off",
    single_view_flags=False,
    calibration_target="judge_in",
)

V2_DEFAULTS = PipelineConfig(
    config_id="pipeline_v2",
    schema=SCHEMA_V2,
    version="v2",
    method="traj_v2",
    selection="all",
    n_points=20,
    takeoff_prior=True,
    fail_closed_routing=True,
    two_view="prefer_cam0",
    triangulate_y=False,
    output_calibration="scale",
    single_view_flags=True,
    calibration_target="judge_in",
)

V4_DEFAULTS = PipelineConfig(
    config_id="pipeline_v4",
    schema=SCHEMA_V4,
    version="v4",
    method="traj_1_2",
    selection="linear_flight_inliers",
    n_points=20,
    takeoff_prior=True,
    fail_closed_routing=True,
    two_view="prefer_cam0",
    triangulate_y=False,
    output_calibration="scale",
    single_view_flags=True,
    calibration_target="judge_in",
)

V5_DEFAULTS = PipelineConfig()


def canonical_version(spec: str | None) -> str:
    """Resolve ``v1``/``v2``/``v4``/``v5``/schema/alias."""
    if spec is None:
        return DEFAULT_PIPELINE_VERSION
    key = str(spec).strip()
    if key in _VERSION_ALIASES:
        return _VERSION_ALIASES[key]
    raise ValueError(f"unknown pipeline version {spec!r}; expected 'v1', 'v2', 'v4', or 'v5'")


def _defaults_for_version(version: str) -> PipelineConfig:
    if version == "v1":
        return V1_DEFAULTS
    if version == "v2":
        return V2_DEFAULTS
    if version == "v4":
        return V4_DEFAULTS
    return V5_DEFAULTS


def _validate_doc(doc: Mapping[str, Any]) -> str:
    schema = doc.get("schema")
    if schema is not None and schema not in SUPPORTED_SCHEMAS:
        raise ValueError(
            f"unsupported pipeline_config schema {schema!r}; expected one of {SUPPORTED_SCHEMAS}"
        )
    ver_hint = doc.get("version") or schema or doc.get("config_id")
    if ver_hint is not None:
        return canonical_version(str(ver_hint))
    return DEFAULT_PIPELINE_VERSION


def load_pipeline_config(
    spec: str | Path | Mapping[str, Any] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> PipelineConfig:
    """Load a versioned ``PipelineConfig`` from a version string, JSON path, or mapping.

    Resolution order: explicit ``spec`` -> ``DD_PIPELINE_CONFIG`` env ->
    ``DD_PIPELINE_VERSION`` env -> ``DEFAULT_PIPELINE_VERSION`` (``v5``).
    """
    if spec is None:
        env_cfg = os.environ.get("DD_PIPELINE_CONFIG", "").strip()
        env_ver = os.environ.get("DD_PIPELINE_VERSION", "").strip()
        spec = env_cfg or env_ver or DEFAULT_PIPELINE_VERSION

    raw: dict[str, Any] = {}
    if isinstance(spec, Mapping):
        raw = dict(spec)
        ver = _validate_doc(raw)
    else:
        s = str(spec).strip()
        p = Path(s)
        if s in _VERSION_ALIASES and not p.is_file():
            ver = _VERSION_ALIASES[s]
            cfg_file = CONFIGS_DIR / f"pipeline_{ver}.json"
            if cfg_file.is_file():
                raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                ver = _validate_doc(raw)
        elif p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            ver = _validate_doc(raw)
        else:
            raise FileNotFoundError(f"pipeline config not found and not a known version: {spec!r}")

    base = _defaults_for_version(ver).as_dict()
    for k in base:
        if k in raw and raw[k] is not None:
            base[k] = raw[k]
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in base:
                base[k] = v

    base["n_points"] = int(base["n_points"])
    base["takeoff_prior"] = bool(base["takeoff_prior"])
    base["fail_closed_routing"] = bool(base["fail_closed_routing"])
    base["triangulate_y"] = bool(base["triangulate_y"])
    base["single_view_flags"] = bool(base["single_view_flags"])
    return PipelineConfig(**base)
