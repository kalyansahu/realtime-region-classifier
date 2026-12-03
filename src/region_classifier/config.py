"""Loading and validating the TOML scenario configuration.

Regions, the path, motion, sensor and classifier tuning are all defined in a
TOML file (see ``default.toml`` shipped with the package), so scenarios can be
changed without touching code. Unknown keys are rejected to catch typos.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, TypeVar

from region_classifier.classifier import OUTSIDE, TrackerConfig
from region_classifier.geometry import (
    Circle,
    Point,
    Polygon,
    Shape,
    rectangle,
    regular_polygon,
    shapes_overlap,
)
from region_classifier.motion import MotionConfig, ParametricCurve, closed_spline, lissajous
from region_classifier.sensor import SensorConfig

log = logging.getLogger(__name__)

T = TypeVar("T")


class ConfigError(ValueError):
    """Raised for any invalid or inconsistent configuration."""


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 7
    duration: float = 0.0  # s of simulated time; 0 = run until stopped
    time_scale: float = 1.0  # 2.0 = twice real time
    initial_region: str = OUTSIDE
    score_margin: float = 2.0  # m; samples this close to a boundary are "ambiguous"
    trail_seconds: float = 60.0  # GUI trail length

    def __post_init__(self) -> None:
        if self.duration < 0:
            raise ValueError("simulation.duration must be >= 0")
        if not self.time_scale > 0:
            raise ValueError("simulation.time_scale must be > 0")
        if self.score_margin < 0 or self.trail_seconds <= 0:
            raise ValueError("simulation.score_margin >= 0 and trail_seconds > 0 required")


@dataclass(frozen=True)
class PathConfig:
    curve: ParametricCurve
    description: str
    start_offset: float = 0.0


@dataclass(frozen=True)
class AppConfig:
    regions: Mapping[str, Shape]
    path: PathConfig
    motion: MotionConfig
    sensor: SensorConfig
    classifier: TrackerConfig
    simulation: SimulationConfig
    source: str = "<built-in default>"


# ---------------------------------------------------------------------------
# helpers


def _point(value: Any, where: str) -> Point:
    if (
        not isinstance(value, list | tuple)
        or len(value) != 2
        or not all(isinstance(c, int | float) and not isinstance(c, bool) for c in value)
    ):
        raise ConfigError(f"{where}: expected a point [x, y], got {value!r}")
    return (float(value[0]), float(value[1]))


def _points(value: Any, where: str) -> list[Point]:
    if not isinstance(value, list):
        raise ConfigError(f"{where}: expected a list of [x, y] points")
    return [_point(v, f"{where}[{i}]") for i, v in enumerate(value)]


def _number(table: Mapping[str, Any], key: str, where: str) -> float:
    if key not in table:
        raise ConfigError(f"{where}: missing required key {key!r}")
    v = table[key]
    if not isinstance(v, int | float) or isinstance(v, bool) or not math.isfinite(v):
        raise ConfigError(f"{where}.{key}: expected a number, got {v!r}")
    return float(v)


def _check_keys(table: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = set(table) - allowed
    if extra:
        raise ConfigError(f"{where}: unknown key(s) {sorted(extra)}; allowed: {sorted(allowed)}")


def _dataclass_from(
    cls: type[T], table: Mapping[str, Any], where: str, defaults: Mapping[str, Any] | None = None
) -> T:
    if not isinstance(table, Mapping):
        raise ConfigError(f"[{where}] must be a table")
    fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    _check_keys(table, set(fields), f"[{where}]")
    kwargs: dict[str, Any] = dict(defaults or {})
    for key, value in table.items():
        kwargs[key] = tuple(value) if isinstance(value, list) else value
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"[{where}]: {exc}") from exc


# ---------------------------------------------------------------------------
# sections


_SHAPE_KEYS = {
    "circle": {"center", "radius"},
    "rectangle": {"center", "width", "height", "rotation_deg"},
    "regular_polygon": {"center", "radius", "sides", "rotation_deg"},
    "polygon": {"vertices"},
}


def parse_shape(table: Mapping[str, Any], where: str) -> Shape:
    kind = table.get("shape")
    if kind not in _SHAPE_KEYS:
        raise ConfigError(f"{where}.shape must be one of {sorted(_SHAPE_KEYS)}, got {kind!r}")
    _check_keys(table, _SHAPE_KEYS[kind] | {"shape"}, where)
    try:
        if kind == "circle":
            return Circle(
                _point(table.get("center"), f"{where}.center"), _number(table, "radius", where)
            )
        if kind == "rectangle":
            return rectangle(
                _point(table.get("center"), f"{where}.center"),
                _number(table, "width", where),
                _number(table, "height", where),
                float(table.get("rotation_deg", 0.0)),
            )
        if kind == "regular_polygon":
            sides = table.get("sides")
            if not isinstance(sides, int) or isinstance(sides, bool):
                raise ConfigError(f"{where}.sides: expected an integer")
            return regular_polygon(
                _point(table.get("center"), f"{where}.center"),
                _number(table, "radius", where),
                sides,
                float(table.get("rotation_deg", 0.0)),
            )
        return Polygon(tuple(_points(table.get("vertices"), f"{where}.vertices")))
    except ValueError as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"{where}: {exc}") from exc


def parse_regions(table: Any) -> dict[str, Shape]:
    if not isinstance(table, Mapping) or not table:
        raise ConfigError("[regions] must define at least one region, e.g. [regions.A]")
    regions: dict[str, Shape] = {}
    for name, spec in table.items():
        if name == OUTSIDE:
            raise ConfigError(f"region name {OUTSIDE!r} is reserved")
        if not isinstance(spec, Mapping):
            raise ConfigError(f"[regions.{name}] must be a table")
        regions[name] = parse_shape(spec, f"regions.{name}")
    names = list(regions)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if shapes_overlap(regions[a], regions[b]):
                raise ConfigError(f"regions {a!r} and {b!r} overlap; regions must be disjoint")
    return regions


def parse_path(table: Any) -> PathConfig:
    if not isinstance(table, Mapping):
        raise ConfigError("[path] must be a table")
    kind = table.get("type")
    offset = float(table.get("start_offset", 0.0))
    if kind == "waypoints":
        _check_keys(table, {"type", "waypoints", "start_offset"}, "[path]")
        pts = _points(table.get("waypoints"), "path.waypoints")
        try:
            return PathConfig(closed_spline(pts), f"spline through {len(pts)} waypoints", offset)
        except ValueError as exc:
            raise ConfigError(f"[path]: {exc}") from exc
    if kind == "lissajous":
        keys = {"center", "amp_x", "amp_y", "freq_x", "freq_y", "phase_deg"}
        _check_keys(table, keys | {"type", "start_offset"}, "[path]")
        fx, fy = table.get("freq_x"), table.get("freq_y")
        if not (isinstance(fx, int) and isinstance(fy, int) and fx > 0 and fy > 0):
            raise ConfigError("[path]: freq_x and freq_y must be positive integers")
        ax, ay = _number(table, "amp_x", "[path]"), _number(table, "amp_y", "[path]")
        if ax <= 0 or ay <= 0:
            raise ConfigError("[path]: amp_x and amp_y must be > 0")
        curve = lissajous(
            _point(table.get("center"), "path.center"),
            ax,
            ay,
            freq_x=fx,
            freq_y=fy,
            phase_deg=float(table.get("phase_deg", 90.0)),
        )
        return PathConfig(curve, f"Lissajous {fx}:{fy}", offset)
    raise ConfigError(f"[path].type must be 'waypoints' or 'lissajous', got {kind!r}")


def build_config(data: Mapping[str, Any], source: str = "<dict>") -> AppConfig:
    """Validate a parsed TOML document and build the application config."""
    _check_keys(
        data, {"regions", "path", "motion", "sensor", "classifier", "simulation"}, "top level"
    )
    regions = parse_regions(data.get("regions"))
    path = parse_path(data.get("path"))
    motion = _dataclass_from(MotionConfig, data.get("motion", {}), "motion")
    sensor = _dataclass_from(SensorConfig, data.get("sensor", {}), "sensor")
    simulation = _dataclass_from(SimulationConfig, data.get("simulation", {}), "simulation")
    # Classifier defaults follow the sensor/motion spec, as an engineer would set them.
    classifier = _dataclass_from(
        TrackerConfig,
        data.get("classifier", {}),
        "classifier",
        defaults={
            # The slowly drifting GPS bias barely changes between fixes, so the
            # tracker only needs the sample-to-sample (white) part of the error.
            "noise_std": round(max(1.25 * sensor.noise_std, 0.05), 3),
            "max_speed": motion.max_speed,
            "max_normal_accel": max(motion.max_lateral_accel, motion.max_accel, motion.max_decel)
            * 1.5,
        },
    )
    if simulation.initial_region != OUTSIDE and simulation.initial_region not in regions:
        raise ConfigError(
            f"simulation.initial_region must be {OUTSIDE!r} or one of {sorted(regions)}"
        )
    step = motion.max_speed / sensor.rate_hz
    for name, shape in regions.items():
        if shape.max_inside_depth < step + 2 * classifier.noise_std:
            log.warning(
                "region %s is thin (inradius %.1f m) relative to max travel per fix "
                "(%.1f m) plus noise; classification may be unreliable",
                name,
                shape.max_inside_depth,
                step,
            )
    return AppConfig(regions, path, motion, sensor, classifier, simulation, source)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load a TOML config file, or the packaged default when ``path`` is None."""
    if path is None:
        text = default_config_text()
        source = "<built-in default>"
    else:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"cannot read config {p}: {exc.strerror}") from exc
        source = str(p)
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{source}: invalid TOML: {exc}") from exc
    return build_config(data, source)


def default_config_text() -> str:
    return (resources.files("region_classifier") / "default.toml").read_text(encoding="utf-8")
