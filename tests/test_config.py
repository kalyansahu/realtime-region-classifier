import tomllib
from pathlib import Path
from typing import Any

import pytest

from region_classifier.config import (
    ConfigError,
    build_config,
    default_config_text,
    load_config,
)
from region_classifier.geometry import Circle, Polygon

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.toml"))


def base() -> dict[str, Any]:
    return tomllib.loads(default_config_text())


def test_default_config_loads() -> None:
    cfg = load_config()
    assert set(cfg.regions) == {"A", "B"}
    assert isinstance(cfg.regions["A"], Circle)
    assert isinstance(cfg.regions["B"], Polygon)
    # classifier defaults derive from the sensor/motion spec
    assert cfg.classifier.max_speed == cfg.motion.max_speed
    assert cfg.classifier.noise_std == pytest.approx(1.25 * cfg.sensor.noise_std)


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_example_configs_load(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.regions
    assert cfg.source == str(path)


def test_examples_exist() -> None:
    assert len(EXAMPLES) >= 2


def test_all_shapes_and_lissajous() -> None:
    data = base()
    data["regions"] = {
        "Depot": {
            "shape": "rectangle",
            "center": [0, 0],
            "width": 20,
            "height": 10,
            "rotation_deg": 30,
        },
        "Hex": {"shape": "regular_polygon", "center": [50, 0], "radius": 10, "sides": 6},
        "Pond": {"shape": "circle", "center": [-50, 0], "radius": 8},
    }
    data["path"] = {
        "type": "lissajous",
        "center": [0, 0],
        "amp_x": 70,
        "amp_y": 30,
        "freq_x": 1,
        "freq_y": 2,
        "phase_deg": 90,
    }
    data["simulation"]["initial_region"] = "Outside"
    cfg = build_config(data)
    assert set(cfg.regions) == {"Depot", "Hex", "Pond"}


def _mutate(path: list[str], value: Any) -> dict[str, Any]:
    data = base()
    node = data
    for key in path[:-1]:
        node = node[key]
    if value is _DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return data


_DELETE = object()


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (["regions", "A", "center"], [10, 0], "overlap"),
        (["regions", "A", "radius"], 200, "overlap"),
        (["regions", "A", "radius"], -1, "radius"),
        (["regions", "A", "radius"], "big", "number"),
        (["regions", "A", "shape"], "blob", "shape must be one of"),
        (["regions", "A", "colour"], "red", "unknown key"),
        (["regions", "B", "vertices"], [[0, 0], [1, 1]], "at least 3"),
        (["regions", "A", "center"], [1, 2, 3], "point"),
        (["regions", "Outside"], {"shape": "circle", "center": [500, 0], "radius": 1}, "reserved"),
        (["regions"], {}, "at least one region"),
        (["path", "type"], "spiral", "waypoints"),
        (["path", "waypoints"], [[0, 0], [1, 1]], "at least 3"),
        (["motion", "mean_speed"], 50.0, "mean_speed"),
        (["motion", "max_acel"], 2.0, "unknown key"),
        (["motion", "stop_duration"], [5.0, 1.0], "stop_duration"),
        (["sensor", "rate_hz"], 0, "rate_hz"),
        (["sensor", "dropout_prob"], 1.5, "dropout_prob"),
        (["classifier", "noise_std"], -0.1, "noise_std"),
        (["simulation", "initial_region"], "C", "initial_region"),
        (["simulation", "time_scale"], 0, "time_scale"),
        (["bogus"], 1, "unknown key"),
    ],
)
def test_invalid_configs_are_rejected(path: list[str], value: Any, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        build_config(_mutate(path, value))


def test_load_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[regions.A\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(bad)


def test_thin_region_warns(caplog: pytest.LogCaptureFixture) -> None:
    data = base()
    data["regions"]["A"] = {"shape": "rectangle", "center": [-40, 0], "width": 40, "height": 1}
    build_config(data)
    assert "thin" in caplog.text
