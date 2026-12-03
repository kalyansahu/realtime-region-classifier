import dataclasses
import itertools
import math
import random
import statistics
from pathlib import Path

import pytest

from region_classifier.config import AppConfig, load_config
from region_classifier.motion import ArcLengthPath, MotionConfig, Mover, closed_spline, lissajous
from region_classifier.sensor import DistanceSensor, GpsReceiver, SensorConfig
from region_classifier.simulation import Simulation


def with_seed(cfg: AppConfig, seed: int) -> AppConfig:
    return dataclasses.replace(cfg, simulation=dataclasses.replace(cfg.simulation, seed=seed))


# --- motion -----------------------------------------------------------------


def test_arc_length_path_of_a_circle() -> None:
    path = ArcLengthPath(
        lissajous((0, 0), 10, 10, freq_x=1, freq_y=1, phase_deg=90)
    )  # a circle of radius 10
    assert path.length == pytest.approx(2 * math.pi * 10, rel=1e-3)
    assert path.curvature(5.0) == pytest.approx(0.1, rel=0.02)
    assert math.dist(path.point(0.0), path.point(path.length)) < 1e-6


def test_closed_spline_passes_through_waypoints() -> None:
    pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    curve = closed_spline(pts)
    for i, p in enumerate(pts):
        assert math.dist(curve(i / len(pts)), p) < 1e-9
    with pytest.raises(ValueError, match="3 waypoints"):
        closed_spline(pts[:2])


def test_motion_has_average_speed_but_is_not_constant() -> None:
    cfg = MotionConfig(mean_speed=6.0, max_speed=14.0)
    path = ArcLengthPath(
        lissajous((0, 0), 200, 120, freq_x=1, freq_y=1, phase_deg=90)
    )  # gentle curvature
    mover = Mover(path, cfg, random.Random(3))
    speeds, prev = [], mover.speed
    for _ in range(6000):  # 10 minutes at 10 Hz
        mover.advance(0.1)
        speeds.append(mover.speed)
        accel = (mover.speed - prev) / 0.1
        assert -cfg.max_decel - 1e-9 <= accel <= cfg.max_accel + 1e-9
        prev = mover.speed
    assert max(speeds) <= cfg.max_speed
    assert statistics.mean(speeds) == pytest.approx(6.0, rel=0.25)
    assert statistics.pstdev(speeds) > 1.0
    assert min(speeds) == 0.0  # it does stop occasionally


def test_motion_config_validation() -> None:
    with pytest.raises(ValueError, match="mean_speed"):
        MotionConfig(mean_speed=20, max_speed=10)
    with pytest.raises(ValueError, match="max_accel"):
        MotionConfig(max_accel=0)


# --- sensor -----------------------------------------------------------------


def test_readers_take_no_arguments_and_track_latest_fix() -> None:
    cfg = load_config()
    sensor = DistanceSensor(cfg.regions)
    get_dist_a = sensor.reader("A")
    assert get_dist_a() is None  # no fix yet
    sensor.update_fix((-40.0, 0.0))  # centre of A
    assert get_dist_a() == pytest.approx(20.0)
    assert get_dist_a.__name__ == "get_dist_a"
    with pytest.raises(KeyError):
        sensor.reader("Z")


def test_gps_error_statistics() -> None:
    cfg = SensorConfig(noise_std=0.5, bias_std=1.0, dropout_prob=0.1, outlier_prob=0.0)
    gps = GpsReceiver(cfg, random.Random(1))
    fixes = [gps.fix((0.0, 0.0), 0.1) for _ in range(20000)]
    valid = [f for f in fixes if f is not None]
    assert len(valid) / len(fixes) == pytest.approx(0.9, abs=0.01)
    errors = [math.hypot(*f) for f in valid]
    rms = math.sqrt(statistics.mean(e * e for e in errors))
    assert rms == pytest.approx(math.sqrt(2) * cfg.effective_noise_std, rel=0.35)


# --- end to end -------------------------------------------------------------


def test_simulation_is_deterministic() -> None:
    cfg = load_config()
    a, b = Simulation(cfg), Simulation(cfg)
    ra = [t.region for t in a.ticks_until(120)]
    rb = [t.region for t in b.ticks_until(120)]
    assert ra == rb


def test_classifier_never_sees_ground_truth() -> None:
    import region_classifier.classifier as clf_module

    source = Path(clf_module.__file__).read_text(encoding="utf-8")
    for forbidden in ("geometry", "simulation", "motion", "sensor"):
        assert f"region_classifier.{forbidden}" not in source


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_end_to_end_accuracy(seed: int) -> None:
    sim = Simulation(with_seed(load_config(), seed))
    ticks = list(sim.ticks_until(600))
    score = sim.score
    assert score.samples == len(ticks)
    assert {t.truth for t in ticks} == {"A", "B", "Outside"}
    assert score.clear_accuracy > 0.97
    assert score.accuracy > 0.94
    # no chattering: reported transitions stay close to true transitions
    assert score.reported_transitions <= 1.3 * score.true_transitions + 2


def test_sample_rate_and_get_dist_aliases() -> None:
    sim = Simulation(load_config())
    ticks = list(sim.ticks_until(60))
    assert len(ticks) == pytest.approx(60 * sim.cfg.sensor.rate_hz, rel=0.05)
    assert sim.get_dist_a() == ticks[-1].distances["A"]
    assert sim.get_dist_b() == ticks[-1].distances["B"]
    gaps = [b.t - a.t for a, b in itertools.pairwise(ticks)]
    assert min(gaps) < max(gaps)  # jittered, like a real receiver


def test_listeners_and_finished() -> None:
    cfg = load_config()
    cfg = dataclasses.replace(cfg, simulation=dataclasses.replace(cfg.simulation, duration=5))
    sim = Simulation(cfg)
    seen: list[float] = []
    sim.listeners.append(lambda tick: seen.append(tick.t))
    while not sim.finished():
        sim.tick()
    assert seen
    assert seen[-1] <= 5.0
