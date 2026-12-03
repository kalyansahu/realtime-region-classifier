"""Behavioural tests for the tracker on synthetic signed-distance trajectories."""

import itertools
import random
from collections.abc import Callable, Sequence

import pytest

from region_classifier.classifier import (
    OUTSIDE,
    RegionClassifier,
    SignedDistanceTracker,
    TrackerConfig,
)

RATE = 10.0
CFG = TrackerConfig(noise_std=0.3, max_normal_accel=6.0, max_speed=15.0)


def trajectory(segments: Sequence[tuple[float, float]], s0: float) -> list[float]:
    """Piecewise-constant normal velocity: [(velocity m/s, duration s), ...]."""
    s, out = s0, [s0]
    for v, dur in segments:
        for _ in range(round(dur * RATE)):
            s += v / RATE
            out.append(s)
    return out


def run(
    signed: Sequence[float],
    *,
    noise: float = 0.15,
    inside: bool = False,
    depth: float | None = None,
    seed: int = 0,
    corrupt: Callable[[int, float], float | None] | None = None,
    cfg: TrackerConfig = CFG,
) -> tuple[list[bool], SignedDistanceTracker]:
    rng = random.Random(seed)
    tr = SignedDistanceTracker(cfg, inside=inside, max_inside_depth=depth)
    states = []
    for k, s in enumerate(signed):
        clean = abs(s + rng.gauss(0, noise))
        d = clean if corrupt is None else corrupt(k, clean)
        tr.update(k / RATE, d)
        states.append(tr.inside)
    return states, tr


def transitions(states: Sequence[bool]) -> int:
    return sum(a != b for a, b in itertools.pairwise(states))


def agreement(states: Sequence[bool], signed: Sequence[float], margin: float = 1.0) -> float:
    pairs = [(st, s < 0) for st, s in zip(states, signed, strict=True) if abs(s) > margin]
    return sum(a == b for a, b in pairs) / len(pairs)


@pytest.mark.parametrize("seed", range(5))
def test_straight_crossing_in_and_out(seed: int) -> None:
    signed = trajectory([(-5, 6), (5, 6)], s0=20)  # 20 m out -> 10 m in -> 20 m out
    states, _ = run(signed, seed=seed)
    assert transitions(states) == 2
    assert agreement(states, signed) == 1.0


@pytest.mark.parametrize("speed", [1.0, 3.0, 8.0, 14.0])
def test_crossing_at_various_speeds(speed: float) -> None:
    signed = trajectory([(-speed, 40 / speed)], s0=20)  # ends 20 m inside
    states, tr = run(signed)
    assert states[-1] is True
    assert transitions(states) == 1
    assert tr.p_inside > 0.9


@pytest.mark.parametrize("seed", range(5))
def test_graze_without_entering(seed: int) -> None:
    # Smooth approach that decelerates to a closest point 1.5 m outside, then leaves.
    signed = [1.5 + 0.5 * 2.5 * ((k - 40) / RATE) ** 2 for k in range(81)]
    states, _ = run(signed, seed=seed)
    assert not any(states)


@pytest.mark.parametrize("seed", range(5))
def test_corner_cut_inside(seed: int) -> None:
    # Enter, then the distance field's ridge reverses the rate abruptly at 3 m depth.
    signed = trajectory([(-5, 2.6), (5, 2.6)], s0=10)
    states, _ = run(signed, seed=seed)
    assert transitions(states) == 2
    assert states[-1] is False


@pytest.mark.parametrize("seed", range(5))
def test_parked_on_boundary_does_not_chatter(seed: int) -> None:
    # Drive up and park exactly on the line for a minute. Which side we are on
    # is genuinely unknowable; the requirement is that the label stays stable
    # (600 noisy readings straddling zero must not cause flip-flopping).
    signed = trajectory([(-4, 2.5), (0, 60)], s0=10)
    states, _ = run(signed, noise=0.3, seed=seed)
    assert transitions(states) <= 4


def test_u_turn_far_from_boundary_keeps_state() -> None:
    signed = trajectory([(-6, 2), (6, 2)], s0=-20)  # inside, moving deeper then back
    states, _ = run(signed, inside=True)
    assert all(states)


def test_missing_readings_are_bridged() -> None:
    signed = trajectory([(-5, 8)], s0=20)

    def drop(k: int, d: float) -> float | None:
        return None if 30 <= k <= 45 else d  # 1.6 s gap right at the crossing

    states, _ = run(signed, corrupt=drop)
    assert states[-1] is True
    assert transitions(states) == 1


def test_nan_and_negative_readings_are_ignored() -> None:
    signed = trajectory([(-5, 8)], s0=20)
    states, _ = run(signed, corrupt=lambda k, d: float("nan") if k % 7 == 0 else d)
    assert states[-1] is True
    _, tr = run([5.0] * 5, corrupt=lambda k, d: -1.0)
    assert not tr.initialized


def test_outlier_is_rejected() -> None:
    signed = [-8.0] * 60
    states, tr = run(signed, inside=True, depth=15.0, corrupt=lambda k, d: 40.0 if k == 30 else d)
    assert all(states)
    assert tr.rejected == 1


def test_persistent_jump_reinitialises_track() -> None:
    signed = [10.0] * 30 + [40.0] * 30  # e.g. a teleport after a long tunnel
    states, tr = run(signed)
    assert not any(states)
    assert tr.s == pytest.approx(40.0, abs=1.0)


def test_depth_constraint_corrects_wrong_initial_state() -> None:
    signed = trajectory([(5, 6)], s0=2)  # really outside, but we start believing inside
    states, _ = run(signed, inside=True, depth=10.0)
    assert states[0] is True
    assert states[-1] is False


def test_hysteresis_defaults_and_validation() -> None:
    assert TrackerConfig(noise_std=0.4).effective_hysteresis == pytest.approx(0.8)
    assert TrackerConfig(hysteresis=0.0).effective_hysteresis == 0.0
    for bad in (
        {"noise_std": 0},
        {"hysteresis": -1},
        {"reset_after_misses": 0},
        {"max_hypotheses": 1},
        {"kink_prob": 1.0},
    ):
        with pytest.raises(ValueError, match="classifier"):
            TrackerConfig(**bad)
    with pytest.raises(ValueError, match="max_inside_depth"):
        SignedDistanceTracker(CFG, inside=False, max_inside_depth=0)


# --- RegionClassifier -------------------------------------------------------


class FakeSensor:
    """Two regions on a line: A covers x in [0, 10], B covers x in [20, 30]."""

    def __init__(self) -> None:
        self.x = -10.0
        self.t = 0.0

    def dist_a(self) -> float:
        return min(abs(self.x - 0), abs(self.x - 10))

    def dist_b(self) -> float:
        return min(abs(self.x - 20), abs(self.x - 30))


def test_classifier_step_uses_zero_arg_readers_and_clock() -> None:
    sensor = FakeSensor()
    clf = RegionClassifier(
        {"A": sensor.dist_a, "B": sensor.dist_b},
        TrackerConfig(noise_std=0.2),
        clock=lambda: sensor.t,
        max_inside_depth={"A": 5.0, "B": 5.0},
    )
    seen = []
    for _ in range(450):  # walk at 1 m/s from x=-10 to x=35
        sensor.t += 0.1
        sensor.x += 0.1
        c = clf.step()
        if c.changed:
            seen.append((round(sensor.x), c.region))
    assert [r for _, r in seen] == ["A", OUTSIDE, "B", OUTSIDE]
    for (x, _), expected in zip(seen, (0, 10, 20, 30), strict=True):
        assert abs(x - expected) <= 1
    assert clf.current_region == OUTSIDE


def test_mutual_exclusion() -> None:
    clf = RegionClassifier({"A": lambda: 3.0, "B": lambda: 3.0}, initial_region="A")
    # Force both trackers to believe "inside"; only one may be reported.
    clf.trackers["B"].inside = True
    c = clf.update(0.0, {"A": 3.0, "B": 3.0})
    assert c.region in ("A", "B")
    assert sum(tr.inside for tr in clf.trackers.values()) == 1


def test_initial_region_is_reported_before_first_reading() -> None:
    clf = RegionClassifier({"A": lambda: None}, initial_region="A")
    assert clf.current_region == "A"
    assert clf.step().region == "A"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"readers": {}}, "at least one"),
        ({"readers": {OUTSIDE: lambda: 1.0}}, "reserved"),
        ({"readers": {"A": lambda: 1.0}, "initial_region": "Z"}, "initial_region"),
        ({"readers": {"A": lambda: 1.0}, "max_inside_depth": {"Z": 1.0}}, "unknown"),
    ],
)
def test_classifier_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RegionClassifier(**kwargs)  # type: ignore[arg-type]
