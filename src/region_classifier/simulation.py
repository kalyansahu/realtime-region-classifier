"""Wires the simulated world to the classifier and paces it in real time.

Data flow per sensor tick (strictly online, nothing is post-processed)::

    Mover (true pose) --> GpsReceiver (noisy fix) --> DistanceSensor
        --> get_dist_a(), get_dist_b()  (zero-argument readers)
        --> RegionClassifier.step()      --> current_region

Ground truth is computed alongside but only for scoring/visualisation; the
classifier never sees it.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

from region_classifier.classifier import OUTSIDE, Classification, RegionClassifier
from region_classifier.config import AppConfig
from region_classifier.geometry import Point
from region_classifier.motion import ArcLengthPath, Mover
from region_classifier.sensor import DistanceSensor, GpsReceiver


@dataclass(frozen=True)
class Tick:
    """Everything that happened at one sensor sample."""

    t: float
    true_position: Point
    measured_position: Point | None
    distances: Mapping[str, float | None]
    classification: Classification
    truth: str
    truth_boundary_distance: float
    speed: float
    stopped: bool

    @property
    def region(self) -> str:
        return self.classification.region

    @property
    def correct(self) -> bool:
        return self.region == self.truth


@dataclass
class Scorecard:
    """Running accuracy statistics (for display only)."""

    margin: float
    samples: int = 0
    correct: int = 0
    clear_samples: int = 0  # samples farther than ``margin`` from every boundary
    clear_correct: int = 0
    reported_transitions: int = 0
    true_transitions: int = 0
    _last_truth: str | None = field(default=None, repr=False)

    def add(self, tick: Tick) -> None:
        self.samples += 1
        self.correct += tick.correct
        if tick.truth_boundary_distance > self.margin:
            self.clear_samples += 1
            self.clear_correct += tick.correct
        self.reported_transitions += tick.classification.changed
        if self._last_truth is not None and tick.truth != self._last_truth:
            self.true_transitions += 1
        self._last_truth = tick.truth

    @property
    def accuracy(self) -> float:
        return self.correct / self.samples if self.samples else 1.0

    @property
    def clear_accuracy(self) -> float:
        return self.clear_correct / self.clear_samples if self.clear_samples else 1.0

    def summary(self) -> str:
        return (
            f"samples={self.samples}  accuracy={self.accuracy:.2%}  "
            f"accuracy(>{self.margin:g} m from boundary)={self.clear_accuracy:.2%}  "
            f"transitions reported/true={self.reported_transitions}/{self.true_transitions}"
        )


class Simulation:
    """Deterministic (seeded) simulation of the moving sensor and the classifier."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        seed = cfg.simulation.seed
        self._sample_rng = random.Random(f"{seed}:sampling")
        self.path = ArcLengthPath(cfg.path.curve)
        self.mover = Mover(
            self.path, cfg.motion, random.Random(f"{seed}:motion"), cfg.path.start_offset
        )
        self.gps = GpsReceiver(cfg.sensor, random.Random(f"{seed}:gps"))
        self.sensor = DistanceSensor(cfg.regions)

        # The zero-argument distance functions the assignment asks for.
        self.readers = {name: self.sensor.reader(name) for name in cfg.regions}

        self.classifier = RegionClassifier(
            self.readers,
            cfg.classifier,
            max_inside_depth={n: s.max_inside_depth for n, s in cfg.regions.items()},
            initial_region=cfg.simulation.initial_region,
            clock=lambda: self.mover.t,
        )
        self.score = Scorecard(cfg.simulation.score_margin)
        self._next_t = 0.0
        self._last_fix_t = 0.0
        self.listeners: list[Callable[[Tick], None]] = []

    # Convenience aliases matching the assignment's API for the two-region case.
    def get_dist_a(self) -> float | None:
        return self.readers["A"]()

    def get_dist_b(self) -> float | None:
        return self.readers["B"]()

    @property
    def t(self) -> float:
        return self.mover.t

    @property
    def next_sample_time(self) -> float:
        return self._next_t

    def ground_truth(self, p: Point) -> tuple[str, float]:
        """True region and distance to the nearest boundary (scoring only)."""
        region = OUTSIDE
        nearest = float("inf")
        for name, shape in self.cfg.regions.items():
            nearest = min(nearest, shape.distance_to_boundary(p))
            if shape.contains(p):
                region = name
        return region, nearest

    def tick(self) -> Tick:
        """Advance to the next sensor sample, take a fix and classify it."""
        self.mover.advance(self._next_t - self.mover.t)
        true_pos = self.mover.position
        fix = self.gps.fix(true_pos, self.mover.t - self._last_fix_t)
        self._last_fix_t = self.mover.t
        self.sensor.update_fix(fix)

        classification = self.classifier.step()

        period = 1.0 / self.cfg.sensor.rate_hz
        jitter = self.cfg.sensor.rate_jitter
        self._next_t += period * (1 + self._sample_rng.uniform(-jitter, jitter))

        truth, boundary = self.ground_truth(true_pos)
        tick = Tick(
            t=self.mover.t,
            true_position=true_pos,
            measured_position=fix,
            distances={n: r() for n, r in self.readers.items()},
            classification=classification,
            truth=truth,
            truth_boundary_distance=boundary,
            speed=self.mover.speed,
            stopped=self.mover.stopped,
        )
        self.score.add(tick)
        for listener in self.listeners:
            listener(tick)
        return tick

    def ticks_until(self, t_end: float) -> Iterator[Tick]:
        """All ticks whose sample time is <= ``t_end`` (simulated seconds)."""
        while self._next_t <= t_end:
            yield self.tick()

    def finished(self) -> bool:
        d = self.cfg.simulation.duration
        return d > 0 and self._next_t > d


class RealtimePacer:
    """Maps wall-clock time to simulated time (scaled), for real-time display."""

    def __init__(self, time_scale: float = 1.0) -> None:
        self.time_scale = time_scale
        self._wall0 = time.monotonic()

    def sim_now(self) -> float:
        return (time.monotonic() - self._wall0) * self.time_scale

    def sleep_until(self, sim_t: float) -> None:
        delay = sim_t / self.time_scale - (time.monotonic() - self._wall0)
        if delay > 0:
            time.sleep(delay)
