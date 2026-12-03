"""Simulated GPS receiver and the zero-argument distance readers.

The classifier never sees positions. It only gets what the assignment
allows: ``get_dist_a()`` / ``get_dist_b()``, zero-argument callables that
return the shortest distance from the *measured* GPS fix to each region's
boundary (or ``None`` when the receiver has no fix).

The error model mirrors real receivers:

* slowly varying bias (first-order Gauss-Markov, e.g. multipath/atmosphere);
* white jitter on every fix;
* occasional dropped fixes;
* rare outliers (multipath jumps of tens of metres).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from region_classifier.geometry import Point, Shape

DistanceReader = Callable[[], float | None]


@dataclass(frozen=True)
class SensorConfig:
    """GPS sampling and error model."""

    rate_hz: float = 10.0  # nominal fix rate
    rate_jitter: float = 0.1  # +/- fraction of the period, uniformly distributed
    noise_std: float = 0.4  # m, white noise per axis
    bias_std: float = 0.8  # m, stationary std-dev of the slow bias per axis
    bias_tau: float = 20.0  # s, bias correlation time
    dropout_prob: float = 0.02  # probability a fix is missing
    outlier_prob: float = 0.003  # probability a fix is a multipath outlier
    outlier_scale: float = 25.0  # m, typical outlier magnitude

    def __post_init__(self) -> None:
        if not self.rate_hz > 0:
            raise ValueError("sensor.rate_hz must be > 0")
        if not 0 <= self.rate_jitter < 1:
            raise ValueError("sensor.rate_jitter must be in [0, 1)")
        for name in ("noise_std", "bias_std", "outlier_scale"):
            if getattr(self, name) < 0:
                raise ValueError(f"sensor.{name} must be >= 0")
        if not self.bias_tau > 0:
            raise ValueError("sensor.bias_tau must be > 0")
        for name in ("dropout_prob", "outlier_prob"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"sensor.{name} must be in [0, 1)")

    @property
    def effective_noise_std(self) -> float:
        """Std-dev of the error a distance reading sees (radial projection)."""
        return math.hypot(self.noise_std, self.bias_std)


class GpsReceiver:
    """Turns a true position into a noisy fix."""

    def __init__(self, cfg: SensorConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self._rng = rng
        self._bias = (rng.gauss(0, cfg.bias_std), rng.gauss(0, cfg.bias_std))

    def fix(self, true_pos: Point, dt: float) -> Point | None:
        c, r = self.cfg, self._rng
        decay = math.exp(-dt / c.bias_tau)
        k = c.bias_std * math.sqrt(1 - decay * decay)
        self._bias = (self._bias[0] * decay + k * r.gauss(), self._bias[1] * decay + k * r.gauss())
        if r.random() < c.dropout_prob:
            return None
        x = true_pos[0] + self._bias[0] + r.gauss(0, c.noise_std)
        y = true_pos[1] + self._bias[1] + r.gauss(0, c.noise_std)
        if r.random() < c.outlier_prob:
            angle = r.uniform(0, 2 * math.pi)
            mag = c.outlier_scale * r.uniform(0.5, 1.5)
            x, y = x + mag * math.cos(angle), y + mag * math.sin(angle)
        return (x, y)


class DistanceSensor:
    """Holds the latest fix and exposes one zero-argument reader per region."""

    def __init__(self, regions: Mapping[str, Shape]) -> None:
        self._regions = dict(regions)
        self.last_fix: Point | None = None

    def update_fix(self, fix: Point | None) -> None:
        self.last_fix = fix

    def reader(self, name: str) -> DistanceReader:
        if name not in self._regions:
            raise KeyError(f"unknown region {name!r}")
        shape = self._regions[name]

        def get_dist() -> float | None:
            return None if self.last_fix is None else shape.distance_to_boundary(self.last_fix)

        get_dist.__name__ = f"get_dist_{name.lower()}"
        return get_dist
