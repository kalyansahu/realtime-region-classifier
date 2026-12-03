"""Realistic 2D motion along a closed parametric path.

The sensor follows a closed curve (Lissajous figure or a spline through
waypoints) but, like a real vehicle or pedestrian, its speed is *not*
constant:

* cruise speed wanders around a configured mean (Ornstein-Uhlenbeck process);
* it slows for tight curves (lateral-acceleration limit);
* it occasionally stops (traffic lights, queues) for a random duration;
* acceleration and braking are rate-limited;
* it drifts sideways off the nominal path (lane wander), so laps differ.
"""

from __future__ import annotations

import bisect
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from region_classifier.geometry import Point

ParametricCurve = Callable[[float], Point]
"""Maps u in [0, 1) to a point; u=0 and u=1 must coincide (closed curve)."""


def lissajous(
    center: Point, amp_x: float, amp_y: float, *, freq_x: int, freq_y: int, phase_deg: float
) -> ParametricCurve:
    """Closed Lissajous curve x = A sin(a t + phase), y = B sin(b t)."""
    cx, cy = center
    phase = math.radians(phase_deg)

    def curve(u: float) -> Point:
        t = 2 * math.pi * u
        return (cx + amp_x * math.sin(freq_x * t + phase), cy + amp_y * math.sin(freq_y * t))

    return curve


def closed_spline(waypoints: Sequence[Point]) -> ParametricCurve:
    """Closed centripetal Catmull-Rom spline through ``waypoints``."""
    pts = [(float(x), float(y)) for x, y in waypoints]
    if len(pts) < 3:
        raise ValueError("a waypoint path needs at least 3 waypoints")
    n = len(pts)

    def curve(u: float) -> Point:
        f = (u % 1.0) * n
        i = int(f)
        t = f - i
        p0, p1, p2, p3 = (pts[(i + k) % n] for k in (-1, 0, 1, 2))

        # centripetal parameterisation avoids cusps and self-loops
        def knot(ti: float, a: Point, b: Point) -> float:
            return ti + math.sqrt(max(math.dist(a, b), 1e-9))

        t0 = 0.0
        t1 = knot(t0, p0, p1)
        t2 = knot(t1, p1, p2)
        t3 = knot(t2, p2, p3)
        tt = t1 + (t2 - t1) * t

        def lerp(a: Point, b: Point, ta: float, tb: float) -> Point:
            w = (tt - ta) / (tb - ta)
            return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)

        a1, a2, a3 = lerp(p0, p1, t0, t1), lerp(p1, p2, t1, t2), lerp(p2, p3, t2, t3)
        b1, b2 = lerp(a1, a2, t0, t2), lerp(a2, a3, t1, t3)
        return lerp(b1, b2, t1, t2)

    return curve


class ArcLengthPath:
    """A closed curve re-parameterised by arc length (metres)."""

    def __init__(self, curve: ParametricCurve, samples: int = 4000) -> None:
        self._pts = [curve(k / samples) for k in range(samples)]
        self._pts.append(self._pts[0])
        self._cum = [0.0]
        for a, b in zip(self._pts, self._pts[1:], strict=False):
            self._cum.append(self._cum[-1] + math.dist(a, b))
        self.length = self._cum[-1]
        if self.length <= 0:
            raise ValueError("path has zero length")
        # curvature table (1/m) at each sample, via the turning angle
        m = len(self._pts) - 1
        self._kappa = []
        for i in range(m):
            a, b, c = self._pts[i - 1], self._pts[i], self._pts[(i + 1) % m]
            h1 = math.atan2(b[1] - a[1], b[0] - a[0])
            h2 = math.atan2(c[1] - b[1], c[0] - b[0])
            dh = (h2 - h1 + math.pi) % (2 * math.pi) - math.pi
            ds = 0.5 * (math.dist(a, b) + math.dist(b, c))
            self._kappa.append(abs(dh) / ds if ds > 0 else 0.0)

    def _locate(self, s: float) -> tuple[int, float]:
        s %= self.length
        i = max(0, bisect.bisect_right(self._cum, s) - 1)
        i = min(i, len(self._cum) - 2)
        seg = self._cum[i + 1] - self._cum[i]
        return i, (s - self._cum[i]) / seg if seg > 0 else 0.0

    def point(self, s: float) -> Point:
        i, w = self._locate(s)
        a, b = self._pts[i], self._pts[i + 1]
        return (a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w)

    def normal(self, s: float) -> Point:
        i, _ = self._locate(s)
        a, b = self._pts[i], self._pts[i + 1]
        d = math.dist(a, b) or 1.0
        return (-(b[1] - a[1]) / d, (b[0] - a[0]) / d)

    def curvature(self, s: float) -> float:
        i, _ = self._locate(s)
        return self._kappa[i % len(self._kappa)]

    def polyline(self, n: int = 600) -> list[Point]:
        return [self.point(self.length * k / n) for k in range(n + 1)]


@dataclass(frozen=True)
class MotionConfig:
    """Kinematic parameters of the moving sensor."""

    mean_speed: float = 6.0  # m/s, long-run average cruise speed
    speed_std: float = 2.0  # m/s, stationary std-dev of cruise-speed wander
    speed_tau: float = 8.0  # s, correlation time of the speed wander
    max_speed: float = 14.0  # m/s, hard cap
    max_accel: float = 2.5  # m/s^2, longitudinal
    max_decel: float = 4.0  # m/s^2, braking
    max_lateral_accel: float = 2.5  # m/s^2, sets cornering speed v = sqrt(a/kappa)
    stops_per_minute: float = 0.6  # Poisson rate of full stops
    stop_duration: tuple[float, float] = (2.0, 8.0)  # s, uniform range
    lateral_wander_std: float = 1.5  # m, sideways drift from the nominal path
    lateral_wander_tau: float = 6.0  # s

    def __post_init__(self) -> None:
        positive = (
            "mean_speed",
            "speed_tau",
            "max_speed",
            "max_accel",
            "max_decel",
            "max_lateral_accel",
            "lateral_wander_tau",
        )
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"motion.{name} must be > 0")
        for name in ("speed_std", "stops_per_minute", "lateral_wander_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"motion.{name} must be >= 0")
        if self.mean_speed > self.max_speed:
            raise ValueError("motion.mean_speed must not exceed motion.max_speed")
        lo, hi = self.stop_duration
        if not 0 <= lo <= hi:
            raise ValueError("motion.stop_duration must be [min, max] with 0 <= min <= max")


class Mover:
    """Integrates the sensor's true kinematic state along a path."""

    _MAX_SUBSTEP = 0.02  # s

    def __init__(
        self, path: ArcLengthPath, cfg: MotionConfig, rng: random.Random, start_offset: float = 0.0
    ) -> None:
        self.path = path
        self.cfg = cfg
        self._rng = rng
        self.s = start_offset % path.length  # arc-length position
        self.speed = 0.0
        self._cruise = cfg.mean_speed
        self._lateral = 0.0
        self._lateral_rate = 0.0
        self._stop_left = 0.0
        self.t = 0.0

    @property
    def position(self) -> Point:
        base = self.path.point(self.s)
        n = self.path.normal(self.s)
        return (base[0] + self._lateral * n[0], base[1] + self._lateral * n[1])

    @property
    def stopped(self) -> bool:
        return self._stop_left > 0

    def advance(self, dt: float) -> None:
        """Advance the true state by ``dt`` seconds."""
        while dt > 1e-12:
            h = min(dt, self._MAX_SUBSTEP)
            self._substep(h)
            dt -= h

    def _ou(self, x: float, mean: float, std: float, tau: float, h: float) -> float:
        decay = math.exp(-h / tau)
        return mean + (x - mean) * decay + std * math.sqrt(1 - decay * decay) * self._rng.gauss()

    def _substep(self, h: float) -> None:
        c = self.cfg
        self.t += h
        self._cruise = self._ou(self._cruise, c.mean_speed, c.speed_std, c.speed_tau, h)
        # Lateral drift: critically damped 2nd-order process driven by white
        # noise, so the sideways position *and velocity* are continuous (no
        # teleporting jitter), with stationary std-dev lateral_wander_std.
        omega = 1.0 / c.lateral_wander_tau
        q = c.lateral_wander_std * math.sqrt(4 * omega**3)
        accel = -2 * omega * self._lateral_rate - omega * omega * self._lateral
        self._lateral_rate += accel * h + q * math.sqrt(h) * self._rng.gauss()
        self._lateral += self._lateral_rate * h

        if self._stop_left > 0:
            self._stop_left -= h
            target = 0.0
        else:
            if self._rng.random() < c.stops_per_minute / 60.0 * h:
                self._stop_left = self._rng.uniform(*c.stop_duration)
            target = min(max(self._cruise, 0.5), c.max_speed)
            # look ahead one braking distance and respect the cornering limit there
            horizon = self.speed * self.speed / (2 * c.max_decel) + 2.0
            for k in range(5):
                kappa = self.path.curvature(self.s + horizon * k / 4)
                if kappa > 1e-6:
                    target = min(target, math.sqrt(c.max_lateral_accel / kappa))

        dv = target - self.speed
        dv = max(-c.max_decel * h, min(c.max_accel * h, dv))
        self.speed = max(0.0, self.speed + dv)
        self.s = (self.s + self.speed * h) % self.path.length
