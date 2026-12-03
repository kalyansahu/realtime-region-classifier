"""Run-time region classification from unsigned distance-to-boundary readings.

The problem
-----------
``get_dist_a()`` returns the *unsigned* shortest distance to region A's
boundary. A reading of 3 m means "3 m inside" or "3 m outside"; the sign is
the very thing we need, and it is never measured. It has to be inferred from
how the distance evolves over time.

Key observation
---------------
Along a smooth trajectory let ``s(t)`` be the signed distance (negative
inside). The sensor sees ``d(t) = |s(t)|`` plus noise.

* **Crossing**: ``s`` passes through zero with non-zero normal velocity, so
  ``d`` shows a sharp V touching zero and the rate of change carries through.
* **Approach and turn away / graze**: ``s`` has a smooth minimum, so ``d``
  shows a rounded U and the rate of change decelerates through zero.

A distance-to-a-set function has no convex kinks except on the set itself, so
"momentum carries through zero" is exactly the crossing signature. A U-turn
*on* the boundary is the mirror image of a crossing and is unobservable from
``d`` alone; the motion model's inertia picks the physically plausible one.

Algorithm (per region): a Gaussian-sum filter
---------------------------------------------
The state ``x = [s, ds/dt]`` follows a constant-velocity model whose process
noise comes from a bound on normal acceleration. A reading ``d`` is consistent
with two measurements, ``+d`` and ``-d``. Every hypothesis is updated with
both and weighted by its Kalman likelihood; far from the boundary the
wrong-sign branch is negligible and is pruned at once, so the filter is a
plain Kalman filter there. Near the boundary both branches survive for a few
samples and the *following* readings decide: a branch that needs an
implausible acceleration (a sharp U-turn) loses weight to one that keeps its
momentum, and vice versa for a gentle graze. This is a small multi-hypothesis
tracker with at most ``max_hypotheses`` branches.

Robustness layers:

* **Hysteresis**: the reported state flips only once the winning side is
  favoured (p > 0.5) *and* the estimate is ``hysteresis`` metres past the
  boundary, so jitter while parked on a boundary cannot make the label chatter.
* **Innovation gate**: readings that fit no branch are treated as outliers
  (multipath jumps). After several consecutive misses the track re-initialises.
* **Missing fixes** (``None``/NaN): predict only.
* **Geometry constraint**: if the region's maximum inside depth (inradius) is
  known, any deeper reading proves we are outside; such branches are dropped.
  This self-corrects a wrong initial guess or an unobservable U-turn.
* **Mutual exclusion**: regions are disjoint, so if two tracks claim "inside",
  the one with weaker evidence is forced outside.

Each update costs O(regions * max_hypotheses) with no history buffers.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

OUTSIDE = "Outside"

DistanceReader = Callable[[], float | None]

_LOG_2PI = math.log(2 * math.pi)


@dataclass(frozen=True)
class TrackerConfig:
    """Tuning of the per-region signed-distance tracker."""

    noise_std: float = 0.5
    """Std-dev (m) of the sample-to-sample error on a distance reading."""
    max_normal_accel: float = 6.0
    """Bound (m/s^2) on how fast the speed towards/away from a boundary changes."""
    max_speed: float = 20.0
    """Upper bound (m/s) on the sensor's speed; clamps the velocity estimate."""
    hysteresis: float | None = None
    """Metres past the boundary before the reported state flips (default: 2 x noise_std)."""
    gate_sigma: float = 6.0
    """Readings with innovation beyond this many std-devs are rejected as outliers."""
    reset_after_misses: int = 5
    """Consecutive rejected readings before the track re-initialises."""
    initial_speed_std: float = 5.0
    """Prior std-dev (m/s) of the normal velocity at (re)initialisation."""
    max_hypotheses: int = 8
    """Maximum number of sign/manoeuvre hypotheses kept alive per region."""
    kink_prob: float = 0.02
    """Prior probability per reading that the distance rate reverses abruptly
    (the path crosses a ridge of the distance field, e.g. cutting a corner)."""

    def __post_init__(self) -> None:
        for name in (
            "noise_std",
            "max_normal_accel",
            "max_speed",
            "gate_sigma",
            "initial_speed_std",
        ):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and value > 0):
                raise ValueError(f"classifier.{name} must be > 0")
        if self.hysteresis is not None and self.hysteresis < 0:
            raise ValueError("classifier.hysteresis must be >= 0")
        if self.reset_after_misses < 1:
            raise ValueError("classifier.reset_after_misses must be >= 1")
        if self.max_hypotheses < 2:
            raise ValueError("classifier.max_hypotheses must be >= 2")
        if not 0 < self.kink_prob < 1:
            raise ValueError("classifier.kink_prob must be in (0, 1)")

    @property
    def effective_hysteresis(self) -> float:
        return 2 * self.noise_std if self.hysteresis is None else self.hysteresis


@dataclass(frozen=True)
class _Hypothesis:
    """One Gaussian branch: signed distance, its rate, covariance and log-weight."""

    s: float
    v: float
    p00: float
    p01: float
    p11: float
    logw: float = 0.0

    def predicted(self, dt: float, q: float, vmax: float) -> _Hypothesis:
        p00 = self.p00 + 2 * dt * self.p01 + dt * dt * self.p11 + q * dt**4 / 4
        p01 = self.p01 + dt * self.p11 + q * dt**3 / 2
        p11 = self.p11 + q * dt * dt
        v = max(-vmax, min(vmax, self.v))
        return replace(self, s=self.s + v * dt, v=v, p00=p00, p01=p01, p11=p11)

    def kinked(self, dt: float, q: float, vmax: float, log_prior: float) -> _Hypothesis:
        """Velocity reverses half-way through ``dt`` (a ridge of the distance field)."""
        p = self.predicted(dt, q, vmax)
        return replace(
            p,
            s=self.s,
            v=-p.v,
            p01=-p.p01,
            p00=p.p00 + (self.v * dt) ** 2 / 4,
            logw=self.logw + log_prior,
        )

    def mirrored(self) -> _Hypothesis:
        return replace(self, s=-self.s, v=-self.v, p01=-self.p01)


class SignedDistanceTracker:
    """Gaussian-sum filter on signed distance ``s`` (< 0 inside) from readings ``|s|``."""

    def __init__(
        self, cfg: TrackerConfig, *, inside: bool, max_inside_depth: float | None = None
    ) -> None:
        if max_inside_depth is not None and not max_inside_depth > 0:
            raise ValueError("max_inside_depth must be > 0")
        self.cfg = cfg
        self.max_inside_depth = max_inside_depth
        self.inside = inside  # reported (hysteresis-filtered) state
        self._hyps: list[_Hypothesis] = []
        self._t: float | None = None
        self._misses = 0
        self.rejected = 0  # running count of rejected readings, for diagnostics

    # -- read-only views ----------------------------------------------------

    @property
    def initialized(self) -> bool:
        return bool(self._hyps)

    @property
    def p_inside(self) -> float:
        """Posterior probability of being inside this region."""
        if not self._hyps:
            return 1.0 if self.inside else 0.0
        return sum(math.exp(h.logw) for h in self._hyps if h.s < 0)

    @property
    def s(self) -> float:
        """Signed-distance estimate (negative = inside) of the most likely branch."""
        return self._best().s if self._hyps else 0.0

    @property
    def v(self) -> float:
        return self._best().v if self._hyps else 0.0

    @property
    def sigma(self) -> float:
        return math.sqrt(max(self._best().p00, 0.0)) if self._hyps else float("inf")

    @property
    def hypotheses(self) -> int:
        return len(self._hyps)

    # -- updates ------------------------------------------------------------

    def update(self, t: float, d: float | None) -> None:
        """Ingest one reading taken at time ``t`` (seconds, monotonic)."""
        valid = d is not None and math.isfinite(d) and d >= 0
        if not self._hyps:
            if valid:
                assert d is not None
                self._reset(t, d, p_inside=1.0 if self.inside else 0.0)
            return
        assert self._t is not None
        dt = max(0.0, t - self._t)
        self._t = max(self._t, t)
        q = (self.cfg.max_normal_accel / 2) ** 2
        vmax = self.cfg.max_speed
        if not valid:
            self._hyps = [h.predicted(dt, q, vmax) for h in self._hyps]
            return
        assert d is not None

        # Dynamics branches: keep going (constant velocity) or, if receding from
        # the boundary, hit a "ridge" of the distance field (the medial axis,
        # e.g. cutting a corner), where the distance rate reverses abruptly.
        predicted = []
        log_kink = math.log(self.cfg.kink_prob)
        for h in self._hyps:
            predicted.append(h.predicted(dt, q, vmax))
            receding = h.s * h.v > 0 and abs(h.v) > self.cfg.noise_std
            if receding and dt > 0:
                predicted.append(h.kinked(dt, q, vmax, log_kink))
        self._hyps = predicted

        children = self._branch(d)
        if not children:
            self._misses += 1
            self.rejected += 1
            if self._misses >= self.cfg.reset_after_misses:
                self._reset(t, d, p_inside=self.p_inside)
            return
        self._misses = 0
        self._hyps = self._normalise_and_prune(children)
        self._apply_hysteresis()

    def mirror(self) -> None:
        """Flip the side of the boundary every branch believes it is on."""
        self._hyps = [h.mirrored() for h in self._hyps]
        self.inside = not self.inside

    def force_outside(self) -> None:
        """Apply external evidence that we are not in this region."""
        outside = [h for h in self._hyps if h.s >= 0]
        if outside:
            self._hyps = self._normalise_and_prune(outside)
        else:
            self._hyps = [h.mirrored() for h in self._hyps]
        self.inside = False

    # -- internals ----------------------------------------------------------

    def _best(self) -> _Hypothesis:
        return max(self._hyps, key=lambda h: h.logw)

    def _proves_outside(self, d: float) -> bool:
        if self.max_inside_depth is None:
            return False
        return d > self.max_inside_depth + 3 * self.cfg.noise_std

    def _branch(self, d: float) -> list[_Hypothesis]:
        r = self.cfg.noise_std**2
        gate2 = self.cfg.gate_sigma**2
        signs = (1.0,) if d == 0 or self._proves_outside(d) else (1.0, -1.0)
        children = []
        for h in self._hyps:
            innov_var = h.p00 + r
            for sign in signs:
                y = sign * d - h.s
                if y * y > gate2 * innov_var:
                    continue
                k0, k1 = h.p00 / innov_var, h.p01 / innov_var
                loglik = -0.5 * (y * y / innov_var + math.log(innov_var) + _LOG_2PI)
                children.append(
                    _Hypothesis(
                        s=h.s + k0 * y,
                        v=max(-self.cfg.max_speed, min(self.cfg.max_speed, h.v + k1 * y)),
                        p00=(1 - k0) * h.p00,
                        p01=(1 - k0) * h.p01,
                        p11=h.p11 - k1 * h.p01,
                        logw=h.logw + loglik,
                    )
                )
        return children

    def _normalise_and_prune(self, hyps: list[_Hypothesis]) -> list[_Hypothesis]:
        top = max(h.logw for h in hyps)
        floor = top - math.log(1e5)  # drop branches 100000x less likely than the best
        hyps = sorted((h for h in hyps if h.logw >= floor), key=lambda h: -h.logw)
        merged: list[_Hypothesis] = []
        for h in hyps:
            for i, m in enumerate(merged):
                if (
                    abs(h.s - m.s) < 0.25 * math.sqrt(m.p00)
                    and abs(h.v - m.v) < 0.25 * math.sqrt(m.p11) + 0.05
                ):
                    # same physical state reached by two paths: pool the weight
                    merged[i] = replace(m, logw=_logaddexp(m.logw, h.logw))
                    break
            else:
                merged.append(h)
            if len(merged) == self.cfg.max_hypotheses:
                break
        total = merged[0].logw
        for m in merged[1:]:
            total = _logaddexp(total, m.logw)
        return [replace(m, logw=m.logw - total) for m in merged]

    def _reset(self, t: float, d: float, *, p_inside: float) -> None:
        cov = {"p00": self.cfg.noise_std**2, "p01": 0.0, "p11": self.cfg.initial_speed_std**2}
        p = min(max(p_inside, 1e-3), 1 - 1e-3)
        if self._proves_outside(d) or d == 0:
            hyps = [_Hypothesis(s=d, v=0.0, **cov)]
            if d == 0:
                hyps = [_Hypothesis(s=0.0, v=0.0, **cov)]
        else:
            hyps = [
                _Hypothesis(s=-d, v=0.0, logw=math.log(p), **cov),
                _Hypothesis(s=d, v=0.0, logw=math.log(1 - p), **cov),
            ]
        self._hyps = self._normalise_and_prune(hyps)
        self._t = t
        self._misses = 0
        self._apply_hysteresis()

    def _apply_hysteresis(self) -> None:
        p_in = self.p_inside
        h = self.cfg.effective_hysteresis
        if p_in > 0.5:
            side = [x for x in self._hyps if x.s < 0]
            if -max(side, key=lambda x: x.logw).s > h:
                self.inside = True
        elif p_in < 0.5:
            side = [x for x in self._hyps if x.s >= 0]
            if max(side, key=lambda x: x.logw).s > h:
                self.inside = False


def _logaddexp(a: float, b: float) -> float:
    hi, lo = (a, b) if a >= b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


@dataclass(frozen=True)
class Classification:
    """Result of one classification step."""

    t: float
    region: str
    previous_region: str
    signed_distance: Mapping[str, float] = field(default_factory=dict)
    """Most likely signed distance per region (negative = inside)."""
    p_inside: Mapping[str, float] = field(default_factory=dict)
    """Posterior probability of being inside each region."""

    @property
    def changed(self) -> bool:
        return self.region != self.previous_region

    @property
    def confidence(self) -> float:
        """Probability of the reported state."""
        if self.region == OUTSIDE:
            return min((1 - p for p in self.p_inside.values()), default=1.0)
        return self.p_inside.get(self.region, 1.0)


class RegionClassifier:
    """Classifies presence in one of several disjoint regions, online.

    Parameters
    ----------
    readers:
        Region name -> zero-argument callable returning the current
        shortest distance to that region's boundary, or ``None`` if no fix.
    config:
        Tracker tuning shared by all regions.
    max_inside_depth:
        Optional region name -> inradius (m). Enables self-correction.
    initial_region:
        Where the sensor is at start-up (a region name or :data:`OUTSIDE`).
    clock:
        Monotonic time source in seconds; injectable for simulation and tests.
    """

    def __init__(
        self,
        readers: Mapping[str, DistanceReader],
        config: TrackerConfig | None = None,
        *,
        max_inside_depth: Mapping[str, float] | None = None,
        initial_region: str = OUTSIDE,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not readers:
            raise ValueError("at least one region reader is required")
        if OUTSIDE in readers:
            raise ValueError(f"{OUTSIDE!r} is reserved and cannot be a region name")
        if initial_region != OUTSIDE and initial_region not in readers:
            raise ValueError(f"initial_region {initial_region!r} is not a known region")
        depths = dict(max_inside_depth or {})
        unknown = set(depths) - set(readers)
        if unknown:
            raise ValueError(f"max_inside_depth given for unknown regions: {sorted(unknown)}")
        self.config = config or TrackerConfig()
        self._readers = dict(readers)
        self._clock = clock
        self.trackers = {
            name: SignedDistanceTracker(
                self.config, inside=(name == initial_region), max_inside_depth=depths.get(name)
            )
            for name in readers
        }
        self._region = initial_region

    @property
    def current_region(self) -> str:
        return self._region

    def step(self) -> Classification:
        """Read every sensor now and classify. This is the real-time entry point."""
        t = self._clock()
        return self.update(t, {name: read() for name, read in self._readers.items()})

    def update(self, t: float, distances: Mapping[str, float | None]) -> Classification:
        """Classify from explicit readings (useful for replay and testing)."""
        for name, tracker in self.trackers.items():
            tracker.update(t, distances.get(name))

        claims = [n for n, tr in self.trackers.items() if tr.inside]
        if len(claims) > 1:
            # Disjoint regions: keep the claim with the strongest evidence.
            keep = max(claims, key=lambda n: (self.trackers[n].p_inside, -self.trackers[n].s))
            for n in claims:
                if n != keep:
                    self.trackers[n].force_outside()
            claims = [keep]

        previous, self._region = self._region, (claims[0] if claims else OUTSIDE)
        return Classification(
            t=t,
            region=self._region,
            previous_region=previous,
            signed_distance={n: tr.s for n, tr in self.trackers.items()},
            p_inside={n: tr.p_inside for n, tr in self.trackers.items()},
        )
