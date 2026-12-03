"""2D region shapes with exact shortest-distance-to-boundary queries.

Everything is plain Python (no NumPy) so the core stays dependency-free.
All lengths are in metres.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol, runtime_checkable

Point = tuple[float, float]


@runtime_checkable
class Shape(Protocol):
    """Interface every region shape implements."""

    def distance_to_boundary(self, p: Point) -> float:
        """Unsigned shortest distance from ``p`` to the shape's boundary."""
        ...

    def contains(self, p: Point) -> bool:
        """True if ``p`` lies inside (or on) the shape."""
        ...

    @property
    def max_inside_depth(self) -> float:
        """Largest distance-to-boundary achievable from inside (the inradius)."""
        ...

    def outline(self, n: int = 256) -> list[Point]:
        """Closed boundary as a vertex list (for drawing / overlap checks)."""
        ...


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if closed segments p1-p2 and q1-q2 share at least one point."""
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and 0 not in (d1, d2, d3, d4):
        return True

    def on_segment(a: Point, b: Point, c: Point) -> bool:
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(
            a[1], b[1]
        )

    return (
        (d1 == 0 and on_segment(q1, q2, p1))
        or (d2 == 0 and on_segment(q1, q2, p2))
        or (d3 == 0 and on_segment(p1, p2, q1))
        or (d4 == 0 and on_segment(p1, p2, q2))
    )


@dataclass(frozen=True)
class Circle:
    """Disc with the given centre and radius."""

    center: Point
    radius: float

    def __post_init__(self) -> None:
        if not (self.radius > 0 and math.isfinite(self.radius)):
            raise ValueError(f"circle radius must be a positive number, got {self.radius!r}")

    def distance_to_boundary(self, p: Point) -> float:
        return abs(math.hypot(p[0] - self.center[0], p[1] - self.center[1]) - self.radius)

    def contains(self, p: Point) -> bool:
        return math.hypot(p[0] - self.center[0], p[1] - self.center[1]) <= self.radius

    @property
    def max_inside_depth(self) -> float:
        return self.radius

    def outline(self, n: int = 256) -> list[Point]:
        cx, cy = self.center
        return [
            (
                cx + self.radius * math.cos(2 * math.pi * k / n),
                cy + self.radius * math.sin(2 * math.pi * k / n),
            )
            for k in range(n)
        ]


@dataclass(frozen=True)
class Polygon:
    """Simple (non-self-intersecting) polygon; convex or concave."""

    vertices: tuple[Point, ...]
    _edges: tuple[tuple[Point, Point], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        verts = tuple((float(x), float(y)) for x, y in self.vertices)
        if len(verts) >= 2 and verts[0] == verts[-1]:
            verts = verts[:-1]  # tolerate an explicitly closed ring
        if len(verts) < 3:
            raise ValueError("polygon needs at least 3 distinct vertices")
        if not all(math.isfinite(c) for v in verts for c in v):
            raise ValueError("polygon vertices must be finite numbers")
        object.__setattr__(self, "vertices", verts)
        edges = tuple((verts[i], verts[(i + 1) % len(verts)]) for i in range(len(verts)))
        object.__setattr__(self, "_edges", edges)
        if abs(self.area) < 1e-9:
            raise ValueError("polygon has zero area")
        n = len(edges)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue  # adjacent edges legitimately share a vertex
                if segments_intersect(*edges[i], *edges[j]):
                    raise ValueError(f"polygon is self-intersecting (edges {i} and {j})")

    @property
    def area(self) -> float:
        v = self.vertices
        return 0.5 * sum(
            v[i][0] * v[(i + 1) % len(v)][1] - v[(i + 1) % len(v)][0] * v[i][1]
            for i in range(len(v))
        )

    def distance_to_boundary(self, p: Point) -> float:
        return min(_segment_distance(p, a, b) for a, b in self._edges)

    def contains(self, p: Point) -> bool:
        x, y = p
        inside = False
        for (x1, y1), (x2, y2) in self._edges:
            if (y1 > y) != (y2 > y):
                x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_cross:
                    inside = not inside
        return inside or self.distance_to_boundary(p) < 1e-12

    @cached_property
    def max_inside_depth(self) -> float:
        """Inradius, found by a coarse grid search refined with pattern search."""
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        steps = 48
        best_p, best_d = self.vertices[0], 0.0
        for i in range(steps + 1):
            for j in range(steps + 1):
                p = (x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * j / steps)
                if self.contains(p):
                    d = self.distance_to_boundary(p)
                    if d > best_d:
                        best_p, best_d = p, d
        h = max(x1 - x0, y1 - y0) / steps
        while h > 1e-4 * max(1.0, best_d):
            improved = False
            for dx, dy in ((h, 0), (-h, 0), (0, h), (0, -h), (h, h), (-h, -h), (h, -h), (-h, h)):
                p = (best_p[0] + dx, best_p[1] + dy)
                if self.contains(p):
                    d = self.distance_to_boundary(p)
                    if d > best_d:
                        best_p, best_d, improved = p, d, True
            if not improved:
                h /= 2
        return best_d

    def outline(self, n: int = 256) -> list[Point]:
        return list(self.vertices)


def rectangle(center: Point, width: float, height: float, rotation_deg: float = 0.0) -> Polygon:
    """Axis-aligned rectangle, optionally rotated about its centre."""
    if width <= 0 or height <= 0:
        raise ValueError("rectangle width and height must be positive")
    return _rotated_polygon(
        center,
        [
            (-width / 2, -height / 2),
            (width / 2, -height / 2),
            (width / 2, height / 2),
            (-width / 2, height / 2),
        ],
        rotation_deg,
    )


def regular_polygon(center: Point, radius: float, sides: int, rotation_deg: float = 0.0) -> Polygon:
    """Regular polygon with the given circumradius."""
    if sides < 3:
        raise ValueError("regular polygon needs at least 3 sides")
    if radius <= 0:
        raise ValueError("regular polygon radius must be positive")
    pts = [
        (radius * math.cos(2 * math.pi * k / sides), radius * math.sin(2 * math.pi * k / sides))
        for k in range(sides)
    ]
    return _rotated_polygon(center, pts, rotation_deg)


def _rotated_polygon(center: Point, local: Sequence[Point], rotation_deg: float) -> Polygon:
    c, s = math.cos(math.radians(rotation_deg)), math.sin(math.radians(rotation_deg))
    return Polygon(tuple((center[0] + c * x - s * y, center[1] + s * x + c * y) for x, y in local))


def shapes_overlap(a: Shape, b: Shape) -> bool:
    """Conservative overlap test on polygonal outlines (circles use 256-gons)."""
    if isinstance(a, Circle) and isinstance(b, Circle):
        return math.dist(a.center, b.center) <= a.radius + b.radius
    oa, ob = a.outline(), b.outline()
    if b.contains(oa[0]) or a.contains(ob[0]):
        return True
    ea = list(zip(oa, oa[1:] + oa[:1], strict=True))
    eb = list(zip(ob, ob[1:] + ob[:1], strict=True))
    return any(segments_intersect(p1, p2, q1, q2) for p1, p2 in ea for q1, q2 in eb)


def bounding_box(shapes: Sequence[Shape]) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) over all shape outlines."""
    pts = [p for s in shapes for p in s.outline()]
    return (
        min(p[0] for p in pts),
        max(p[0] for p in pts),
        min(p[1] for p in pts),
        max(p[1] for p in pts),
    )
