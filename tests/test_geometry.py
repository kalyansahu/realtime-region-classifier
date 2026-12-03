import math

import pytest

from region_classifier.geometry import (
    Circle,
    Polygon,
    Shape,
    rectangle,
    regular_polygon,
    segments_intersect,
    shapes_overlap,
)

L_SHAPE = Polygon(((0, 0), (40, 0), (40, 20), (20, 20), (20, 50), (0, 50)))


def test_circle_distance_inside_and_outside() -> None:
    c = Circle((0.0, 0.0), 10.0)
    assert c.distance_to_boundary((0.0, 0.0)) == pytest.approx(10.0)
    assert c.distance_to_boundary((3.0, 4.0)) == pytest.approx(5.0)
    assert c.distance_to_boundary((30.0, 40.0)) == pytest.approx(40.0)
    assert c.contains((3.0, 4.0))
    assert not c.contains((30.0, 40.0))
    assert c.max_inside_depth == 10.0


@pytest.mark.parametrize("radius", [0.0, -1.0, math.inf, math.nan])
def test_circle_rejects_bad_radius(radius: float) -> None:
    with pytest.raises(ValueError, match="radius"):
        Circle((0.0, 0.0), radius)


def test_rectangle_distance_and_rotation() -> None:
    r = rectangle((0.0, 0.0), 20.0, 10.0)
    assert r.distance_to_boundary((0.0, 0.0)) == pytest.approx(5.0)
    assert r.distance_to_boundary((15.0, 0.0)) == pytest.approx(5.0)
    assert r.distance_to_boundary((13.0, 9.0)) == pytest.approx(5.0)  # corner: 3-4-5
    rotated = rectangle((0.0, 0.0), 20.0, 10.0, rotation_deg=90)
    assert rotated.contains((0.0, 9.0))
    assert not rotated.contains((9.0, 0.0))
    assert r.max_inside_depth == pytest.approx(5.0, abs=1e-3)


def test_concave_polygon() -> None:
    assert L_SHAPE.contains((10.0, 40.0))
    assert not L_SHAPE.contains((30.0, 40.0))  # in the notch
    # point in the notch is 10 from the arm and 20 from the foot -> 10
    assert L_SHAPE.distance_to_boundary((30.0, 40.0)) == pytest.approx(10.0)
    # reflex vertex at (20, 20)
    assert L_SHAPE.distance_to_boundary((17.0, 16.0)) == pytest.approx(5.0)
    # largest inscribed circle touches both outer walls and the reflex vertex
    expected = 20 * math.sqrt(2) / (1 + math.sqrt(2))
    assert L_SHAPE.max_inside_depth == pytest.approx(expected, rel=1e-3)


def test_polygon_tolerates_closed_ring_and_validates() -> None:
    sq = Polygon(((0, 0), (1, 0), (1, 1), (0, 1), (0, 0)))
    assert len(sq.vertices) == 4
    with pytest.raises(ValueError, match="at least 3"):
        Polygon(((0, 0), (1, 1)))
    with pytest.raises(ValueError, match="zero area"):
        Polygon(((0, 0), (1, 1), (2, 2)))
    with pytest.raises(ValueError, match="self-intersecting"):
        Polygon(((0, 0), (10, 10), (10, 0), (0, 6)))  # bow-tie


def test_regular_polygon_inradius() -> None:
    hexagon = regular_polygon((0.0, 0.0), 10.0, 6)
    assert hexagon.max_inside_depth == pytest.approx(10.0 * math.cos(math.pi / 6), rel=1e-3)
    with pytest.raises(ValueError, match="3 sides"):
        regular_polygon((0.0, 0.0), 1.0, 2)


def test_segment_intersection() -> None:
    assert segments_intersect((0, 0), (2, 2), (0, 2), (2, 0))
    assert segments_intersect((0, 0), (2, 0), (2, 0), (3, 1))  # touching end
    assert not segments_intersect((0, 0), (1, 0), (0, 1), (1, 1))


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (Circle((0, 0), 5), Circle((11, 0), 5), False),
        (Circle((0, 0), 5), Circle((9, 0), 5), True),
        (Circle((0, 0), 5), rectangle((6.5, 0), 4, 4), True),
        (Circle((0, 0), 5), rectangle((9, 0), 4, 4), False),
        (rectangle((0, 0), 100, 100), Circle((0, 0), 1), True),  # containment
        (L_SHAPE, Circle((30, 40), 5), False),  # sits in the notch
    ],
)
def test_overlap(a: Shape, b: Shape, expected: bool) -> None:
    assert shapes_overlap(a, b) is expected
    assert shapes_overlap(b, a) is expected


def test_shapes_satisfy_protocol() -> None:
    assert isinstance(Circle((0, 0), 1), Shape)
    assert isinstance(L_SHAPE, Shape)
