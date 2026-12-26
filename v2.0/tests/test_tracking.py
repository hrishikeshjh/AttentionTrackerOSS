"""
Tests for SeatMapper.
Run: pytest v2.0/tests/test_tracking.py
"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from tracking.byte_tracker import Track
from tracking.seat_mapper import SeatMapper

SEAT_MAP = {
    "seat_1": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
    "seat_2": [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
}

# Frame dimensions used in config
W, H = 1280, 720


def test_single_person_assigned():
    mapper = SeatMapper(SEAT_MAP)
    track = Track(track_id=1, bbox_xyxy=(50, 100, 500, 600), confidence=0.9)
    statuses = mapper.assign([track])
    occupied = {s.seat_id for s in statuses if s.occupied}
    assert "seat_1" in occupied


def test_absent_when_no_tracks():
    mapper = SeatMapper(SEAT_MAP)
    statuses = mapper.assign([])
    assert all(not s.occupied for s in statuses)


def test_two_persons_two_seats():
    mapper = SeatMapper(SEAT_MAP)
    t1 = Track(track_id=1, bbox_xyxy=(50, 100, 500, 600), confidence=0.9)
    t2 = Track(track_id=2, bbox_xyxy=(700, 100, 1200, 600), confidence=0.9)
    statuses = mapper.assign([t1, t2])
    occupied = {s.seat_id for s in statuses if s.occupied}
    assert occupied == {"seat_1", "seat_2"}


# ── One-to-one assignment and pure-Python fallback ───────────────────────────

def test_spanning_box_does_not_steal_seat_from_centred_person():
    mapper = SeatMapper(SEAT_MAP)
    spanning = Track(track_id=1, bbox_xyxy=(0, 0, 1280, 720), confidence=0.9)
    centred = Track(track_id=2, bbox_xyxy=(700, 100, 1200, 600), confidence=0.9)
    statuses = {s.seat_id: s for s in mapper.assign([spanning, centred])}
    assert statuses["seat_2"].occupied and statuses["seat_2"].track_id == 2
    assert statuses["seat_1"].occupied and statuses["seat_1"].track_id == 1


def test_partial_overlap_below_threshold_not_assigned():
    # Small seat zone (128x72 px) with a large box overlapping only its
    # bottom-right corner: centre outside, IoU far below 0.1.
    mapper = SeatMapper({"seat_1": [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]]})
    track = Track(track_id=1, bbox_xyxy=(100, 50, 800, 500), confidence=0.9)
    statuses = mapper.assign([track])
    assert all(not s.occupied for s in statuses)


def test_pure_python_fallback_matches_shapely_contract(monkeypatch):
    from tracking import seat_mapper

    monkeypatch.setattr(seat_mapper, "_HAS_SHAPELY", False)
    mapper = SeatMapper(SEAT_MAP)
    assert not mapper._use_shapely
    t1 = Track(track_id=1, bbox_xyxy=(50, 100, 500, 600), confidence=0.9)
    t2 = Track(track_id=2, bbox_xyxy=(700, 100, 1200, 600), confidence=0.9)
    statuses = {s.seat_id: s for s in mapper.assign([t1, t2])}
    assert statuses["seat_1"].track_id == 1
    assert statuses["seat_2"].track_id == 2


def test_pure_python_point_in_polygon_edges_and_concave():
    from tracking.seat_mapper import _point_in_polygon

    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert _point_in_polygon(5.0, 5.0, square)
    assert not _point_in_polygon(0.0, 5.0, square)   # boundary == outside
    assert not _point_in_polygon(11.0, 5.0, square)
    # U-shape: notch is outside, left arm is inside.
    u_shape = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (7.0, 10.0),
               (7.0, 3.0), (3.0, 3.0), (3.0, 10.0), (0.0, 10.0)]
    assert _point_in_polygon(1.5, 5.0, u_shape)
    assert not _point_in_polygon(5.0, 5.0, u_shape)


def test_pure_python_rect_polygon_iou_triangle():
    from tracking.seat_mapper import _rect_polygon_iou

    triangle = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]  # area 50
    # Rectangle covering the whole triangle: IoU = 50 / 100 = 0.5.
    assert abs(_rect_polygon_iou((0.0, 0.0, 10.0, 10.0), triangle) - 0.5) < 1e-9
    # Square touching the hypotenuse: clipped triangle area = 12.5.
    assert abs(_rect_polygon_iou((5.0, 0.0, 10.0, 5.0), triangle) - 0.2) < 1e-9
