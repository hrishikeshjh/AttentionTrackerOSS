"""
SeatMapper — assigns tracked persons to pre-configured seat zones.
(ARCHITECTURE.md §3 Tracking Layer + §3 Seat Occupancy Detection)

Seat zones are polygons in normalised [0,1] frame coordinates.
A (track, seat) pair is a candidate when the person-box centre lies inside
the seat polygon, or else when IoU(person_bbox, seat_polygon) >=
SEAT_IOU_THRESHOLD.

Assignment is ONE-TO-ONE: candidates are taken greedily in descending order
of (centre-contained, IoU), and each seat and each track is used at most
once. Previously each seat independently picked its best track, so one
large box spanning two seats occupied both and a second person could lose a
seat to it.

Shapely is used when it is installed (the server requirements pin it), but
the mapper falls back to a small pure-Python geometry implementation so it
can be imported and tested in the lightweight CI tier without shapely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

try:
    from shapely.geometry import Point, Polygon
    from shapely.geometry import box as shapely_box
    _HAS_SHAPELY = True
except ImportError:  # light CI tier has no shapely; use the pure-Python path
    Point = Polygon = shapely_box = None  # type: ignore[assignment,misc]
    _HAS_SHAPELY = False

from server.config import INPUT_HEIGHT, INPUT_WIDTH, SEAT_IOU_THRESHOLD

Point2D = tuple[float, float]


# ── Pure-Python fallback geometry (axis-aligned rect vs simple polygon) ──────

def _clean_polygon(points: Sequence[Sequence[float]]) -> list[Point2D]:
    """Convert to float tuples and drop repeated consecutive vertices."""
    out: list[Point2D] = []
    for p in points:
        xy = (float(p[0]), float(p[1]))
        if not out or xy != out[-1]:
            out.append(xy)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _polygon_area(points: Sequence[Point2D]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _point_on_segment(x: float, y: float, a: Point2D, b: Point2D) -> bool:
    ax, ay = a
    bx, by = b
    cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
    if abs(cross) > 1e-9:
        return False
    return (
        min(ax, bx) - 1e-9 <= x <= max(ax, bx) + 1e-9
        and min(ay, by) - 1e-9 <= y <= max(ay, by) + 1e-9
    )


def _point_in_polygon(x: float, y: float, points: Sequence[Point2D]) -> bool:
    """Ray-casting containment. Points on the boundary count as outside,
    matching shapely's ``Polygon.contains(Point)`` (strict interior)."""
    n = len(points)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        pi, pj = points[i], points[j]
        if _point_on_segment(x, y, pi, pj):
            return False
        xi, yi = pi
        xj, yj = pj
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _clip_against_edge(
    poly: list[Point2D],
    inside: Any,
    intersect: Any,
) -> list[Point2D]:
    """Sutherland-Hodgman clip of ``poly`` against one half-plane."""
    if not poly:
        return []
    out: list[Point2D] = []
    prev = poly[-1]
    prev_in = inside(prev)
    for cur in poly:
        cur_in = inside(cur)
        if cur_in:
            if not prev_in:
                out.append(intersect(prev, cur))
            out.append(cur)
        elif prev_in:
            out.append(intersect(prev, cur))
        prev, prev_in = cur, cur_in
    return out


def _intersect_vertical(a: Point2D, b: Point2D, x: float) -> Point2D:
    ax, ay = a
    bx, by = b
    if bx == ax:
        return x, ay
    t = (x - ax) / (bx - ax)
    return x, ay + t * (by - ay)


def _intersect_horizontal(a: Point2D, b: Point2D, y: float) -> Point2D:
    ax, ay = a
    bx, by = b
    if by == ay:
        return ax, y
    t = (y - ay) / (by - ay)
    return ax + t * (bx - ax), y


def _rect_intersection_area(
    poly: Sequence[Point2D],
    rect: tuple[float, float, float, float],
) -> float:
    """Area of the intersection between a simple polygon and an axis-aligned
    rectangle, via Sutherland-Hodgman clipping against the rectangle's four
    half-planes (valid because the rectangle is convex)."""
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return 0.0
    pts = list(poly)
    pts = _clip_against_edge(pts, lambda p: p[0] >= x1,
                             lambda a, b: _intersect_vertical(a, b, x1))
    pts = _clip_against_edge(pts, lambda p: p[0] <= x2,
                             lambda a, b: _intersect_vertical(a, b, x2))
    pts = _clip_against_edge(pts, lambda p: p[1] >= y1,
                             lambda a, b: _intersect_horizontal(a, b, y1))
    pts = _clip_against_edge(pts, lambda p: p[1] <= y2,
                             lambda a, b: _intersect_horizontal(a, b, y2))
    return _polygon_area(pts)


def _rect_polygon_iou(
    rect: tuple[float, float, float, float],
    poly: Sequence[Point2D],
) -> float:
    x1, y1, x2, y2 = rect
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = _rect_intersection_area(poly, rect)
    union = (x2 - x1) * (y2 - y1) + _polygon_area(poly) - inter
    return inter / union if union > 1e-9 else 0.0


@dataclass
class SeatStatus:
    seat_id: str
    occupied: bool
    track_id: int | None = None


class SeatMapper:
    """
    Manages seat zone → track_id assignment for one room.

    seat_map: { "seat_1": [[x1,y1],[x2,y2],...], ... }
              coordinates normalised [0,1]
    """

    def __init__(self, seat_map: dict[str, list[list[float]]]):
        # Convert normalised polygons to pixel-space geometry.
        self._use_shapely = _HAS_SHAPELY
        self._seat_polygons: dict[str, Any] = {}
        self._seat_points: dict[str, list[Point2D]] = {}
        for seat_id, pts in seat_map.items():
            pixel_pts = [
                (p[0] * INPUT_WIDTH, p[1] * INPUT_HEIGHT) for p in pts
            ]
            self._seat_points[seat_id] = _clean_polygon(pixel_pts)
            if self._use_shapely:
                self._seat_polygons[seat_id] = Polygon(pixel_pts)

    def _match(
        self,
        track: Any,
        seat_id: str,
        cx: float,
        cy: float,
    ) -> tuple[bool, float]:
        """Return (centre_contained, IoU) for a track against one seat."""
        if self._use_shapely:
            x1, y1, x2, y2 = track.bbox_xyxy
            seat_poly = self._seat_polygons[seat_id]
            person_box = shapely_box(x1, y1, x2, y2)
            union = person_box.union(seat_poly).area
            iou = person_box.intersection(seat_poly).area / union if union > 0 else 0.0
            contained = bool(seat_poly.contains(Point(cx, cy)))
            return contained, iou

        pts = self._seat_points[seat_id]
        contained = _point_in_polygon(cx, cy, pts)
        x1, y1, x2, y2 = (float(v) for v in track.bbox_xyxy)
        iou = _rect_polygon_iou((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), pts)
        return contained, iou

    def assign(
        self,
        tracks: list,   # list of Track from byte_tracker
    ) -> list[SeatStatus]:
        """
        Return the occupancy status of every configured seat (in seat_map
        order). Each track occupies at most one seat and each seat holds at
        most one track.
        """
        candidates: list[tuple[int, float, int, str, int]] = []
        for t_idx, track in enumerate(tracks):
            x1, y1, x2, y2 = track.bbox_xyxy
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            for s_idx, seat_id in enumerate(self._seat_points):
                # Primary: centre-point containment (works for both CCTV and
                # close-up webcam where IoU of a large bbox is low).
                contained, iou = self._match(track, seat_id, cx, cy)
                if not contained and iou < SEAT_IOU_THRESHOLD:
                    continue
                candidates.append((1 if contained else 0, iou, t_idx, seat_id, s_idx))

        # Best first; ties broken deterministically by track / seat order.
        candidates.sort(key=lambda c: (-c[0], -c[1], c[2], c[4]))
        seat_track: dict[str, int] = {}
        used_tracks: set[int] = set()
        for _contained, _iou, t_idx, seat_id, _s_idx in candidates:
            if seat_id in seat_track or t_idx in used_tracks:
                continue
            seat_track[seat_id] = tracks[t_idx].track_id
            used_tracks.add(t_idx)

        return [
            SeatStatus(
                seat_id=sid,
                occupied=sid in seat_track,
                track_id=seat_track.get(sid),
            )
            for sid in self._seat_points
        ]
