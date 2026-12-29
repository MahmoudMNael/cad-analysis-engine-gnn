"""Room creation via closing wall polygonization and custom polygon tracing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, polygonize_full, split as shapely_split, unary_union
from shapely.validation import make_valid

from packages.common.errors import InvalidTargetError
from packages.contracts.dto.layout import LayoutDto, RoomDto, VirtualDividerDto
from packages.views.models import (
    MutableView,
    derived_room_id,
    polygon_from_room,
    room_from_polygon,
)

_MIN_NEW_ROOM_AREA_M2 = 0.05
_COVERED_OVERLAP_RATIO = 0.8
_SPLIT_COVERAGE_RATIO = 0.95
_TOUCH_TOL_M = 0.05
_INTERIOR_EPS = 1e-4
_BLADE_PAD_M = 1e-3


def _polygon_list(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon" and geom.area > _MIN_NEW_ROOM_AREA_M2:
        return [geom]
    if geom.geom_type in {"MultiPolygon", "GeometryCollection"}:
        out: list[Polygon] = []
        for part in geom.geoms:
            out.extend(_polygon_list(part))
        return out
    return []


def _best_polygon(geom: Any) -> Polygon | None:
    polys = _polygon_list(geom)
    if not polys:
        return None
    return max(polys, key=lambda p: p.area)


def _is_already_covered(candidate: Polygon, existing_polys: Sequence[Polygon]) -> bool:
    area = max(candidate.area, 1e-9)
    for existing in existing_polys:
        if not candidate.intersects(existing):
            continue
        inter = candidate.intersection(existing)
        if not inter.is_empty and (float(inter.area) / area) >= _COVERED_OVERLAP_RATIO:
            return True
    return False


def _snap_point_to_lines(
    pt: tuple[float, float],
    ref_lines: Sequence[LineString],
    tol: float,
) -> tuple[float, float]:
    p = Point(pt)
    best_pt = pt
    best_d = tol
    for line in ref_lines:
        d = line.distance(p)
        if d <= best_d:
            _, on_line = nearest_points(p, line)
            best_d = d
            best_pt = (float(on_line.x), float(on_line.y))
    return best_pt


def _snap_divider_line(
    new_divider: VirtualDividerDto,
    ref_lines: Sequence[LineString],
    tol: float = _TOUCH_TOL_M,
) -> LineString:
    a = _snap_point_to_lines((new_divider.start.x, new_divider.start.y), ref_lines, tol)
    b = _snap_point_to_lines((new_divider.end.x, new_divider.end.y), ref_lines, tol)
    return LineString([a, b])


def _nudge_line_on_boundary(line: LineString, boundary: Any) -> LineString:
    coords = list(line.coords)
    x0, y0 = float(coords[0][0]), float(coords[0][1])
    x1, y1 = float(coords[-1][0]), float(coords[-1][1])
    dx, dy = x1 - x0, y1 - y0
    mag = math.hypot(dx, dy)
    if mag <= 0:
        return line
    ux, uy = dx / mag, dy / mag
    pad_a = _BLADE_PAD_M if boundary.distance(Point(x0, y0)) <= _TOUCH_TOL_M else 0.0
    pad_b = _BLADE_PAD_M if boundary.distance(Point(x1, y1)) <= _TOUCH_TOL_M else 0.0
    return LineString([(x0 - ux * pad_a, y0 - uy * pad_a), (x1 + ux * pad_b, y1 + uy * pad_b)])


def _split_segment_at_points(line: LineString, pts: Sequence[tuple[float, float]], tol: float = 1e-4) -> LineString:
    coords = list(line.coords)
    if len(coords) < 2 or not pts:
        return line
    out: list[tuple[float, float]] = [(float(coords[0][0]), float(coords[0][1]))]
    for i in range(len(coords) - 1):
        a = (float(coords[i][0]), float(coords[i][1]))
        b = (float(coords[i + 1][0]), float(coords[i + 1][1]))
        seg = LineString([a, b])
        seg_len = seg.length
        if seg_len <= 0:
            continue
        inserts: list[tuple[float, tuple[float, float]]] = []
        for pt in pts:
            p = Point(pt)
            if seg.distance(p) <= tol:
                d = seg.project(p)
                if 1e-9 < d < seg_len - 1e-9:
                    inserts.append((d, pt))
        inserts.sort(key=lambda item: item[0])
        for _, pt in inserts:
            if out[-1] != pt:
                out.append(pt)
        if out[-1] != b:
            out.append(b)
    return LineString(out) if len(out) >= 2 else line


def _split_room_with_divider(
    room_poly: Polygon,
    div_line: LineString,
    other_div_lines: Sequence[LineString],
) -> list[Polygon]:
    interior = room_poly.buffer(-_INTERIOR_EPS)
    if interior.is_empty or not interior.intersects(div_line):
        return []

    # Fast path: single wall-to-wall divider segment cleanly splits the room polygon.
    blade = _nudge_line_on_boundary(div_line, room_poly.boundary)
    pieces = _polygon_list(shapely_split(room_poly, blade))
    if len(pieces) >= 2:
        pieces.sort(key=lambda g: (round(g.centroid.x, 6), round(g.centroid.y, 6), round(g.area, 6)))
        return pieces

    # Fallback: multi-segment divider path (e.g. L-shaped partition built from multiple close walls).
    if not other_div_lines:
        return []
    room_ring = LineString(room_poly.exterior.coords)
    local_lines = [room_ring, *other_div_lines, div_line]
    snapped_pts = [tuple(div_line.coords[0][:2]), tuple(div_line.coords[-1][:2])]
    local_lines = [_split_segment_at_points(ln, snapped_pts) for ln in local_lines]
    noded = unary_union(local_lines)
    polys_geom, *_ = polygonize_full(noded)
    inside: list[Polygon] = []
    for poly in _polygon_list(polys_geom):
        valid = _best_polygon(make_valid(poly)) or poly
        if valid.area <= _MIN_NEW_ROOM_AREA_M2:
            continue
        inter = valid.intersection(room_poly)
        if not inter.is_empty and (float(inter.area) / max(valid.area, 1e-9)) >= _COVERED_OVERLAP_RATIO:
            inside.append(valid)
    if len(inside) >= 2 and (sum(p.area for p in inside) / max(room_poly.area, 1e-9)) >= _SPLIT_COVERAGE_RATIO:
        inside.sort(key=lambda g: (round(g.centroid.x, 6), round(g.centroid.y, 6), round(g.area, 6)))
        return inside
    return []


def close_rooms_from_dividers(
    view: MutableView,
    physical_layout: LayoutDto,
    new_divider: VirtualDividerDto,
) -> list[str]:
    """Split existing room(s) cut wall-to-wall, and add newly closed open faces."""
    wall_lines: list[LineString] = []
    for wall in physical_layout.walls:
        a = (wall.start.x, wall.start.y)
        b = (wall.end.x, wall.end.y)
        if a != b:
            wall_lines.append(LineString([a, b]))
    room_lines: list[LineString] = []
    for room in view.rooms.values():
        poly = polygon_from_room(room)
        if not poly.is_empty:
            room_lines.append(LineString(poly.exterior.coords))
    other_div_lines: list[LineString] = []
    for div in view.dividers.values():
        if div.id == new_divider.id:
            continue
        a = (div.start.x, div.start.y)
        b = (div.end.x, div.end.y)
        if a != b:
            other_div_lines.append(LineString([a, b]))

    raw_div = LineString([(new_divider.start.x, new_divider.start.y), (new_divider.end.x, new_divider.end.y)])
    if raw_div.length <= 1e-9:
        return []
    ref_lines = [*wall_lines, *room_lines, *other_div_lines]
    div_line = _snap_divider_line(new_divider, ref_lines, _TOUCH_TOL_M)
    if div_line.length <= 1e-9:
        return []

    created: list[str] = []

    # Phase A: replace any existing room(s) cut wall-to-wall by this divider (supports multi-room cuts).
    for room in list(view.rooms.values()):
        room_poly = polygon_from_room(room)
        if room_poly.is_empty:
            continue
        pieces = _split_room_with_divider(room_poly, div_line, other_div_lines)
        if len(pieces) < 2:
            continue
        view.rooms.pop(room.id, None)
        room_name = view.names.get(room.id, room.name)
        for piece in pieces:
            valid = _best_polygon(make_valid(piece)) or piece
            child_id = derived_room_id(valid, room.id, "close_wall")
            child = room_from_polygon(
                valid,
                room_id=child_id,
                kind=room.kind,
                confidence=room.confidence,
                physical_room_id=room.physical_room_id or room.id,
                parent_room_id=room.id,
                name=room_name,
                door_ids=list(room.door_ids),
                window_ids=list(room.window_ids),
                object_ids=[],
            )
            view.rooms[child.id] = child
            if room_name:
                view.names[child.id] = room_name
            created.append(child.id)

    # Phase B: polygonize walls, current rooms, and dividers to close newly enclosed open faces.
    div_pts = [tuple(div_line.coords[0][:2]), tuple(div_line.coords[-1][:2])]
    current_room_lines = [
        LineString(polygon_from_room(r).exterior.coords)
        for r in view.rooms.values()
        if not polygon_from_room(r).is_empty
    ]
    all_lines = [*wall_lines, *current_room_lines, *other_div_lines, div_line]
    if len(all_lines) < 3:
        return created
    noded = unary_union([_split_segment_at_points(ln, div_pts) for ln in all_lines])
    polys_geom, *_ = polygonize_full(noded)
    candidates = _polygon_list(polys_geom)
    if not candidates:
        return created

    existing_polys = [polygon_from_room(r) for r in view.rooms.values()]
    for poly in candidates:
        if poly.boundary.distance(div_line) > _TOUCH_TOL_M:
            continue
        valid = _best_polygon(make_valid(poly)) or poly
        if valid.area <= _MIN_NEW_ROOM_AREA_M2:
            continue
        if _is_already_covered(valid, existing_polys):
            continue
        room_id = derived_room_id(valid, new_divider.id, "close_wall")
        if room_id in view.rooms:
            continue
        room = room_from_polygon(
            valid,
            room_id=room_id,
            kind="indoor",
            confidence=1.0,
            physical_room_id=None,
            parent_room_id=None,
        )
        view.rooms[room_id] = room
        existing_polys.append(valid)
        created.append(room_id)
    return created


def parse_boundary_points(payload: dict[str, Any]) -> list[tuple[float, float]]:
    raw = payload.get("boundary")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) < 3:
        raise InvalidTargetError("create_room requires payload.boundary with at least 3 points")
    import math

    pts: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, dict) and "x" in item and "y" in item:
            x, y = float(item["x"]), float(item["y"])
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
            x, y = float(item[0]), float(item[1])
        else:
            raise InvalidTargetError("invalid boundary point in create_room payload")
        if not math.isfinite(x) or not math.isfinite(y):
            raise InvalidTargetError("create_room boundary coordinates must be finite")
        pts.append((x, y))
    return pts


def create_room_from_boundary(
    view: MutableView,
    boundary_pts: Sequence[tuple[float, float]],
    *,
    name: str | None = None,
    kind: str = "indoor",
) -> RoomDto:
    ring = list(boundary_pts)
    if len(ring) < 3:
        raise InvalidTargetError("create_room requires at least 3 boundary points")
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    poly = _best_polygon(make_valid(Polygon(ring)))
    if poly is None or poly.area <= 1e-6:
        raise InvalidTargetError("create_room boundary must form a positive-area polygon")
    room_id = derived_room_id(poly, "user", "create_room")
    cleaned_name = name.strip() if isinstance(name, str) and name.strip() else None
    room = room_from_polygon(
        poly,
        room_id=room_id,
        kind=kind or "indoor",
        confidence=1.0,
        physical_room_id=None,
        parent_room_id=None,
        name=cleaned_name,
    )
    view.rooms[room_id] = room
    if cleaned_name:
        view.names[room_id] = cleaned_name
    return room
