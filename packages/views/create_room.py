"""Room creation via closing wall polygonization and custom polygon tracing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize_full, unary_union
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
_TOUCH_TOL_M = 0.05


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


def close_rooms_from_dividers(
    view: MutableView,
    physical_layout: LayoutDto,
    new_divider: VirtualDividerDto,
) -> list[str]:
    """Polygonize walls, existing rooms, and virtual dividers; add newly closed faces."""
    lines: list[LineString] = []
    for wall in physical_layout.walls:
        a = (wall.start.x, wall.start.y)
        b = (wall.end.x, wall.end.y)
        if a != b:
            lines.append(LineString([a, b]))
    for room in view.rooms.values():
        poly = polygon_from_room(room)
        if not poly.is_empty:
            lines.append(LineString(poly.exterior.coords))
    for div in view.dividers.values():
        a = (div.start.x, div.start.y)
        b = (div.end.x, div.end.y)
        if a != b:
            lines.append(LineString([a, b]))
    if len(lines) < 3:
        return []

    noded = unary_union(lines)
    polys_geom, *_ = polygonize_full(noded)
    candidates = _polygon_list(polys_geom)
    if not candidates:
        return []

    div_line = LineString([(new_divider.start.x, new_divider.start.y), (new_divider.end.x, new_divider.end.y)])
    existing_polys = [polygon_from_room(r) for r in view.rooms.values()]
    created: list[str] = []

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
