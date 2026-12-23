from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import LineString, Polygon, box as shapely_box
from shapely.ops import polygonize_full, unary_union
from shapely.validation import make_valid

from packages.common.geometry import bbox_tuple, canonicalize_polygon_coords, canonicalize_unordered_pair
from packages.common.hashing import stable_hash
from packages.common.spatial_index import SpatialIndex, expand_bounds
from packages.contracts.dto.common import BBoxDto, PointDto
from packages.contracts.dto.layout import (
    DimensionsDto,
    FaceDto,
    FixtureDto,
    ObjectDto,
    RoomDto,
    VirtualDividerDto,
)
from packages.contracts.enums import FeedbackAction

COORD_PRECISION = 6
OBJECT_TOLERANCE_M = 0.05


@dataclass(frozen=True)
class ViewEvent:
    event_id: str
    sequence: int
    action: FeedbackAction | str
    target_ids: tuple[str, ...]
    payload: Mapping[str, Any]
    layout_rev: int
    retracted_by_event_id: str | None = None
    actor: str = "user"

    @property
    def action_value(self) -> str:
        if isinstance(self.action, FeedbackAction):
            return self.action.value
        return str(self.action)


def coerce_event(item: Any) -> ViewEvent:
    if isinstance(item, ViewEvent):
        return item
    if hasattr(item, "model_dump"):
        data = item.model_dump()
        event_id = str(data.get("event_id") or data.get("id") or "")
        return ViewEvent(
            event_id=event_id,
            sequence=int(data.get("sequence") or 0),
            action=data.get("action") or "",
            target_ids=tuple(str(x) for x in (data.get("target_ids") or ())),
            payload=dict(data.get("payload") or data.get("payload_json") or {}),
            layout_rev=int(data.get("layout_rev") or 0),
            retracted_by_event_id=data.get("retracted_by_event_id"),
            actor=str(data.get("actor") or "user"),
        )
    data = dict(item)
    return ViewEvent(
        event_id=str(data.get("event_id") or data.get("id") or ""),
        sequence=int(data.get("sequence") or 0),
        action=data.get("action") or "",
        target_ids=tuple(str(x) for x in (data.get("target_ids") or ())),
        payload=dict(data.get("payload") or data.get("payload_json") or {}),
        layout_rev=int(data.get("layout_rev") or 0),
        retracted_by_event_id=data.get("retracted_by_event_id"),
        actor=str(data.get("actor") or "user"),
    )


def polygon_from_room(room: RoomDto) -> Polygon:
    coords = [(p.x, p.y) for p in room.boundary]
    if coords[0] != coords[-1]:
        coords = [*coords, coords[0]]
    return Polygon(coords)


def polygon_from_face(face: FaceDto) -> Polygon:
    coords = [(p.x, p.y) for p in face.boundary]
    if coords[0] != coords[-1]:
        coords = [*coords, coords[0]]
    return Polygon(coords)


def ring_points(polygon: Polygon) -> list[PointDto]:
    coords = list(polygon.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return [PointDto(x=float(x), y=float(y)) for x, y, *_ in coords]


def strokes_from_room(room: RoomDto) -> list[list[PointDto]]:
    pts = [p.model_copy(deep=True) for p in room.boundary]
    if len(pts) >= 2 and (pts[0].x != pts[-1].x or pts[0].y != pts[-1].y):
        pts.append(pts[0].model_copy(deep=True))
    return [pts] if len(pts) >= 3 else []


def bbox_from_strokes(
    strokes: Sequence[Sequence[PointDto]],
    fallback: BBoxDto | None = None,
) -> BBoxDto | None:
    xs = [p.x for stroke in strokes for p in stroke]
    ys = [p.y for stroke in strokes for p in stroke]
    if not xs or not ys:
        return fallback.model_copy(deep=True) if fallback is not None else None
    return BBoxDto(min_x=min(xs), min_y=min(ys), max_x=max(xs), max_y=max(ys))


def bbox_midpoint(
    bbox: BBoxDto | None,
    strokes: Sequence[Sequence[PointDto]] = (),
    fallback: PointDto | None = None,
) -> PointDto:
    box = bbox or bbox_from_strokes(strokes)
    if box is not None:
        return PointDto(x=(box.min_x + box.max_x) * 0.5, y=(box.min_y + box.max_y) * 0.5)
    if fallback is not None:
        return fallback.model_copy(deep=True)
    return PointDto(x=0.0, y=0.0)


def _best_polygon(geom: Any) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Polygon" and geom.area > 1e-9:
        return geom
    if geom.geom_type in {"MultiPolygon", "GeometryCollection"}:
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 1e-9]
        if polys:
            return max(polys, key=lambda p: p.area)
    return None


def polygon_from_strokes(
    strokes: Sequence[Sequence[PointDto]],
    bbox: BBoxDto | None = None,
) -> Polygon | None:
    """Reconstruct a valid positive-area polygon from strokes, with bbox fallback."""
    lines = [
        LineString([(p.x, p.y) for p in stroke])
        for stroke in strokes
        if len(stroke) >= 2
    ]
    if lines:
        noded = unary_union(lines)
        polys, *_ = polygonize_full(noded)
        best = _best_polygon(polys)
        if best is not None:
            return _best_polygon(make_valid(best)) or best

        # Try closing single/combined open ring
        pts: list[tuple[float, float]] = [(p.x, p.y) for stroke in strokes for p in stroke]
        if len(pts) >= 3:
            ring = list(pts)
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            poly = _best_polygon(make_valid(Polygon(ring)))
            if poly is not None:
                return poly
            hull = _best_polygon(make_valid(noded.convex_hull))
            if hull is not None:
                return hull

    box = bbox or bbox_from_strokes(strokes)
    if box is not None and box.max_x > box.min_x and box.max_y > box.min_y:
        return shapely_box(box.min_x, box.min_y, box.max_x, box.max_y)
    return None


def room_from_polygon(
    polygon: Polygon,
    *,
    room_id: str,
    kind: str,
    confidence: float,
    physical_room_id: str | None,
    parent_room_id: str | None,
    name: str | None = None,
    selectable: bool = True,
    neighbor_ids: Sequence[str] = (),
    door_ids: Sequence[str] = (),
    window_ids: Sequence[str] = (),
    object_ids: Sequence[str] = (),
    fixture_ids: Sequence[str] = (),
) -> RoomDto:
    minx, miny, maxx, maxy = bbox_tuple(polygon)
    centroid = polygon.centroid
    return RoomDto(
        id=room_id,
        boundary=ring_points(polygon),
        area_m2=float(polygon.area),
        area_net_m2=float(polygon.area),
        area_gross_m2=float(polygon.area),
        center=PointDto(x=float(centroid.x), y=float(centroid.y)),
        perimeter_m=float(polygon.length),
        bbox=BBoxDto(min_x=minx, min_y=miny, max_x=maxx, max_y=maxy),
        confidence=confidence,
        name=name,
        kind=kind,
        selectable=selectable,
        neighbor_ids=list(neighbor_ids),
        door_ids=list(door_ids),
        window_ids=list(window_ids),
        object_ids=list(object_ids),
        fixture_ids=list(fixture_ids),
        physical_room_id=physical_room_id,
        parent_room_id=parent_room_id,
        dimensions=DimensionsDto(
            width_m=max(maxx - minx, 0.0),
            length_m=max(maxy - miny, 0.0),
        ),
    )


def derived_room_id(polygon: Polygon, parent_id: str, kind: str) -> str:
    coords = canonicalize_polygon_coords(list(polygon.exterior.coords), COORD_PRECISION)
    return stable_hash("derived_room", coords, {"parent": parent_id, "kind": kind})


def divider_id(start: tuple[float, float], end: tuple[float, float]) -> str:
    pair = canonicalize_unordered_pair(start, end, COORD_PRECISION)
    return stable_hash("virtual_divider", pair, {})


def make_divider(start: tuple[float, float], end: tuple[float, float]) -> VirtualDividerDto:
    return VirtualDividerDto(
        id=divider_id(start, end),
        start=PointDto(x=float(start[0]), y=float(start[1])),
        end=PointDto(x=float(end[0]), y=float(end[1])),
    )


def payload_point_pair(payload: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if "start_x" in payload and "end_x" in payload:
        return (
            (float(payload["start_x"]), float(payload["start_y"])),
            (float(payload["end_x"]), float(payload["end_y"])),
        )
    start = payload.get("start")
    end = payload.get("end")
    if isinstance(start, Mapping) and isinstance(end, Mapping):
        return (
            (float(start["x"]), float(start["y"])),
            (float(end["x"]), float(end["y"])),
        )
    node_a = payload.get("node_a_point")
    node_b = payload.get("node_b_point")
    if isinstance(node_a, Sequence) and isinstance(node_b, Sequence) and len(node_a) >= 2 and len(node_b) >= 2:
        return ((float(node_a[0]), float(node_a[1])), (float(node_b[0]), float(node_b[1])))
    return None


def recompute_neighbors(rooms: Sequence[RoomDto]) -> list[RoomDto]:
    boundaries = [polygon_from_room(room).boundary for room in rooms]
    buffered = [boundary.buffer(1e-4) for boundary in boundaries]
    index = SpatialIndex.build([(room.id, boundary) for room, boundary in zip(rooms, boundaries)])
    by_index = {room.id: j for j, room in enumerate(rooms)}
    neighbor_map: dict[str, list[str]] = {room.id: [] for room in rooms}
    for i, a in enumerate(rooms):
        for hit_id in index.query(expand_bounds(boundaries[i], 1e-4)):
            j = by_index[hit_id]
            if j <= i:
                continue
            if boundaries[i].intersects(buffered[j]):
                b = rooms[j]
                neighbor_map[a.id].append(b.id)
                neighbor_map[b.id].append(a.id)
    updated: list[RoomDto] = []
    for room in rooms:
        dumped = room.model_dump()
        dumped["neighbor_ids"] = sorted(neighbor_map[room.id])
        updated.append(RoomDto.model_validate(dumped))
    return updated


@dataclass
class MutableView:
    rooms: dict[str, RoomDto] = field(default_factory=dict)
    objects: dict[str, ObjectDto] = field(default_factory=dict)
    fixtures: dict[str, FixtureDto] = field(default_factory=dict)
    dividers: dict[str, VirtualDividerDto] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
