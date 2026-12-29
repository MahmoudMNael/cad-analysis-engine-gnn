"""Pure derived-view reducer. Never mutates detector snapshot objects."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from packages.common.spatial_index import SpatialIndex, expand_bounds
from packages.contracts.dto.common import PointDto
from packages.contracts.dto.layout import FixtureDto, LayoutDto, ObjectDto, RoomDto, TextDto
from packages.contracts.enums import FeedbackAction
from packages.views.convert_entities import CONVERSION_MAP, convert_entities
from packages.views.create_room import (
    close_rooms_from_dividers,
    create_room_from_boundary,
    parse_boundary_points,
)
from packages.views.delete import delete_room
from packages.views.edit_objects import (
    create_object_from_entities,
    merge_objects,
    parse_drawing_entity_ids,
)
from packages.views.merge import merge_rooms
from packages.views.models import (
    OBJECT_TOLERANCE_M,
    MutableView,
    coerce_event,
    make_divider,
    payload_point_pair,
    polygon_from_room,
    recompute_neighbors,
)
from packages.views.restore import restore_face
from packages.views.split import split_room


def reduce_view(physical_layout: LayoutDto, events: Sequence[Any]) -> LayoutDto:
    physical_rooms = [room.model_copy(deep=True) for room in physical_layout.physical_rooms]
    view = MutableView(
        rooms={room.id: room.model_copy(deep=True) for room in physical_rooms},
        objects={
            obj.id: obj.model_copy(deep=True)
            for obj in (*physical_layout.objects, *physical_layout.unassigned_objects)
        },
        fixtures={
            fix.id: fix.model_copy(deep=True)
            for fix in (*physical_layout.fixtures, *physical_layout.unassigned_fixtures)
        },
    )
    parsed = [coerce_event(item) for item in events]
    layout_rev = 0
    for event in parsed:
        layout_rev = max(layout_rev, event.layout_rev)
        if event.retracted_by_event_id:
            continue
        action = event.action_value
        if action == FeedbackAction.UNDO.value:
            continue
        if action == FeedbackAction.DELETE_ROOM.value:
            delete_room(view, event.target_ids)
        elif action == FeedbackAction.RESTORE_FACE.value:
            restore_face(
                view,
                event.target_ids,
                physical_rooms=physical_rooms,
                payload=dict(event.payload),
            )
        elif action == FeedbackAction.MERGE_ROOMS.value:
            merge_rooms(view, event.target_ids)
        elif action == FeedbackAction.SPLIT.value:
            # Legacy replay support only; new SPLIT submissions are disabled in validate.py.
            pair = payload_point_pair(event.payload)
            if pair is not None:
                split_room(view, pair[0], pair[1], event.target_ids or None)
        elif action in {FeedbackAction.DRAW_WALL.value, FeedbackAction.CONNECT_NODES.value}:
            pair = payload_point_pair(event.payload)
            if pair is not None:
                divider = make_divider(pair[0], pair[1])
                view.dividers[divider.id] = divider
                close_rooms_from_dividers(view, physical_layout, divider)
        elif action == FeedbackAction.CREATE_ROOM.value:
            pts = parse_boundary_points(dict(event.payload))
            create_room_from_boundary(
                view,
                pts,
                name=event.payload.get("name"),
                kind=str(event.payload.get("kind") or "indoor"),
            )
        elif action == FeedbackAction.RENAME_ROOM.value:
            name = event.payload.get("name")
            if isinstance(name, str) and name.strip():
                cleaned = name.strip()
                for room_id in event.target_ids:
                    room = view.rooms.get(room_id)
                    if room is None:
                        continue
                    dumped = room.model_dump()
                    dumped["name"] = cleaned
                    view.rooms[room_id] = RoomDto.model_validate(dumped)
                    view.names[room_id] = cleaned
        elif action == FeedbackAction.MERGE_OBJECTS.value:
            merge_objects(
                view,
                physical_layout,
                event.target_ids,
                parse_drawing_entity_ids(dict(event.payload)),
            )
        elif action == FeedbackAction.CREATE_OBJECT.value:
            create_object_from_entities(
                view,
                physical_layout,
                parse_drawing_entity_ids(dict(event.payload)),
                kind=str(event.payload.get("kind") or "furniture"),
                layer=event.payload.get("layer"),
                block_name=event.payload.get("block_name"),
            )
        elif action in CONVERSION_MAP:
            convert_entities(view, action, event.target_ids, dict(event.payload))
        elif action in {FeedbackAction.ACCEPT.value, FeedbackAction.MARK_ENTITY.value}:
            continue

    rooms = recompute_neighbors(list(view.rooms.values()))
    rooms = _apply_names(rooms, view.names)
    objects, unassigned = _reassign_objects(list(view.objects.values()), rooms)
    fixtures, unassigned_fixtures = _reassign_fixtures(list(view.fixtures.values()), rooms)
    texts = _reassign_texts(physical_layout, rooms)
    dumped = physical_layout.model_dump()
    dumped["physical_rooms"] = [room.model_dump() for room in physical_rooms]
    dumped["rooms"] = [room.model_dump() for room in rooms]
    dumped["virtual_dividers"] = [d.model_dump() for d in view.dividers.values()]
    dumped["objects"] = [o.model_dump() for o in objects]
    dumped["unassigned_objects"] = [o.model_dump() for o in unassigned]
    dumped["fixtures"] = [f.model_dump() for f in fixtures]
    dumped["unassigned_fixtures"] = [f.model_dump() for f in unassigned_fixtures]
    dumped["texts"] = [t.model_dump() for t in texts]
    dumped["meta"]["layout_rev"] = layout_rev
    return LayoutDto.model_validate(dumped)


def _apply_names(rooms: list[RoomDto], names: dict[str, str]) -> list[RoomDto]:
    if not names:
        return rooms
    out: list[RoomDto] = []
    for room in rooms:
        if room.id in names:
            dumped = room.model_dump()
            dumped["name"] = names[room.id]
            out.append(RoomDto.model_validate(dumped))
        else:
            out.append(room)
    return out


def _probe_points(x: float, y: float, strokes: Sequence[Sequence[PointDto]] = ()) -> list[Point]:
    pts = [Point(x, y)]
    for stroke in strokes:
        if not stroke:
            continue
        mid = stroke[len(stroke) // 2]
        pts.append(Point(mid.x, mid.y))
        pts.append(Point(stroke[0].x, stroke[0].y))
    return pts


def _room_assignment_index(
    rooms: list[RoomDto],
) -> tuple[list[str], dict[str, tuple[Polygon, BaseGeometry]], SpatialIndex]:
    ids = [room.id for room in rooms]
    geoms = [polygon_from_room(room) for room in rooms]
    by_id = {room_id: (geom, geom.buffer(OBJECT_TOLERANCE_M)) for room_id, geom in zip(ids, geoms)}
    return ids, by_id, SpatialIndex.build(list(zip(ids, geoms)))


def _containing_room_ids(
    room_ids: Sequence[str],
    by_id: dict[str, tuple[Polygon, BaseGeometry]],
    index: SpatialIndex,
    x: float,
    y: float,
    strokes: Sequence[Sequence[PointDto]] = (),
) -> list[str]:
    matched: list[str] = []
    seen: set[str] = set()
    for pt in _probe_points(x, y, strokes):
        hits = set(index.query(expand_bounds(pt, OBJECT_TOLERANCE_M)))
        for room_id in room_ids:
            if room_id not in hits or room_id in seen:
                continue
            geom, buffered = by_id[room_id]
            if geom.contains(pt) or buffered.contains(pt):
                seen.add(room_id)
                matched.append(room_id)
    return matched


def _containing_room_id(
    room_ids: Sequence[str],
    by_id: dict[str, tuple[Polygon, BaseGeometry]],
    index: SpatialIndex,
    x: float,
    y: float,
    strokes: Sequence[Sequence[PointDto]] = (),
) -> str | None:
    hits = _containing_room_ids(room_ids, by_id, index, x, y, strokes)
    return hits[0] if hits else None


def _reassign_objects(
    combined: list[ObjectDto],
    rooms: list[RoomDto],
) -> tuple[list[ObjectDto], list[ObjectDto]]:
    assigned: list[ObjectDto] = []
    unassigned: list[ObjectDto] = []
    room_objects: dict[str, list[str]] = {room.id: [] for room in rooms}
    room_ids, by_id, index = _room_assignment_index(rooms)
    for obj in combined:
        matched_rooms = _containing_room_ids(room_ids, by_id, index, obj.center.x, obj.center.y, obj.strokes)
        dumped = obj.model_dump()
        dumped["room_id"] = matched_rooms[0] if matched_rooms else None
        dumped["room_ids"] = matched_rooms
        updated = ObjectDto.model_validate(dumped)
        if not matched_rooms:
            unassigned.append(updated)
        else:
            assigned.append(updated)
            for rid in matched_rooms:
                room_objects[rid].append(updated.id)
    relocated: list[RoomDto] = []
    for room in rooms:
        dumped = room.model_dump()
        dumped["object_ids"] = room_objects.get(room.id, [])
        relocated.append(RoomDto.model_validate(dumped))
    rooms[:] = relocated
    return assigned, unassigned


def _reassign_fixtures(
    combined: list[FixtureDto],
    rooms: list[RoomDto],
) -> tuple[list[FixtureDto], list[FixtureDto]]:
    assigned: list[FixtureDto] = []
    unassigned: list[FixtureDto] = []
    room_fixtures: dict[str, list[str]] = {room.id: [] for room in rooms}
    room_ids, by_id, index = _room_assignment_index(rooms)
    for fix in combined:
        matched_rooms = _containing_room_ids(
            room_ids, by_id, index, fix.midpoint.x, fix.midpoint.y, fix.strokes
        )
        dumped = fix.model_dump()
        dumped["room_id"] = matched_rooms[0] if matched_rooms else None
        dumped["room_ids"] = matched_rooms
        updated = FixtureDto.model_validate(dumped)
        if not matched_rooms:
            unassigned.append(updated)
        else:
            assigned.append(updated)
            for rid in matched_rooms:
                room_fixtures[rid].append(updated.id)
    relocated: list[RoomDto] = []
    for room in rooms:
        dumped = room.model_dump()
        dumped["fixture_ids"] = room_fixtures.get(room.id, [])
        relocated.append(RoomDto.model_validate(dumped))
    rooms[:] = relocated
    return assigned, unassigned


def _reassign_texts(physical_layout: LayoutDto, rooms: list[RoomDto]) -> list[TextDto]:
    out: list[TextDto] = []
    room_ids, by_id, index = _room_assignment_index(rooms)
    for text in physical_layout.texts:
        dumped = text.model_dump()
        dumped["room_id"] = _containing_room_id(
            room_ids, by_id, index, text.position.x, text.position.y
        )
        out.append(TextDto.model_validate(dumped))
    return out
