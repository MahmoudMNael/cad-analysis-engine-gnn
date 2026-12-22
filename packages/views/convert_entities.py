"""Three-way entity conversions between rooms, objects, and fixtures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from packages.common.hashing import stable_hash
from packages.contracts.dto.common import BBoxDto, PointDto
from packages.contracts.dto.layout import FixtureDto, ObjectDto, RoomDto
from packages.contracts.enums import FeedbackAction
from packages.views.models import (
    MutableView,
    bbox_from_strokes,
    bbox_midpoint,
    derived_room_id,
    polygon_from_strokes,
    room_from_polygon,
    strokes_from_room,
)

CONVERSION_MAP: dict[str, tuple[str, str]] = {
    FeedbackAction.ROOM_TO_OBJECT.value: ("room", "object"),
    FeedbackAction.OBJECT_TO_ROOM.value: ("object", "room"),
    FeedbackAction.OBJECT_TO_FIXTURE.value: ("object", "fixture"),
    FeedbackAction.FIXTURE_TO_OBJECT.value: ("fixture", "object"),
    FeedbackAction.ROOM_TO_FIXTURE.value: ("room", "fixture"),
    FeedbackAction.FIXTURE_TO_ROOM.value: ("fixture", "room"),
}


def _converted_id(target_kind: str, source_id: str, point: PointDto) -> str:
    return stable_hash(f"converted_{target_kind}", [(point.x, point.y)], {"source_id": source_id})


def _extract_source(
    view: MutableView,
    source_kind: str,
    target_id: str,
) -> tuple[str, list[list[PointDto]], BBoxDto | None, PointDto, str | None, str | None, float, str | None] | None:
    if source_kind == "room":
        room = view.rooms.get(target_id)
        if room is None:
            return None
        strokes = strokes_from_room(room)
        return (room.id, strokes, room.bbox, room.center, None, None, room.confidence, room.name)
    if source_kind == "object":
        obj = view.objects.get(target_id)
        if obj is None:
            return None
        return (obj.id, [list(s) for s in obj.strokes], obj.bbox, obj.center, obj.layer, obj.block_name, obj.confidence, None)
    if source_kind == "fixture":
        fix = view.fixtures.get(target_id)
        if fix is None:
            return None
        return (fix.id, [list(s) for s in fix.strokes], fix.bbox, fix.midpoint, fix.layer, fix.block_name, fix.confidence, None)
    return None


def _pop_source(view: MutableView, source_kind: str, source_id: str) -> None:
    if source_kind == "room":
        view.rooms.pop(source_id, None)
    elif source_kind == "object":
        view.objects.pop(source_id, None)
    elif source_kind == "fixture":
        view.fixtures.pop(source_id, None)


def convert_entities(
    view: MutableView,
    action: str,
    target_ids: Sequence[str],
    payload: Mapping[str, Any] | None = None,
) -> list[str]:
    pair = CONVERSION_MAP.get(action)
    if pair is None:
        return []
    source_kind, target_kind = pair
    opts = payload or {}
    created: list[str] = []
    for tid in target_ids:
        extracted = _extract_source(view, source_kind, tid)
        if extracted is None:
            continue
        source_id, strokes, bbox, center, layer, block_name, confidence, name = extracted
        resolved_bbox = bbox or bbox_from_strokes(strokes)
        midpoint = bbox_midpoint(resolved_bbox, strokes, center)
        new_id = _converted_id(target_kind, source_id, midpoint)

        if target_kind == "fixture":
            view.fixtures[new_id] = FixtureDto(
                id=new_id,
                midpoint=midpoint,
                bbox=resolved_bbox,
                strokes=strokes,
                layer=str(opts["layer"]) if opts.get("layer") is not None else layer,
                block_name=str(opts["block_name"]) if opts.get("block_name") is not None else block_name,
                room_id=None,
                confidence=confidence,
            )
        elif target_kind == "object":
            obj_bbox = resolved_bbox or BBoxDto(
                min_x=midpoint.x, min_y=midpoint.y, max_x=midpoint.x, max_y=midpoint.y
            )
            view.objects[new_id] = ObjectDto(
                id=new_id,
                kind=str(opts.get("kind") or "furniture"),
                center=midpoint,
                bbox=obj_bbox,
                strokes=strokes,
                layer=str(opts["layer"]) if opts.get("layer") is not None else layer,
                block_name=str(opts["block_name"]) if opts.get("block_name") is not None else block_name,
                room_id=None,
                confidence=confidence,
            )
        elif target_kind == "room":
            polygon = polygon_from_strokes(strokes, resolved_bbox)
            if polygon is None:
                continue
            room_id = derived_room_id(polygon, source_id, action)
            view.rooms[room_id] = room_from_polygon(
                polygon,
                room_id=room_id,
                kind=str(opts.get("kind") or "indoor"),
                confidence=confidence,
                physical_room_id=None,
                parent_room_id=source_id,
                name=str(opts["name"]).strip() if isinstance(opts.get("name"), str) and opts["name"].strip() else name,
            )
            new_id = room_id
        else:
            continue

        _pop_source(view, source_kind, source_id)
        created.append(new_id)
    return created
