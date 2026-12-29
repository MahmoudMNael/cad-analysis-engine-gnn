"""Object completion (merge/attach DXF strokes) and creation from drawing entities."""

from __future__ import annotations

from collections.abc import Sequence

from packages.common.errors import InvalidTargetError
from packages.common.hashing import stable_hash
from packages.contracts.dto.common import BBoxDto
from packages.contracts.dto.layout import DrawingEntityDto, LayoutDto, ObjectDto
from packages.views.models import MutableView, bbox_from_strokes, bbox_midpoint


def _drawing_entity_map(physical_layout: LayoutDto) -> dict[str, DrawingEntityDto]:
    return {ent.id: ent for ent in physical_layout.drawing_entities}


def _clean_entity_ids(raw: object) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        eid = str(item)
        if eid and eid not in seen:
            seen.add(eid)
            out.append(eid)
    return out


def merge_objects(
    view: MutableView,
    physical_layout: LayoutDto,
    target_ids: Sequence[str],
    drawing_entity_ids: Sequence[str] = (),
) -> ObjectDto:
    members: list[ObjectDto] = []
    seen_objs: set[str] = set()
    for oid in target_ids:
        obj = view.objects.get(oid)
        if obj is None or obj.id in seen_objs:
            continue
        seen_objs.add(obj.id)
        members.append(obj)
    if not members:
        raise InvalidTargetError("merge_objects requires at least one existing object id")

    ent_map = _drawing_entity_map(physical_layout)
    extra_ents: list[DrawingEntityDto] = []
    seen_ents: set[str] = set()
    for eid in drawing_entity_ids:
        ent = ent_map.get(eid)
        if ent is None or ent.id in seen_ents:
            continue
        seen_ents.add(ent.id)
        extra_ents.append(ent)

    if len(members) < 2 and not extra_ents:
        raise InvalidTargetError("merge_objects requires at least two objects or one drawing entity")

    base = members[0]
    strokes = [list(s) for s in base.strokes]
    source_ids = set(base.source_entity_ids)
    confs = [base.confidence]

    for other in members[1:]:
        strokes.extend(list(s) for s in other.strokes)
        source_ids.update(other.source_entity_ids)
        confs.append(other.confidence)
        view.objects.pop(other.id, None)

    for ent in extra_ents:
        if ent.id in source_ids:
            continue
        strokes.extend(list(s) for s in ent.strokes)
        source_ids.add(ent.id)

    resolved_bbox = bbox_from_strokes(strokes, fallback=base.bbox)
    if resolved_bbox is None:
        resolved_bbox = BBoxDto(
            min_x=base.center.x, min_y=base.center.y, max_x=base.center.x, max_y=base.center.y
        )
    center = bbox_midpoint(resolved_bbox, strokes, base.center)
    merged = ObjectDto(
        id=base.id,
        kind=base.kind,
        center=center,
        bbox=resolved_bbox,
        strokes=strokes,
        layer=base.layer,
        block_name=base.block_name,
        room_id=None,
        room_ids=[],
        source_entity_ids=sorted(source_ids),
        confidence=max(confs),
    )
    view.objects[merged.id] = merged
    return merged


def create_object_from_entities(
    view: MutableView,
    physical_layout: LayoutDto,
    drawing_entity_ids: Sequence[str],
    *,
    kind: str = "furniture",
    layer: str | None = None,
    block_name: str | None = None,
) -> ObjectDto:
    ent_map = _drawing_entity_map(physical_layout)
    chosen: list[DrawingEntityDto] = []
    seen: set[str] = set()
    for eid in drawing_entity_ids:
        ent = ent_map.get(eid)
        if ent is None or ent.id in seen:
            continue
        seen.add(ent.id)
        chosen.append(ent)
    if not chosen:
        raise InvalidTargetError("create_object requires at least one valid drawing_entity_id")

    strokes = [list(s) for ent in chosen for s in ent.strokes]
    resolved_bbox = bbox_from_strokes(strokes)
    if resolved_bbox is None:
        raise InvalidTargetError("selected drawing entities have no stroke geometry")
    center = bbox_midpoint(resolved_bbox, strokes)
    member_ids = sorted(ent.id for ent in chosen)
    obj_id = stable_hash("user_object", [(center.x, center.y)], {"members": ",".join(member_ids)})
    primary = chosen[0]
    obj = ObjectDto(
        id=obj_id,
        kind=str(kind or "furniture"),
        center=center,
        bbox=resolved_bbox,
        strokes=strokes,
        layer=layer if layer is not None else primary.layer,
        block_name=block_name if block_name is not None else primary.block_name,
        room_id=None,
        room_ids=[],
        source_entity_ids=member_ids,
        confidence=1.0,
    )
    view.objects[obj.id] = obj
    return obj


def parse_drawing_entity_ids(payload: dict) -> list[str]:
    return _clean_entity_ids(payload.get("drawing_entity_ids"))
