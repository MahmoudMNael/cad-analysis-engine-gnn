from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from shapely.geometry import Point, Polygon, box as shapely_box
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize, unary_union

from packages.assemble.rooms import PhysicalRoom
from packages.common.configuration import Settings
from packages.common.hashing import stable_hash
from packages.common.spatial_index import SpatialIndex, expand_bounds
from packages.contracts.enums import EntityClass
from packages.ingest.models import Primitive
from packages.models_nn.common import EntityScore

_BLOCK_CLUSTER_GAP_M = 0.20
_LOOSE_CLUSTER_GAP_M = 0.08
_NON_OBJECT_CLASSES = {
    EntityClass.TEXT.value,
    EntityClass.DIM.value,
    EntityClass.HATCH.value,
}


@dataclass(frozen=True)
class PlacedObject:
    id: str
    kind: str
    geometry: BaseGeometry
    center: tuple[float, float]
    bbox: tuple[float, float, float, float]
    layer: str | None
    block_name: str | None
    room_id: str | None
    confidence: float
    strokes: tuple[tuple[tuple[float, float], ...], ...] = ()
    primitive_ids: tuple[str, ...] = ()
    room_ids: tuple[str, ...] = ()


def assemble_objects(
    primitives: tuple[Primitive, ...],
    scores: dict[str, EntityScore],
    rooms: tuple[PhysicalRoom, ...],
    settings: Settings,
) -> tuple[tuple[PlacedObject, ...], tuple[PlacedObject, ...], tuple[PhysicalRoom, ...]]:
    furniture_ids: set[str] = set()
    furniture_insert_ids: set[str] = set()
    for prim in primitives:
        role = settings.layer_role(prim.layer)
        if role == "fixture":
            continue
        score = scores.get(prim.id)
        is_furniture = False
        if role == "object" and prim.kind.value != "text" and not prim.attributes.get("measurement"):
            is_furniture = True
        elif score and score.predicted_class == EntityClass.FURNITURE.value:
            is_furniture = True
        elif prim.block_name and (score is None or score.predicted_class not in {
            EntityClass.WALL.value,
            EntityClass.OPENING.value,
            EntityClass.TEXT.value,
            EntityClass.DIM.value,
            EntityClass.HATCH.value,
        }):
            is_furniture = True
        if is_furniture:
            furniture_ids.add(prim.id)
            iid = prim.attributes.get("insert_id")
            if iid:
                furniture_insert_ids.add(str(iid))

    furniture: list[Primitive] = []
    for prim in primitives:
        if prim.id in furniture_ids:
            furniture.append(prim)
            continue
        iid = prim.attributes.get("insert_id")
        if iid and str(iid) in furniture_insert_ids:
            score = scores.get(prim.id)
            if score is None or score.predicted_class not in _NON_OBJECT_CLASSES:
                furniture.append(prim)

    assigned: list[PlacedObject] = []
    unassigned: list[PlacedObject] = []
    room_index = SpatialIndex.build([(r.id, r.geometry) for r in rooms])
    tol = settings.object_assignment_tolerance_m
    for group in _cluster_furniture(furniture):
        obj = _placed_from_group(group, scores)
        probes = [Point(obj.center[0], obj.center[1])]
        for stroke in obj.strokes:
            if not stroke:
                continue
            mid = stroke[len(stroke) // 2]
            probes.append(Point(mid[0], mid[1]))
            probes.append(Point(stroke[0][0], stroke[0][1]))
        matched_ids: list[str] = []
        seen_rooms: set[str] = set()
        for probe in probes:
            hits = set(room_index.query(expand_bounds(probe, tol)))
            for room in rooms:
                if room.id not in hits or room.id in seen_rooms:
                    continue
                if room.geometry.buffer(tol).contains(probe):
                    seen_rooms.add(room.id)
                    matched_ids.append(room.id)
        room_ids = tuple(matched_ids)
        room_id = room_ids[0] if room_ids else None
        obj = PlacedObject(
            id=obj.id,
            kind=obj.kind,
            geometry=obj.geometry,
            center=obj.center,
            bbox=obj.bbox,
            layer=obj.layer,
            block_name=obj.block_name,
            room_id=room_id,
            confidence=obj.confidence,
            strokes=obj.strokes,
            primitive_ids=obj.primitive_ids,
            room_ids=room_ids,
        )
        if room_ids:
            assigned.append(obj)
        else:
            unassigned.append(obj)
    rooms_updated = []
    by_room: dict[str, list[str]] = {}
    for obj in assigned:
        for rid in obj.room_ids:
            by_room.setdefault(rid, []).append(obj.id)
    for room in rooms:
        rooms_updated.append(
            PhysicalRoom(
                id=room.id,
                face_id=room.face_id,
                geometry=room.geometry,
                area_m2=room.area_m2,
                perimeter_m=room.perimeter_m,
                center=room.center,
                bbox=room.bbox,
                confidence=room.confidence,
                kind=room.kind,
                neighbor_ids=room.neighbor_ids,
                door_ids=room.door_ids,
                window_ids=room.window_ids,
                object_ids=tuple(by_room.get(room.id, [])),
                name=room.name,
            )
        )
    return tuple(assigned), tuple(unassigned), tuple(rooms_updated)


def assemble_fixtures(
    primitives: tuple[Primitive, ...],
    scores: dict[str, EntityScore],
    rooms: tuple[PhysicalRoom, ...],
    settings: Settings,
) -> tuple[tuple[PlacedObject, ...], tuple[PlacedObject, ...]]:
    members = [
        prim
        for prim in primitives
        if settings.layer_role(prim.layer) == "fixture"
        and prim.kind.value != "text"
        and not prim.attributes.get("measurement")
    ]
    assigned: list[PlacedObject] = []
    unassigned: list[PlacedObject] = []
    room_index = SpatialIndex.build([(r.id, r.geometry) for r in rooms])
    tol = settings.object_assignment_tolerance_m
    for group in _cluster_fixtures(members):
        item = _placed_from_group(group, scores)
        probes = [Point(item.center[0], item.center[1])]
        for stroke in item.strokes:
            if not stroke:
                continue
            mid = stroke[len(stroke) // 2]
            probes.append(Point(mid[0], mid[1]))
            probes.append(Point(stroke[0][0], stroke[0][1]))
        matched_ids: list[str] = []
        seen_rooms: set[str] = set()
        for probe in probes:
            hits = set(room_index.query(expand_bounds(probe, tol)))
            for room in rooms:
                if room.id not in hits or room.id in seen_rooms:
                    continue
                if room.geometry.buffer(tol).contains(probe):
                    seen_rooms.add(room.id)
                    matched_ids.append(room.id)
        room_ids = tuple(matched_ids)
        item = PlacedObject(
            id=item.id,
            kind=item.kind,
            geometry=item.geometry,
            center=item.center,
            bbox=item.bbox,
            layer=item.layer,
            block_name=item.block_name,
            room_id=room_ids[0] if room_ids else None,
            confidence=item.confidence,
            strokes=item.strokes,
            primitive_ids=item.primitive_ids,
            room_ids=room_ids,
        )
        if room_ids:
            assigned.append(item)
        else:
            unassigned.append(item)
    return tuple(assigned), tuple(unassigned)


def _cluster_furniture(primitives: list[Primitive]) -> list[list[Primitive]]:
    if not primitives:
        return []
    groups: list[list[Primitive]] = []
    by_insert: dict[str, list[Primitive]] = defaultdict(list)
    by_block: dict[str, list[Primitive]] = defaultdict(list)
    loose: list[Primitive] = []
    for prim in primitives:
        iid = prim.attributes.get("insert_id")
        if iid:
            by_insert[str(iid)].append(prim)
        elif prim.block_name:
            by_block[prim.block_name].append(prim)
        else:
            loose.append(prim)
    groups.extend(by_insert.values())
    for members in by_block.values():
        groups.extend(_cluster_nearby(members, _BLOCK_CLUSTER_GAP_M))
    if loose:
        groups.extend(_cluster_nearby(loose, _LOOSE_CLUSTER_GAP_M))
    return groups


def _cluster_fixtures(primitives: list[Primitive]) -> list[list[Primitive]]:
    if not primitives:
        return []
    by_insert: dict[str, list[Primitive]] = defaultdict(list)
    rest: list[Primitive] = []
    for prim in primitives:
        iid = prim.attributes.get("insert_id")
        if iid:
            by_insert[str(iid)].append(prim)
        else:
            rest.append(prim)
    groups = list(by_insert.values())
    if rest:
        groups.extend(_group_fixture_loops(rest))
    return groups


def _group_fixture_loops(primitives: list[Primitive]) -> list[list[Primitive]]:
    lines = [prim.geometry for prim in primitives if prim.geometry is not None and not prim.geometry.is_empty]
    if not lines:
        return []
    polys = [poly for poly in polygonize(unary_union(lines)) if not poly.is_empty]
    if not polys:
        return _cluster_nearby(primitives, _LOOSE_CLUSTER_GAP_M)

    shells = [Polygon(poly.exterior) for poly in polys]
    parent = list(range(len(polys)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    areas = [shell.area for shell in shells]
    for i, poly in enumerate(polys):
        point = poly.representative_point()
        best = None
        for j, shell in enumerate(shells):
            if i == j or areas[j] <= areas[i] * 1.01:
                continue
            if shell.buffer(0.002).contains(point) and (best is None or areas[j] < areas[best]):
                best = j
        if best is not None:
            union(i, best)

    nested: dict[int, list[int]] = defaultdict(list)
    for i in range(len(polys)):
        nested[find(i)].append(i)

    shells_kept: list[BaseGeometry] = []
    for members in nested.values():
        minx = min(shells[i].bounds[0] for i in members)
        miny = min(shells[i].bounds[1] for i in members)
        maxx = max(shells[i].bounds[2] for i in members)
        maxy = max(shells[i].bounds[3] for i in members)
        if min(maxx - minx, maxy - miny) < 0.02:
            continue
        shells_kept.append(unary_union([shells[i] for i in members]))

    if not shells_kept:
        return _cluster_nearby(primitives, _LOOSE_CLUSTER_GAP_M)

    index = SpatialIndex.build([(str(i), shell) for i, shell in enumerate(shells_kept)])
    grouped: dict[int, list[Primitive]] = defaultdict(list)
    leftover: list[Primitive] = []
    for prim in primitives:
        mid = prim.geometry.interpolate(0.5, normalized=True) if prim.geometry.geom_type != "Point" else prim.geometry
        hits = [
            int(idx)
            for idx in index.query_indexes(mid.buffer(0.003))
            if shells_kept[int(idx)].buffer(0.003).contains(mid)
        ]
        if not hits:
            leftover.append(prim)
            continue
        grouped[min(hits, key=lambda idx: shells_kept[idx].area)].append(prim)

    unmatched: list[Primitive] = []
    for prim in leftover:
        nearest = min(range(len(shells_kept)), key=lambda idx: prim.geometry.distance(shells_kept[idx]))
        if prim.geometry.distance(shells_kept[nearest]) <= 0.02:
            grouped[nearest].append(prim)
        else:
            unmatched.append(prim)

    groups = [members for members in grouped.values() if members]
    if unmatched:
        groups.extend(_cluster_nearby(unmatched, _LOOSE_CLUSTER_GAP_M))
    return _merge_contained_fixture_groups(groups)


def _merge_contained_fixture_groups(groups: list[list[Primitive]]) -> list[list[Primitive]]:
    if len(groups) <= 1:
        return groups
    boxes = []
    for group in groups:
        boxes.append((
            min(p.bbox.minx for p in group),
            min(p.bbox.miny for p in group),
            max(p.bbox.maxx for p in group),
            max(p.bbox.maxy for p in group),
        ))
    parent = list(range(len(groups)))

    for i, a in enumerate(boxes):
        area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
        best = None
        best_area = None
        for j, b in enumerate(boxes):
            if i == j:
                continue
            area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
            if area_a >= area_b * 0.25:
                continue
            if a[0] >= b[0] - 0.02 and a[1] >= b[1] - 0.02 and a[2] <= b[2] + 0.02 and a[3] <= b[3] + 0.02:
                if best is None or area_b < best_area:
                    best = j
                    best_area = area_b
        if best is not None:
            parent[i] = best
    merged: dict[int, list[Primitive]] = defaultdict(list)
    for i, group in enumerate(groups):
        root = i
        while parent[root] != root:
            root = parent[root]
        merged[root].extend(group)
    return list(merged.values())


def _cluster_nearby(members: list[Primitive], gap_m: float) -> list[list[Primitive]]:
    n = len(members)
    if n <= 1:
        return [members] if members else []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    boxes = [p.bbox.as_tuple() for p in members]
    geoms = [shapely_box(*box) for box in boxes]
    index = SpatialIndex.build([(str(i), geom) for i, geom in enumerate(geoms)])
    for i, geom in enumerate(geoms):
        for j in index.query_indexes(expand_bounds(geom, gap_m)):
            if j <= i:
                continue
            if _boxes_close(boxes[i], boxes[j], gap_m):
                union(i, j)
    clustered: dict[int, list[Primitive]] = defaultdict(list)
    for i, prim in enumerate(members):
        clustered[find(i)].append(prim)
    return list(clustered.values())


def _boxes_close(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    gap_m: float,
) -> bool:
    gap_x = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gap_y = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return gap_x <= gap_m and gap_y <= gap_m


def strokes_from_geometry(geom: BaseGeometry) -> tuple[tuple[tuple[float, float], ...], ...]:
    if geom is None or geom.is_empty:
        return ()
    gtype = geom.geom_type
    if gtype in {"LineString", "LinearRing"}:
        coords = tuple((float(x), float(y)) for x, y, *_ in geom.coords)
        return (coords,) if len(coords) >= 2 else ()
    if gtype == "Polygon":
        out: list[tuple[tuple[float, float], ...]] = []
        ext = tuple((float(x), float(y)) for x, y, *_ in geom.exterior.coords)
        if len(ext) >= 3:
            out.append(ext)
        for ring in geom.interiors:
            coords = tuple((float(x), float(y)) for x, y, *_ in ring.coords)
            if len(coords) >= 3:
                out.append(coords)
        return tuple(out)
    if gtype == "Point":
        return (((float(geom.x), float(geom.y)),),)
    if hasattr(geom, "geoms"):
        out = []
        for part in geom.geoms:
            out.extend(strokes_from_geometry(part))
        return tuple(out)
    return ()


def _placed_from_group(group: list[Primitive], scores: dict[str, EntityScore]) -> PlacedObject:
    if len(group) == 1:
        prim = group[0]
        c = prim.geometry.centroid
        conf = scores[prim.id].confidence if prim.id in scores else 0.5
        return PlacedObject(
            id=prim.id,
            kind="furniture",
            geometry=prim.geometry,
            center=(float(c.x), float(c.y)),
            bbox=prim.bbox.as_tuple(),
            layer=prim.layer,
            block_name=prim.block_name,
            room_id=None,
            confidence=conf,
            strokes=strokes_from_geometry(prim.geometry),
            primitive_ids=(prim.id,),
        )
    minx = min(p.bbox.minx for p in group)
    miny = min(p.bbox.miny for p in group)
    maxx = max(p.bbox.maxx for p in group)
    maxy = max(p.bbox.maxy for p in group)
    center = ((minx + maxx) * 0.5, (miny + maxy) * 0.5)
    prim_ids = tuple(sorted(p.id for p in group))
    object_id = stable_hash("object", [center], {"members": ",".join(prim_ids)})
    confs = [scores[p.id].confidence for p in group if p.id in scores]
    primary = max(group, key=lambda p: p.length)
    strokes: list[tuple[tuple[float, float], ...]] = []
    for prim in sorted(group, key=lambda p: p.id):
        strokes.extend(strokes_from_geometry(prim.geometry))
    return PlacedObject(
        id=object_id,
        kind="furniture",
        geometry=shapely_box(minx, miny, maxx, maxy),
        center=center,
        bbox=(minx, miny, maxx, maxy),
        layer=primary.layer,
        block_name=primary.block_name,
        room_id=None,
        confidence=max(confs) if confs else 0.5,
        strokes=tuple(strokes),
        primitive_ids=prim_ids,
    )
