from packages.contracts.dto.common import BBoxDto, PointDto
from packages.contracts.dto.layout import LayoutDto, RoomDto
from packages.contracts.dto.feedback import FeedbackEventDto
from packages.contracts.enums import FeedbackAction
from packages.views.reducer import reduce_view
from tests.unit.test_dto_validation import _meta


def _room(room_id: str, minx: float, miny: float, maxx: float, maxy: float, kind: str = "indoor") -> RoomDto:
    return RoomDto(
        id=room_id,
        boundary=[
            PointDto(x=minx, y=miny),
            PointDto(x=maxx, y=miny),
            PointDto(x=maxx, y=maxy),
            PointDto(x=minx, y=maxy),
        ],
        area_m2=(maxx - minx) * (maxy - miny),
        area_net_m2=(maxx - minx) * (maxy - miny),
        area_gross_m2=(maxx - minx) * (maxy - miny),
        center=PointDto(x=(minx + maxx) / 2, y=(miny + maxy) / 2),
        perimeter_m=2 * ((maxx - minx) + (maxy - miny)),
        bbox=BBoxDto(min_x=minx, min_y=miny, max_x=maxx, max_y=maxy),
        confidence=0.9,
        kind=kind,
        physical_room_id=room_id,
    )


def _layout(*rooms: RoomDto) -> LayoutDto:
    physical = [room.model_copy(deep=True) for room in rooms]
    return LayoutDto(
        unit="m",
        meta=_meta(),
        rooms=[room.model_copy(deep=True) for room in physical],
        physical_rooms=physical,
    )


def _event(action: FeedbackAction, *, target_ids: list[str], payload: dict | None = None, sequence: int = 1, retracted: str | None = None) -> FeedbackEventDto:
    return FeedbackEventDto(
        event_id=f"evt-{sequence}",
        job_id="job1",
        sequence=sequence,
        ts="2026-01-01T00:00:00+00:00",
        actor="user",
        action=action,
        target_ids=target_ids,
        payload=payload or {},
        layout_rev=sequence,
        retracted_by_event_id=retracted,
    )


def test_reducer_does_not_mutate_input():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    original = layout.model_dump()
    reduce_view(layout, [_event(FeedbackAction.DELETE_ROOM, target_ids=["r1"])])
    assert layout.model_dump() == original


def test_initial_view_copies_physical_rooms():
    layout = LayoutDto(unit="m", meta=_meta(), physical_rooms=[], rooms=[])
    derived = reduce_view(layout, ())
    assert derived.rooms == derived.physical_rooms
    assert derived.meta.layout_rev == 0


def test_shared_edge_rooms_are_neighbors_disjoint_are_not():
    layout = _layout(
        _room("r1", 0, 0, 5, 4),
        _room("r2", 5, 0, 10, 4),
        _room("r3", 20, 0, 25, 4),
    )
    derived = reduce_view(layout, ())
    by_id = {room.id: room for room in derived.rooms}
    assert by_id["r1"].neighbor_ids == ["r2"]
    assert by_id["r2"].neighbor_ids == ["r1"]
    assert by_id["r3"].neighbor_ids == []


def test_delete_room_removes_derived_only():
    layout = _layout(_room("r1", 0, 0, 5, 4), _room("r2", 5, 0, 10, 4))
    derived = reduce_view(layout, [_event(FeedbackAction.DELETE_ROOM, target_ids=["r1"])])
    assert [r.id for r in derived.physical_rooms] == ["r1", "r2"]
    assert [r.id for r in derived.rooms] == ["r2"]
    assert derived.meta.layout_rev == 1


def test_undo_event_is_skipped_when_retracted():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    events = [
        _event(FeedbackAction.DELETE_ROOM, target_ids=["r1"], sequence=1, retracted="evt-2"),
        _event(FeedbackAction.UNDO, target_ids=["evt-1"], sequence=2),
    ]
    derived = reduce_view(layout, events)
    assert [r.id for r in derived.rooms] == ["r1"]
    assert [r.id for r in derived.physical_rooms] == ["r1"]


def test_split_creates_two_rooms_and_divider_without_changing_physical():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    event = _event(
        FeedbackAction.SPLIT,
        target_ids=["r1"],
        payload={"start_x": 2.5, "start_y": -1.0, "end_x": 2.5, "end_y": 5.0},
    )
    derived = reduce_view(layout, [event])
    assert len(derived.physical_rooms) == 1
    assert derived.physical_rooms[0].id == "r1"
    assert len(derived.rooms) == 2
    assert abs(sum(r.area_m2 for r in derived.rooms) - 20.0) < 0.01
    assert len(derived.virtual_dividers) == 1
    again = reduce_view(layout, [event])
    assert [r.id for r in again.rooms] == [r.id for r in derived.rooms]


def test_merge_adjacent_rooms():
    layout = _layout(_room("r1", 0, 0, 5, 4), _room("r2", 5, 0, 10, 4))
    derived = reduce_view(layout, [_event(FeedbackAction.MERGE_ROOMS, target_ids=["r1", "r2"])])
    assert len(derived.physical_rooms) == 2
    assert len(derived.rooms) == 1
    assert abs(derived.rooms[0].area_m2 - 40.0) < 0.01


def test_rename_and_restore():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    deleted = reduce_view(layout, [_event(FeedbackAction.DELETE_ROOM, target_ids=["r1"], sequence=1)])
    assert deleted.rooms == []
    restored = reduce_view(
        layout,
        [
            _event(FeedbackAction.DELETE_ROOM, target_ids=["r1"], sequence=1),
            _event(FeedbackAction.RESTORE_FACE, target_ids=["r1"], sequence=2),
        ],
    )
    assert [r.id for r in restored.rooms] == ["r1"]
    renamed = reduce_view(
        layout,
        [_event(FeedbackAction.RENAME_ROOM, target_ids=["r1"], payload={"name": "Kitchen"}, sequence=1)],
    )
    assert renamed.rooms[0].name == "Kitchen"
    assert renamed.physical_rooms[0].name is None


def test_split_without_targets_only_cuts_the_room_the_stroke_is_in():
    layout = _layout(_room("left", 0, 0, 5, 4), _room("right", 5, 0, 10, 4))
    derived = reduce_view(
        layout,
        [
            _event(
                FeedbackAction.SPLIT,
                target_ids=[],
                payload={"start_x": 2.5, "start_y": 0.0, "end_x": 2.5, "end_y": 4.0},
            )
        ],
    )
    assert len(derived.physical_rooms) == 2
    assert len(derived.rooms) == 3
    assert any(room.id == "right" for room in derived.rooms)
    assert all(room.id != "left" for room in derived.rooms)
    assert abs(sum(room.area_m2 for room in derived.rooms) - 40.0) < 0.01
    assert len(derived.virtual_dividers) == 1
    divider = derived.virtual_dividers[0]
    assert abs(divider.start.x - 2.5) < 1e-6
    assert abs(divider.end.x - 2.5) < 1e-6
    assert {round(divider.start.y, 6), round(divider.end.y, 6)} == {0.0, 4.0}


def test_split_ignores_other_rooms_on_the_same_axis():
    layout = _layout(_room("bottom", 0, 0, 5, 4), _room("top", 0, 4, 5, 8))
    derived = reduce_view(
        layout,
        [
            _event(
                FeedbackAction.SPLIT,
                target_ids=[],
                payload={"start_x": 2.5, "start_y": 0.0, "end_x": 2.5, "end_y": 4.0},
            )
        ],
    )
    assert len(derived.rooms) == 3
    assert any(room.id == "top" for room in derived.rooms)
    assert abs(sum(room.area_m2 for room in derived.rooms if room.id == "top") - 20.0) < 0.01


def test_draw_wall_adds_virtual_divider_only():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    derived = reduce_view(
        layout,
        [
            _event(
                FeedbackAction.DRAW_WALL,
                target_ids=[],
                payload={"start_x": 0, "start_y": 0, "end_x": 1, "end_y": 0},
            )
        ],
    )
    assert len(derived.rooms) == 1
    assert len(derived.virtual_dividers) == 1
    assert derived.physical_rooms[0].id == "r1"


def _poly_room(room_id: str, coords: list[tuple[float, float]]) -> RoomDto:
    from shapely.geometry import Polygon

    poly = Polygon(coords)
    minx, miny, maxx, maxy = poly.bounds
    c = poly.centroid
    return RoomDto(
        id=room_id,
        boundary=[PointDto(x=float(x), y=float(y)) for x, y in coords],
        area_m2=float(poly.area),
        area_net_m2=float(poly.area),
        area_gross_m2=float(poly.area),
        center=PointDto(x=float(c.x), y=float(c.y)),
        perimeter_m=float(poly.length),
        bbox=BBoxDto(min_x=float(minx), min_y=float(miny), max_x=float(maxx), max_y=float(maxy)),
        confidence=0.9,
        kind="indoor",
        physical_room_id=room_id,
    )


def test_split_bottom_corridor_does_not_cut_top_corridor():
    # C-shape opening right: bottom gap y=0-2, island y=2-6, top gap y=6-8.
    wrapping = _poly_room(
        "wrap",
        [(0, 0), (5, 0), (5, 2), (2, 2), (2, 6), (5, 6), (5, 8), (0, 8)],
    )
    derived = reduce_view(
        _layout(wrapping),
        [
            _event(
                FeedbackAction.SPLIT,
                target_ids=[],
                payload={"start_x": 3.5, "start_y": 0.2, "end_x": 3.5, "end_y": 1.8},
            )
        ],
    )
    assert len(derived.virtual_dividers) == 1
    divider = derived.virtual_dividers[0]
    ys = sorted([divider.start.y, divider.end.y])
    assert divider.start.x == divider.end.x or abs(divider.start.x - 3.5) < 1e-6
    assert ys[0] <= 0.05
    assert ys[1] <= 2.05
    assert ys[1] < 5.0
    top_still_open = any(room.bbox.max_y >= 7.9 and room.bbox.min_x <= 0.1 for room in derived.rooms)
    assert top_still_open
    assert abs(sum(room.area_m2 for room in derived.rooms) - wrapping.area_m2) < 0.05


def test_split_stops_at_island_room():
    outer = _room("outer", 0, 0, 5, 8)
    island = _room("island", 2, 3, 4, 5)
    derived = reduce_view(
        _layout(outer, island),
        [
            _event(
                FeedbackAction.SPLIT,
                target_ids=["outer"],
                payload={"start_x": 3.0, "start_y": 0.2, "end_x": 3.0, "end_y": 2.5},
            )
        ],
    )
    assert any(room.id == "island" for room in derived.rooms)
    assert len(derived.virtual_dividers) == 1
    divider = derived.virtual_dividers[0]
    ys = sorted([divider.start.y, divider.end.y])
    assert ys[0] <= 0.05
    assert abs(ys[1] - 3.0) < 0.05
    assert not any(
        min(d.start.y, d.end.y) >= 4.5 and max(d.start.y, d.end.y) >= 7.5 for d in derived.virtual_dividers
    )


def _sample_object(obj_id: str, minx: float, miny: float, maxx: float, maxy: float):
    from packages.contracts.dto.layout import ObjectDto

    return ObjectDto(
        id=obj_id,
        kind="furniture",
        center=PointDto(x=(minx + maxx) * 0.5, y=(miny + maxy) * 0.5),
        bbox=BBoxDto(min_x=minx, min_y=miny, max_x=maxx, max_y=maxy),
        strokes=[
            [
                PointDto(x=minx, y=miny),
                PointDto(x=maxx, y=miny),
                PointDto(x=maxx, y=maxy),
                PointDto(x=minx, y=maxy),
                PointDto(x=minx, y=miny),
            ]
        ],
        layer="FURNITURE",
        block_name="LAMP-1",
    )


def test_three_way_conversions_preserve_geometry_and_midpoint():
    outer = _room("outer", 0, 0, 10, 8)
    inner_obj = _sample_object("obj1", 2, 2, 4, 3)
    base = _layout(outer)
    base = base.model_copy(update={"unassigned_objects": [inner_obj]})

    # Object -> Fixture
    d1 = reduce_view(base, [_event(FeedbackAction.OBJECT_TO_FIXTURE, target_ids=["obj1"], sequence=1)])
    assert d1.objects == [] and d1.unassigned_objects == []
    assert len(d1.fixtures) == 1
    fix = d1.fixtures[0]
    assert fix.midpoint.x == 3.0 and fix.midpoint.y == 2.5
    assert fix.room_id == "outer"
    assert d1.rooms[0].fixture_ids == [fix.id]
    assert len(fix.strokes) == 1 and len(fix.strokes[0]) == 5

    # Fixture -> Object
    d2 = reduce_view(
        base,
        [
            _event(FeedbackAction.OBJECT_TO_FIXTURE, target_ids=["obj1"], sequence=1),
            _event(FeedbackAction.FIXTURE_TO_OBJECT, target_ids=[fix.id], sequence=2),
        ],
    )
    assert d2.fixtures == []
    assert len(d2.objects) == 1
    obj_back = d2.objects[0]
    assert obj_back.room_id == "outer"
    assert len(obj_back.strokes) == 1 and len(obj_back.strokes[0]) == 5

    # Object -> Room
    d3 = reduce_view(base, [_event(FeedbackAction.OBJECT_TO_ROOM, target_ids=["obj1"], sequence=1)])
    assert d3.objects == []
    assert len(d3.rooms) == 2
    promoted = next(r for r in d3.rooms if r.physical_room_id is None)
    assert abs(promoted.area_m2 - 2.0) < 1e-6

    # Fixture -> Room
    d4 = reduce_view(
        base,
        [
            _event(FeedbackAction.OBJECT_TO_FIXTURE, target_ids=["obj1"], sequence=1),
            _event(FeedbackAction.FIXTURE_TO_ROOM, target_ids=[fix.id], sequence=2),
        ],
    )
    assert d4.fixtures == []
    assert len(d4.rooms) == 2
    fix_room = next(r for r in d4.rooms if r.physical_room_id is None)
    assert abs(fix_room.area_m2 - 2.0) < 1e-6

    # Room -> Object
    d5 = reduce_view(base, [_event(FeedbackAction.ROOM_TO_OBJECT, target_ids=["outer"], sequence=1)])
    assert d5.rooms == []
    assert len(d5.unassigned_objects) == 2
    room_obj = next(o for o in d5.unassigned_objects if o.id != "obj1")
    assert abs(room_obj.center.x - 5.0) < 1e-6
    assert abs(room_obj.center.y - 4.0) < 1e-6

    # Room -> Fixture
    d6 = reduce_view(base, [_event(FeedbackAction.ROOM_TO_FIXTURE, target_ids=["outer"], sequence=1)])
    assert d6.rooms == []
    assert len(d6.unassigned_fixtures) == 1
    assert abs(d6.unassigned_fixtures[0].midpoint.x - 5.0) < 1e-6
    assert abs(d6.unassigned_fixtures[0].midpoint.y - 4.0) < 1e-6


def test_stroke_midpoint_fallback_assigns_object_when_center_misses():
    from packages.contracts.dto.layout import ObjectDto

    room = _room("r1", 0, 0, 5, 4)
    # Center is at (6, 2) outside room, but stroke enters (1, 2) -> (11, 2)
    spanning = ObjectDto(
        id="span1",
        kind="furniture",
        center=PointDto(x=6.0, y=2.0),
        bbox=BBoxDto(min_x=1.0, min_y=2.0, max_x=11.0, max_y=2.0),
        strokes=[[PointDto(x=1.0, y=2.0), PointDto(x=11.0, y=2.0)]],
    )
    layout = _layout(room).model_copy(update={"unassigned_objects": [spanning]})
    derived = reduce_view(layout, [])
    assert len(derived.objects) == 1
    assert derived.objects[0].room_id == "r1"
    assert derived.rooms[0].object_ids == ["span1"]


def test_draw_wall_closes_open_room_and_captures_objects():
    from packages.contracts.dto.layout import WallDto

    walls = [
        WallDto(id="w1", start=PointDto(x=0, y=0), end=PointDto(x=4, y=0)),
        WallDto(id="w2", start=PointDto(x=4, y=0), end=PointDto(x=4, y=3)),
        WallDto(id="w3", start=PointDto(x=4, y=3), end=PointDto(x=0, y=3)),
    ]
    inner_obj = _sample_object("obj_in", 1.5, 1.0, 2.5, 2.0)
    base = _layout().model_copy(update={"walls": walls, "unassigned_objects": [inner_obj]})
    derived = reduce_view(
        base,
        [
            _event(
                FeedbackAction.DRAW_WALL,
                target_ids=[],
                payload={"start_x": 0.0, "start_y": 3.0, "end_x": 0.0, "end_y": 0.0},
                sequence=1,
            )
        ],
    )
    assert len(derived.rooms) == 1
    assert abs(derived.rooms[0].area_m2 - 12.0) < 1e-6
    assert derived.rooms[0].physical_room_id is None
    assert len(derived.objects) == 1
    assert derived.objects[0].room_id == derived.rooms[0].id
    assert derived.unassigned_objects == []


def test_create_room_captures_enclosed_objects_and_fixtures():
    from packages.contracts.dto.layout import FixtureDto

    inner_obj = _sample_object("obj1", 1.0, 1.0, 2.0, 2.0)
    inner_fix = FixtureDto(id="fix1", midpoint=PointDto(x=3.0, y=2.0))
    base = _layout().model_copy(
        update={"unassigned_objects": [inner_obj], "unassigned_fixtures": [inner_fix]}
    )
    derived = reduce_view(
        base,
        [
            _event(
                FeedbackAction.CREATE_ROOM,
                target_ids=[],
                payload={
                    "boundary": [{"x": 0, "y": 0}, {"x": 5, "y": 0}, {"x": 5, "y": 4}, {"x": 0, "y": 4}],
                    "name": "Open Plan Lounge",
                },
                sequence=1,
            )
        ],
    )
    assert len(derived.rooms) == 1
    room = derived.rooms[0]
    assert room.name == "Open Plan Lounge"
    assert abs(room.area_m2 - 20.0) < 1e-6
    assert room.object_ids == ["obj1"]
    assert room.fixture_ids == ["fix1"]


def test_draw_wall_wall_to_wall_splits_single_room_and_replaces_parent():
    r1 = _room("r1", 0, 0, 6, 4)
    base = _layout(r1)
    derived = reduce_view(
        base,
        [
            _event(
                FeedbackAction.DRAW_WALL,
                target_ids=[],
                payload={"start_x": 3.0, "start_y": 0.0, "end_x": 3.0, "end_y": 4.0},
                sequence=1,
            )
        ],
    )
    assert len(derived.rooms) == 2
    assert all(r.id != "r1" for r in derived.rooms)
    assert abs(sum(r.area_m2 for r in derived.rooms) - 24.0) < 1e-6
    assert {round(r.area_m2, 4) for r in derived.rooms} == {12.0}
    assert all(r.parent_room_id == "r1" for r in derived.rooms)


def test_draw_wall_spanning_two_adjacent_rooms_cuts_both():
    r1 = _room("r1", 0, 0, 4, 4)
    r2 = _room("r2", 4, 0, 8, 4)
    base = _layout(r1, r2)
    derived = reduce_view(
        base,
        [
            _event(
                FeedbackAction.DRAW_WALL,
                target_ids=[],
                payload={"start_x": 0.0, "start_y": 2.0, "end_x": 8.0, "end_y": 2.0},
                sequence=1,
            )
        ],
    )
    assert len(derived.rooms) == 4
    assert all(r.id not in {"r1", "r2"} for r in derived.rooms)
    assert abs(sum(r.area_m2 for r in derived.rooms) - 32.0) < 1e-6
    assert {round(r.area_m2, 4) for r in derived.rooms} == {8.0}


def test_draw_wall_dangling_inside_room_leaves_room_unchanged():
    r1 = _room("r1", 0, 0, 6, 4)
    base = _layout(r1)
    derived = reduce_view(
        base,
        [
            _event(
                FeedbackAction.DRAW_WALL,
                target_ids=[],
                payload={"start_x": 3.0, "start_y": 0.0, "end_x": 3.0, "end_y": 2.0},
                sequence=1,
            )
        ],
    )
    assert [r.id for r in derived.rooms] == ["r1"]
    assert abs(derived.rooms[0].area_m2 - 24.0) < 1e-6


def test_overlapping_traced_room_shares_objects_and_fixtures_but_texts_stay_single():
    from packages.contracts.dto.layout import FixtureDto, TextDto

    outer = _room("outer", 0, 0, 10, 8)
    inner_obj = _sample_object("obj1", 2.0, 2.0, 3.0, 3.0)
    inner_fix = FixtureDto(id="fix1", midpoint=PointDto(x=2.5, y=2.5))
    inner_txt = TextDto(
        id="txt1",
        content="Lounge",
        position=PointDto(x=2.5, y=2.5),
        bbox=BBoxDto(min_x=2.0, min_y=2.0, max_x=3.0, max_y=3.0),
    )
    base = _layout(outer).model_copy(
        update={"unassigned_objects": [inner_obj], "unassigned_fixtures": [inner_fix], "texts": [inner_txt]}
    )
    derived = reduce_view(
        base,
        [
            _event(
                FeedbackAction.CREATE_ROOM,
                target_ids=[],
                payload={
                    "boundary": [{"x": 1, "y": 1}, {"x": 5, "y": 1}, {"x": 5, "y": 5}, {"x": 1, "y": 5}],
                    "name": "Zone A",
                },
                sequence=1,
            )
        ],
    )
    assert len(derived.rooms) == 2
    by_id = {r.id: r for r in derived.rooms}
    traced = next(r for r in derived.rooms if r.name == "Zone A")
    assert set(derived.objects[0].room_ids) == {"outer", traced.id}
    assert derived.objects[0].room_id == "outer"
    assert by_id["outer"].object_ids == ["obj1"]
    assert by_id[traced.id].object_ids == ["obj1"]
    assert set(derived.fixtures[0].room_ids) == {"outer", traced.id}
    assert derived.fixtures[0].room_id == "outer"
    assert by_id["outer"].fixture_ids == ["fix1"]
    assert by_id[traced.id].fixture_ids == ["fix1"]
    assert derived.texts[0].room_id == "outer"


def test_merge_objects_and_create_object_with_undo():
    from packages.contracts.dto.layout import DrawingEntityDto

    room = _room("r1", 0, 0, 10, 8)
    o1 = _sample_object("obj1", 1.0, 1.0, 2.0, 2.0).model_copy(update={"source_entity_ids": ["e1"]})
    o2 = _sample_object("obj2", 2.1, 1.0, 2.5, 2.0).model_copy(update={"source_entity_ids": ["e2"]})
    e_free = DrawingEntityDto(
        id="e_free",
        kind="line",
        layer="FURNITURE",
        strokes=[[PointDto(x=2.6, y=1.0), PointDto(x=3.0, y=2.0)]],
    )
    e_new = DrawingEntityDto(
        id="e_new",
        kind="lwpolyline",
        layer="FURNITURE",
        closed=True,
        strokes=[[
            PointDto(x=6.0, y=2.0), PointDto(x=7.0, y=2.0),
            PointDto(x=7.0, y=3.0), PointDto(x=6.0, y=3.0),
            PointDto(x=6.0, y=2.0),
        ]],
    )
    base = _layout(room).model_copy(
        update={"unassigned_objects": [o1, o2], "drawing_entities": [e_free, e_new]}
    )
    merged = reduce_view(
        base,
        [
            _event(
                FeedbackAction.MERGE_OBJECTS,
                target_ids=["obj1", "obj2"],
                payload={"drawing_entity_ids": ["e_free"]},
                sequence=1,
            ),
            _event(
                FeedbackAction.CREATE_OBJECT,
                target_ids=[],
                payload={"drawing_entity_ids": ["e_new"]},
                sequence=2,
            ),
        ],
    )
    assert len(merged.objects) == 2
    by_id = {o.id: o for o in merged.objects}
    assert "obj1" in by_id and "obj2" not in by_id
    comp = by_id["obj1"]
    assert comp.source_entity_ids == ["e1", "e2", "e_free"]
    assert abs(comp.bbox.min_x - 1.0) < 1e-6
    assert abs(comp.bbox.max_x - 3.0) < 1e-6
    assert comp.room_ids == ["r1"]
    created = next(o for o in merged.objects if o.id != "obj1")
    assert created.source_entity_ids == ["e_new"]
    assert created.room_ids == ["r1"]

    # Retract merge_objects via UNDO
    undone = reduce_view(
        base,
        [
            _event(
                FeedbackAction.MERGE_OBJECTS,
                target_ids=["obj1", "obj2"],
                payload={"drawing_entity_ids": ["e_free"]},
                sequence=1,
                retracted="evt-2",
            ),
            _event(FeedbackAction.UNDO, target_ids=["evt-1"], sequence=2),
        ],
    )
    assert {o.id for o in undone.objects} == {"obj1", "obj2"}


def test_validate_merge_and_create_object():
    import pytest
    from packages.common.errors import InvalidTargetError
    from packages.contracts.dto.layout import DrawingEntityDto
    from packages.views.validate import prepare_feedback

    room = _room("r1", 0, 0, 10, 8)
    o1 = _sample_object("obj1", 1.0, 1.0, 2.0, 2.0)
    e1 = DrawingEntityDto(id="e1", kind="line", strokes=[[PointDto(x=3, y=1), PointDto(x=4, y=1)]])
    layout = _layout(room).model_copy(update={"objects": [o1], "drawing_entities": [e1]})

    with pytest.raises(InvalidTargetError):
        prepare_feedback(
            action=FeedbackAction.MERGE_OBJECTS,
            target_ids=["obj1"],
            payload={},
            actor="user",
            layout=layout,
            events=[],
        )
    with pytest.raises(InvalidTargetError):
        prepare_feedback(
            action=FeedbackAction.CREATE_OBJECT,
            target_ids=[],
            payload={"drawing_entity_ids": ["missing"]},
            actor="user",
            layout=layout,
            events=[],
        )
    ok = prepare_feedback(
        action=FeedbackAction.MERGE_OBJECTS,
        target_ids=["obj1"],
        payload={"drawing_entity_ids": ["e1"]},
        actor="user",
        layout=layout,
        events=[],
    )
    assert ok.payload["drawing_entity_ids"] == ["e1"]
