from pydantic import ValidationError

from packages.common.errors import InvalidTargetError
from packages.contracts.dto.feedback import DividerRequest, FeedbackEventRequest
from packages.contracts.enums import FeedbackAction, EntityClass
from packages.views.validate import prepare_feedback
from tests.unit.test_view_reducer import _event, _layout, _room


def test_feedback_request_forbids_extra_fields():
    try:
        FeedbackEventRequest(action=FeedbackAction.ACCEPT, extra_field=True)  # type: ignore[call-arg]
        raise AssertionError("expected validation error")
    except ValidationError:
        pass


def test_divider_rejects_non_finite_coordinates():
    try:
        DividerRequest(start_x=float("nan"), start_y=0, end_x=1, end_y=1)
        raise AssertionError("expected validation error")
    except ValidationError:
        pass


def test_prepare_delete_unknown_room():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    try:
        prepare_feedback(
            action=FeedbackAction.DELETE_ROOM,
            target_ids=["missing"],
            payload={},
            actor="user",
            layout=layout,
            events=[],
        )
        raise AssertionError("expected invalid target")
    except InvalidTargetError:
        pass


def test_prepare_mark_entity_requires_class():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    try:
        prepare_feedback(
            action=FeedbackAction.MARK_ENTITY,
            target_ids=["prim-1"],
            payload={},
            actor="user",
            layout=layout,
            events=[],
        )
        raise AssertionError("expected invalid target")
    except InvalidTargetError:
        pass
    prepared = prepare_feedback(
        action=FeedbackAction.MARK_ENTITY,
        target_ids=["prim-1"],
        payload={"class": EntityClass.WALL.value},
        actor="expert",
        layout=layout,
        events=[],
    )
    assert prepared.payload["class"] == "wall"


def test_prepare_split_is_disabled():
    from packages.common.errors import InvalidFeedbackActionError

    layout = _layout(_room("r1", 0, 0, 5, 4))
    try:
        prepare_feedback(
            action=FeedbackAction.SPLIT,
            target_ids=["r1"],
            payload={"start_x": 2.5, "start_y": -1.0, "end_x": 2.5, "end_y": 5.0},
            actor="user",
            layout=layout,
            events=[],
        )
        raise AssertionError("expected invalid feedback action")
    except InvalidFeedbackActionError as exc:
        assert "disabled" in exc.detail.lower()


def test_prepare_create_room_validates_boundary():
    layout = _layout(_room("r1", 0, 0, 5, 4))
    prepared = prepare_feedback(
        action=FeedbackAction.CREATE_ROOM,
        target_ids=[],
        payload={
            "boundary": [{"x": 6, "y": 0}, {"x": 10, "y": 0}, {"x": 10, "y": 4}, {"x": 6, "y": 4}],
            "name": " Living ",
        },
        actor="user",
        layout=layout,
        events=[],
    )
    assert prepared.payload["name"] == "Living"
    assert len(prepared.payload["boundary"]) == 4

    try:
        prepare_feedback(
            action=FeedbackAction.CREATE_ROOM,
            target_ids=[],
            payload={"boundary": [{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 2, "y": 0}]},
            actor="user",
            layout=layout,
            events=[],
        )
        raise AssertionError("expected invalid target for degenerate polygon")
    except InvalidTargetError:
        pass


def test_prepare_undo_without_history():
    from packages.common.errors import InvalidFeedbackActionError

    layout = _layout(_room("r1", 0, 0, 5, 4))
    try:
        prepare_feedback(
            action=FeedbackAction.UNDO,
            target_ids=[],
            payload={},
            actor="user",
            layout=layout,
            events=[],
        )
        raise AssertionError("expected invalid action")
    except InvalidFeedbackActionError:
        pass


def test_prepare_undo_already_retracted():
    from packages.common.errors import EventAlreadyRetractedError

    layout = _layout(_room("r1", 0, 0, 5, 4))
    event = _event(FeedbackAction.DELETE_ROOM, target_ids=["r1"], sequence=1, retracted="evt-2")
    try:
        prepare_feedback(
            action=FeedbackAction.UNDO,
            target_ids=["evt-1"],
            payload={},
            actor="user",
            layout=layout,
            events=[event],
        )
        raise AssertionError("expected already retracted")
    except EventAlreadyRetractedError:
        pass


def test_prepare_conversions_validate_targets():
    from packages.contracts.dto.common import BBoxDto, PointDto
    from packages.contracts.dto.layout import ObjectDto

    obj = ObjectDto(
        id="obj1",
        kind="furniture",
        center=PointDto(x=2.0, y=2.0),
        bbox=BBoxDto(min_x=1.0, min_y=1.0, max_x=3.0, max_y=3.0),
        strokes=[[PointDto(x=1.0, y=1.0), PointDto(x=3.0, y=1.0), PointDto(x=3.0, y=3.0), PointDto(x=1.0, y=3.0)]],
    )
    layout = _layout(_room("r1", 0, 0, 5, 4)).model_copy(update={"objects": [obj]})
    for action, tid in (
        (FeedbackAction.ROOM_TO_OBJECT, "r1"),
        (FeedbackAction.ROOM_TO_FIXTURE, "r1"),
        (FeedbackAction.OBJECT_TO_FIXTURE, "obj1"),
        (FeedbackAction.OBJECT_TO_ROOM, "obj1"),
    ):
        prepared = prepare_feedback(
            action=action,
            target_ids=[tid],
            payload={},
            actor="user",
            layout=layout,
            events=[],
        )
        assert prepared.target_ids == [tid]

    try:
        prepare_feedback(
            action=FeedbackAction.OBJECT_TO_FIXTURE,
            target_ids=["missing"],
            payload={},
            actor="user",
            layout=layout,
            events=[],
        )
        raise AssertionError("expected invalid target")
    except InvalidTargetError:
        pass

