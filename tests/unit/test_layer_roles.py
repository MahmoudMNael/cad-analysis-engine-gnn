from pathlib import Path

from packages.common.configuration import Settings
from tests.helpers.dxf_builder import add_rect, write_simple_dxf
from tests.helpers.pipeline import run_dxf


def test_layer_contains_match_and_skip_priority():
    settings = Settings(
        analysis_skip_layers="DLX_CALC,DLX_LUMKEY",
        analysis_fixture_layers="DLX_LUMKEY,LUM",
        analysis_object_layers="FURN",
    )
    assert settings.layer_role("xx_dlx_calc_yy") == "skip"
    assert settings.layer_role("DLX_LUMKEY_IDX") == "skip"
    assert settings.layer_role("A-LUM-01") == "fixture"
    assert settings.layer_role("I-FURN") == "object"
    assert settings.layer_role("WALL") == "normal"


def test_skip_force_object_and_fixture_layers(tmp_path):
    def builder(msp):
        add_rect(msp, (0, 0), 4000, 3000, layer="WALL")
        msp.add_line((500, 500), (900, 500), dxfattribs={"layer": "XX_DLX_CALC_YY"})
        msp.add_text("skip-me", dxfattribs={"layer": "XX_DLX_CALC_YY", "height": 200}).set_placement((500, 700))
        msp.add_line((1200, 800), (1500, 800), dxfattribs={"layer": "I-FURN"})
        msp.add_circle((2000, 1500), radius=150, dxfattribs={"layer": "A-LUM-01"})

    dxf_path = write_simple_dxf(Path(tmp_path) / "roles.dxf", builder)
    settings = Settings(
        analysis_skip_layers="DLX_CALC",
        analysis_fixture_layers="LUM",
        analysis_object_layers="FURN",
    )
    layout = run_dxf(dxf_path, settings=settings, job_id="test-layer-roles").layout

    skip_ents = [e for e in layout.drawing_entities if e.layer == "XX_DLX_CALC_YY"]
    assert skip_ents
    assert all(text.layer != "XX_DLX_CALC_YY" for text in layout.texts)
    skip_ids = {e.id for e in skip_ents}
    assert not any(skip_ids & set(obj.source_entity_ids) for obj in (*layout.objects, *layout.unassigned_objects))
    assert not any(skip_ids & set(wall.primitive_ids) for wall in layout.walls)

    objects = (*layout.objects, *layout.unassigned_objects)
    furn_ids = {e.id for e in layout.drawing_entities if e.layer == "I-FURN"}
    assert any(obj.layer == "I-FURN" for obj in objects)
    assert not any(furn_ids & set(wall.primitive_ids) for wall in layout.walls)

    fixtures = (*layout.fixtures, *layout.unassigned_fixtures)
    assert len(fixtures) == 1
    assert fixtures[0].layer == "A-LUM-01"
    assert fixtures[0].strokes
    assert not any(obj.layer == "A-LUM-01" for obj in objects)
