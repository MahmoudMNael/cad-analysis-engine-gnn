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


def test_touching_fixture_sides_cluster_to_one_symbol(tmp_path):
    def builder(msp):
        add_rect(msp, (0, 0), 8000, 4000, layer="WALL")
        # 600 mm square as four touching sides, like exploded DLX_LUM.
        msp.add_line((1000, 1000), (1600, 1000), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((1600, 1000), (1600, 1600), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((1600, 1600), (1000, 1600), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((1000, 1600), (1000, 1000), dxfattribs={"layer": "DLX_LUM"})
        # Second square far enough to stay a separate fixture.
        msp.add_line((4000, 1000), (4600, 1000), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((4600, 1000), (4600, 1600), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((4600, 1600), (4000, 1600), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((4000, 1600), (4000, 1000), dxfattribs={"layer": "DLX_LUM"})
        # Thin rectangle with end caps that touch the body.
        msp.add_line((2000, 2500), (2050, 2500), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((2050, 2500), (2050, 3700), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((2050, 3700), (2000, 3700), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((2000, 3700), (2000, 2500), dxfattribs={"layer": "DLX_LUM"})
        # Second rectangle stacked on the first, touching at the shared end.
        msp.add_line((2000, 2500), (2050, 2500), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((2050, 2500), (2050, 1300), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((2050, 1300), (2000, 1300), dxfattribs={"layer": "DLX_LUM"})
        msp.add_line((2000, 1300), (2000, 2500), dxfattribs={"layer": "DLX_LUM"})

    dxf_path = write_simple_dxf(Path(tmp_path) / "touching-fixtures.dxf", builder)
    settings = Settings(analysis_fixture_layers="DLX_LUM")
    layout = run_dxf(dxf_path, settings=settings, job_id="test-touching-fixtures").layout
    fixtures = (*layout.fixtures, *layout.unassigned_fixtures)
    assert len(fixtures) == 4
    assert all(fix.layer == "DLX_LUM" for fix in fixtures)
    spans = sorted(
        (
            round(fix.bbox.max_x - fix.bbox.min_x, 3),
            round(fix.bbox.max_y - fix.bbox.min_y, 3),
        )
        for fix in fixtures
    )
    assert spans == [(0.05, 1.2), (0.05, 1.2), (0.6, 0.6), (0.6, 0.6)]
