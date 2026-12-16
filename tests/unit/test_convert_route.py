from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.exception_handlers import install_exception_handlers
from apps.api.routes import convert
from packages.common.configuration import Settings, get_settings


def _test_app() -> FastAPI:
    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(convert.router, prefix="/api/v1", tags=["convert"])
    return app


def test_convert_dwg_to_dxf_success(monkeypatch):
    seen_dirs: list[Path] = []

    def fake_convert(source: Path, dest: Path, settings: Settings) -> None:
        seen_dirs.append(source.parent)
        assert source.read_bytes() == b"AC1027fake"
        dest.write_bytes(b"0\nSECTION\n2\nENTITIES\n0\nEOF\n")

    monkeypatch.setattr("apps.api.routes.convert.convert_dwg_to_dxf", fake_convert)

    app = _test_app()
    client = TestClient(app)
    resp = client.post(
        "/api/v1/convert/dwg-to-dxf",
        files={"file": ("plan.dwg", b"AC1027fake", "application/acad")},
    )

    assert resp.status_code == 200
    assert resp.content == b"0\nSECTION\n2\nENTITIES\n0\nEOF\n"
    assert resp.headers["content-disposition"] == 'attachment; filename="plan.dxf"'
    assert len(seen_dirs) == 1 and not seen_dirs[0].exists()


def test_convert_dwg_to_dxf_rejects_non_dwg():
    app = _test_app()
    client = TestClient(app)
    resp = client.post(
        "/api/v1/convert/dwg-to-dxf",
        files={"file": ("plan.dxf", b"0\nSECTION\n", "text/plain")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "UNSUPPORTED_FORMAT"


def test_convert_dwg_to_dxf_rejects_empty():
    app = _test_app()
    client = TestClient(app)
    resp = client.post(
        "/api/v1/convert/dwg-to-dxf",
        files={"file": ("plan.dwg", b"", "application/acad")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_REQUEST"


def test_convert_dwg_to_dxf_rejects_oversized():
    app = _test_app()
    app.dependency_overrides[get_settings] = lambda: Settings(max_upload_bytes=5)
    client = TestClient(app)
    resp = client.post(
        "/api/v1/convert/dwg-to-dxf",
        files={"file": ("plan.dwg", b"AC1027toolarge", "application/acad")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"
