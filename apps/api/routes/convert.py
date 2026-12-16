from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Response, UploadFile

from packages.common.configuration import Settings, get_settings
from packages.common.errors import (
    FileTooLargeError,
    InvalidRequestError,
    UnsupportedFormatError,
)
from packages.ingest.dwg_converter import convert_dwg_to_dxf, is_dwg

router = APIRouter()


@router.post("/convert/dwg-to-dxf")
def convert_dwg(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Convert an uploaded DWG file to DXF via ODA without persisting files."""
    raw_name = Path(file.filename or "upload.dwg").name
    safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw_name) or "upload.dwg"

    data = file.file.read(settings.max_upload_bytes + 1)
    if not data:
        raise InvalidRequestError("empty upload")
    if len(data) > settings.max_upload_bytes:
        raise FileTooLargeError("uploaded file exceeds MAX_UPLOAD_BYTES")
    if not is_dwg(safe_name, data[:512]):
        raise UnsupportedFormatError("expected a DWG file")

    with tempfile.TemporaryDirectory(prefix="dwg_convert_") as tmp_dir:
        tmp = Path(tmp_dir)
        src = tmp / (safe_name if safe_name.lower().endswith(".dwg") else f"{safe_name}.dwg")
        dst = tmp / f"{src.stem}.dxf"
        src.write_bytes(data)
        convert_dwg_to_dxf(src, dst, settings)
        dxf_bytes = dst.read_bytes()

    return Response(
        content=dxf_bytes,
        media_type="application/dxf",
        headers={"Content-Disposition": f'attachment; filename="{dst.name}"'},
    )
