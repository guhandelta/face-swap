"""Virtual staging image API."""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import settings
from .staging import STYLES, StageEngine, StageOptions, StagingError, decode_image, encode_png

STATIC = Path(__file__).parent / "static"
engine = StageEngine(settings)
app = FastAPI(title="Virtual Staging", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def get_engine() -> StageEngine:
    return engine


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(service: StageEngine = Depends(get_engine)):
    return {"status": "ready" if service.loaded else "setup_required",
            "dependencies_available": service.dependencies_available, "models_loaded": service.loaded,
            "local_files_only": settings.local_files_only}


@app.get("/api/styles")
def styles():
    return {"styles": list(STYLES)}


async def read_upload(upload: UploadFile, label: str):
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = await upload.read(limit + 1)
    if not data:
        raise HTTPException(400, f"The {label} image is empty.")
    if len(data) > limit:
        raise HTTPException(413, f"The {label} image exceeds {settings.max_upload_mb:g} MB.")
    try:
        return decode_image(data, settings.max_pixels)
    except StagingError as exc:
        raise HTTPException(400, f"{label.capitalize()}: {exc}") from exc


@app.post("/api/stage", responses={200: {"content": {"image/png": {}}}}, response_class=Response)
async def stage(
    room: UploadFile = File(..., description="Photo of the empty room"),
    reference: UploadFile | None = File(None, description="Optional furniture or style reference image"),
    mask: UploadFile | None = File(None, description="Optional black and white placement mask; white is editable"),
    style: str = Form("modern"),
    seed: int = Form(0, ge=0, le=2**32 - 1),
    steps: int = Form(30, ge=1, le=100),
    strength: float = Form(0.9, ge=0.1, le=1),
    reference_scale: float = Form(0.5, ge=0, le=1),
    service: StageEngine = Depends(get_engine),
):
    if style not in STYLES:
        raise HTTPException(422, "Choose a supported design style.")
    room_image = await read_upload(room, "room")
    reference_image = await read_upload(reference, "reference") if reference else None
    mask_image = await read_upload(mask, "mask") if mask else None
    try:
        result = await run_in_threadpool(service.stage, room_image, reference_image, mask_image,
                                         StageOptions(style, seed, steps, strength, reference_scale))
    except StagingError as exc:
        message = str(exc)
        status = 503 if message.startswith(("AI dependencies", "Could not load")) else 422
        raise HTTPException(status, message) from exc
    return Response(encode_png(result), media_type="image/png",
                    headers={"X-Virtual-Staging": "AI-generated furniture; original room pixels preserved outside placement mask"})
