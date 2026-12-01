"""FastAPI endpoints for document OCR and field extraction."""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import settings
from .ocr import DocumentProcessor, DocumentError, decode_image

STATIC = Path(__file__).parent / "static"
processor = DocumentProcessor(settings)


def get_processor() -> DocumentProcessor:
    return processor


app = FastAPI(title="Document OCR", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(service: DocumentProcessor = Depends(get_processor)):
    return {"status": "ok" if service.ready else "ocr_unavailable", "engine": "tesseract", "ready": service.ready}


async def read_image(upload: UploadFile):
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = await upload.read(limit + 1)
    if not data:
        raise HTTPException(400, "The image is empty.")
    if len(data) > limit:
        raise HTTPException(413, f"The image is larger than {settings.max_upload_mb:g} MB.")
    try:
        return decode_image(data, settings.max_side)
    except DocumentError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/detect")
async def detect(image: UploadFile = File(...), service: DocumentProcessor = Depends(get_processor)):
    """Detect text lines and their image-space bounding boxes."""
    img = await read_image(image)
    try:
        return await run_in_threadpool(service.detect, img)
    except DocumentError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/extract")
async def extract(
    image: UploadFile = File(...),
    document_type: str = Form("auto", pattern="^(auto|invoice|receipt|id)$"),
    service: DocumentProcessor = Depends(get_processor),
):
    """OCR an image and return text, geometry and document-specific fields."""
    img = await read_image(image)
    try:
        return await run_in_threadpool(service.extract, img, document_type)
    except DocumentError as exc:
        raise HTTPException(503, str(exc)) from exc
