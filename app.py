"""FastAPI backend for Face Mask Detection."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.mask_detector import MaskDetector

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "masks" / "images"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Face Mask Detection", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_DET: MaskDetector | None = None


def get_det() -> MaskDetector:
    global _DET
    if _DET is None:
        if not (PROC_DIR / "mask_model.pkl").exists():
            raise HTTPException(status_code=503, detail="Mask model not trained yet.")
        _DET = MaskDetector(PROC_DIR)
    return _DET


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metrics")
def metrics() -> Any:
    return json.loads((PROC_DIR / "metrics.json").read_text(encoding="utf-8"))


@app.get("/api/images")
def list_images() -> list[dict[str, Any]]:
    return get_det().images[:120]


@app.get("/api/space3d")
def space3d() -> Any:
    return json.loads((PROC_DIR / "space_3d.json").read_text(encoding="utf-8"))


@app.get("/api/image/{filename}")
def get_image(filename: str) -> FileResponse:
    p = RAW_DIR / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(p)


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)) -> dict[str, Any]:
    img = Image.open(io.BytesIO(await file.read()))
    return get_det().detect_and_classify(img)
