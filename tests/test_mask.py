"""Tests for Face Mask Detection."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from src.mask_detector import extract_face_features


def test_face_feature_shape() -> None:
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    vec = extract_face_features(arr)
    assert vec.shape == (106,)


def test_mask_api_when_trained() -> None:
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (proc_dir / "mask_model.pkl").exists():
        return
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["accuracy"] > 0.80

    img = Image.new("RGB", (128, 128), color=(180, 140, 120))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    res = client.post("/api/detect", files={"file": ("face.jpg", buf, "image/jpeg")})
    assert res.status_code == 200
    assert len(res.json()["detections"]) >= 1
