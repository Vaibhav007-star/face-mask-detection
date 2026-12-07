# Face Mask Detection

> Roadmap #33 (Advanced, Priority 3/5) — Multi-face Mask Detection over **853 real Pascal-VOC crowd images** (`andrewmvd/face-mask-detection`), combining OpenCV Haar face detection, lower-face HSV/edge mask classification, and a **Three.js 3D Face-Crop Feature Space**.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.mask_detector
uvicorn app:app --host 127.0.0.1 --port 8022
```

## Run Tests
```bash
python -m pytest -v
```
