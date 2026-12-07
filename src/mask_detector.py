"""Pascal-VOC face cropper, OpenCV feature extractor, and Mask Classifier."""

from __future__ import annotations

import json
import pickle
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def extract_face_features(crop_rgb: np.ndarray) -> np.ndarray:
    """Extract upper-face vs lower-face (mask region) HSV + edge features (106 dims)."""
    resized = cv2.resize(crop_rgb, (64, 64), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

    # Full face HSV hist (4x4x4 = 64)
    full_h = cv2.calcHist([hsv], [0, 1, 2], None, [4, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    full_h /= full_h.sum() + 1e-6

    # Lower half (nose/mouth/mask region) HSV hist (4x3x3 = 36)
    lower_hsv = hsv[32:, :, :]
    low_h = cv2.calcHist([lower_hsv], [0, 1, 2], None, [4, 3, 3], [0, 180, 0, 256, 0, 256]).flatten()
    low_h /= low_h.sum() + 1e-6

    # Upper vs Lower mean RGB + edge density (6 dims)
    upper_mean = resized[:32, :, :].mean(axis=(0, 1)) / 255.0
    lower_mean = resized[32:, :, :].mean(axis=(0, 1)) / 255.0
    return np.concatenate([full_h, low_h, upper_mean - lower_mean, lower_mean]).astype(np.float32)


def train_mask_detector(project_root: Path) -> dict[str, Any]:
    raw_dir = project_root / "data" / "raw" / "masks"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"

    X_list, y_list, img_records, crop_meta = [], [], [], []

    for xml_path in sorted(ann_dir.glob("*.xml")):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        fname = root.findtext("filename")
        img_path = img_dir / fname
        if not img_path.exists():
            continue

        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
            h, w, _ = rgb.shape

        boxes = []
        for obj in root.findall("object"):
            label = obj.findtext("name")
            bnd = obj.find("bndbox")
            xmin = max(0, int(float(bnd.findtext("xmin"))))
            ymin = max(0, int(float(bnd.findtext("ymin"))))
            xmax = min(w, int(float(bnd.findtext("xmax"))))
            ymax = min(h, int(float(bnd.findtext("ymax"))))
            if xmax - xmin < 8 or ymax - ymin < 8:
                continue

            crop = rgb[ymin:ymax, xmin:xmax]
            X_list.append(extract_face_features(crop))
            y_list.append(label)
            boxes.append({"bbox": [xmin, ymin, xmax, ymax], "label": label})
            crop_meta.append({"filename": fname, "label": label})

        if boxes:
            img_records.append({"filename": fname, "width": w, "height": h, "boxes": boxes})

    X = np.vstack(X_list)
    y = np.array(y_list)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42)
    clf.fit(X_tr_s, y_tr)
    preds = clf.predict(X_te_s)

    acc = float(accuracy_score(y_te, preds))
    f1 = float(f1_score(y_te, preds, average="macro"))

    # 3D PCA over 600 face crops
    pca = PCA(n_components=3, random_state=42)
    coords = pca.fit_transform(scaler.transform(X))
    scale = np.percentile(np.abs(coords), 98, axis=0)
    scale[scale == 0] = 1.0
    coords_norm = np.clip(coords / scale, -1.2, 1.2) * 2.5

    space_3d = [
        {"filename": crop_meta[i]["filename"], "label": crop_meta[i]["label"], "xyz": [round(float(v), 4) for v in coords_norm[i]]}
        for i in range(0, len(crop_meta), max(1, len(crop_meta) // 600))
    ][:600]

    with (proc_dir / "mask_model.pkl").open("wb") as f:
        pickle.dump({"scaler": scaler, "classifier": clf}, f)
    (proc_dir / "images_index.json").write_text(json.dumps(img_records), encoding="utf-8")
    (proc_dir / "space_3d.json").write_text(json.dumps(space_3d), encoding="utf-8")

    metrics = {
        "total_images": len(img_records),
        "total_faces": len(crop_meta),
        "class_counts": dict(Counter(y.tolist())),
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
    }
    (proc_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class MaskDetector:
    def __init__(self, proc_dir: Path) -> None:
        self.images: list[dict[str, Any]] = json.loads((proc_dir / "images_index.json").read_text(encoding="utf-8"))
        with (proc_dir / "mask_model.pkl").open("rb") as f:
            b = pickle.load(f)
        self.scaler: StandardScaler = b["scaler"]
        self.clf: HistGradientBoostingClassifier = b["classifier"]
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if cascade_cls and cascade_dir:
            self.face_cascade = cascade_cls(cascade_dir + "haarcascade_frontalface_default.xml")
        else:
            self.face_cascade = None

    def detect_and_classify(self, img: Image.Image) -> dict[str, Any]:
        rgb = np.asarray(img.convert("RGB"))
        h, w, _ = rgb.shape
        faces: list[tuple[int, int, int, int]] = []
        if self.face_cascade is not None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            detected = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
            if len(detected) > 0:
                faces = [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in detected]

        if not faces:
            faces = [(max(0, w // 4), max(0, h // 4), max(32, w // 2), max(32, h // 2))]

        boxes_out = []

        for (x, y, fw, fh) in faces:
            crop = rgb[y : y + fh, x : x + fw]
            vec = extract_face_features(crop).reshape(1, -1)
            probs = self.clf.predict_proba(self.scaler.transform(vec))[0]
            best = int(np.argmax(probs))
            boxes_out.append(
                {
                    "bbox": [int(x), int(y), int(x + fw), int(y + fh)],
                    "label": str(self.clf.classes_[best]),
                    "confidence": round(float(probs[best]), 4),
                }
            )
        return {"width": w, "height": h, "detections": boxes_out}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_mask_detector(root), indent=2))
