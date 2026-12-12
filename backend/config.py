"""Configuration constants for AI Object Detection Studio backend."""

from __future__ import annotations

import os
from pathlib import Path


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = Path(os.environ.get("DB_PATH", str(INSTANCE_DIR / "detection_studio.db")))

WEIGHTS_DIR = Path(os.environ.get("WEIGHTS_DIR", str(BASE_DIR / "weights")))
MODEL_FILENAME = "yolo26n.pt"
MODEL_PATH = WEIGHTS_DIR / MODEL_FILENAME
YOLO_CONFIG_DIR = Path(
    os.environ.get("YOLO_CONFIG_DIR", str(WEIGHTS_DIR / ".ultralytics"))
)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

INFERENCE_DEVICE = "cpu"
TORCH_NUM_THREADS = _env_int("TORCH_NUM_THREADS", 1, minimum=1)
os.environ.setdefault("OMP_NUM_THREADS", str(TORCH_NUM_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(TORCH_NUM_THREADS))
BASE_CONFIDENCE = 0.25
TRACKING_BASE_CONFIDENCE = 0.10
TRACKER_CONFIG = "bytetrack.yaml"

IMAGE_MAX_DIM = _env_int("IMAGE_MAX_DIM", 1280, minimum=320)
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 10, minimum=1)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

FRAME_MAX_DIM = _env_int("FRAME_MAX_DIM", 640, minimum=160)
FRAME_IMG_SIZE = _env_int("FRAME_IMG_SIZE", 640, minimum=160)
MAX_FRAME_MB = 2
MAX_FRAME_BYTES = MAX_FRAME_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
ALLOWED_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
}

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = _env_int("PORT", 5000, minimum=1)
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
