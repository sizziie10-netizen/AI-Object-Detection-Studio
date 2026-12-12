"""Configuration constants for AI Object Detection Studio backend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = INSTANCE_DIR / "detection_studio.db"
WEIGHTS_DIR = BASE_DIR / "weights"
MODEL_FILENAME = "yolo26n.pt"
MODEL_PATH = WEIGHTS_DIR / MODEL_FILENAME

INFERENCE_DEVICE = "cpu"
BASE_CONFIDENCE = 0.25
TRACKING_BASE_CONFIDENCE = 0.10
TRACKER_CONFIG = "bytetrack.yaml"

MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

FRAME_MAX_DIM = 640
FRAME_IMG_SIZE = 640
MAX_FRAME_MB = 2
MAX_FRAME_BYTES = MAX_FRAME_MB * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
ALLOWED_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
}

HOST = "127.0.0.1"
PORT = 5000
