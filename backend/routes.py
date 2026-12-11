"""Flask API routes and image validation for AI Object Detection Studio."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from .config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    BASE_CONFIDENCE,
    FRAME_MAX_DIM,
    INFERENCE_DEVICE,
    MAX_FRAME_BYTES,
    MAX_FRAME_MB,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
)
from .detector import InvalidImageError, detector

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _extract_extension(filename: str) -> str:
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].lower().strip()


def _parse_confidence(raw_value: str | None) -> float:
    if raw_value is None or raw_value == "":
        return BASE_CONFIDENCE
    try:
        parsed = float(raw_value)
    except ValueError:
        return BASE_CONFIDENCE
    return max(0.05, min(0.95, parsed))


@api_bp.get("/health")
def health_check():
    """Report backend readiness and lazy model state."""
    return jsonify(
        {
            "status": "ok",
            "model": "yolo26n",
            "device": INFERENCE_DEVICE,
            "model_loaded": detector.is_loaded,
            "max_upload_mb": MAX_UPLOAD_MB,
        }
    )


@api_bp.post("/detect/image")
def detect_image():
    """Validate uploaded image and run YOLO26n CPU object detection."""
    if "image" not in request.files:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "No image file provided. Expected form field 'image'.",
                }
            ),
            400,
        )

    uploaded = request.files["image"]
    filename = (uploaded.filename or "").strip()
    if not filename:
        return (
            jsonify({"status": "error", "error": "Selected file has no filename."}),
            400,
        )

    ext = _extract_extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        f"Unsupported file extension '.{ext or 'none'}'. "
                        "Allowed formats: PNG, JPG, JPEG, WEBP."
                    ),
                }
            ),
            415,
        )

    mime_type = (uploaded.mimetype or "").lower().strip()
    if mime_type not in ALLOWED_MIME_TYPES:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        f"Unsupported MIME type '{mime_type or 'unknown'}'. "
                        "Allowed types: image/png, image/jpeg, image/webp."
                    ),
                }
            ),
            415,
        )

    image_bytes = uploaded.read()
    if not image_bytes:
        return (
            jsonify({"status": "error", "error": "Uploaded image file is empty."}),
            400,
        )

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": f"Image exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
                }
            ),
            413,
        )

    conf = _parse_confidence(request.form.get("conf") or request.args.get("conf"))

    try:
        payload = detector.detect_image(image_bytes=image_bytes, conf=conf)
    except InvalidImageError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except Exception:
        current_app.logger.exception("YOLO26n inference failed")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Object detection failed during model inference.",
                }
            ),
            500,
        )

    return jsonify(payload), 200


@api_bp.post("/detect/frame")
def detect_frame():
    """Validate captured webcam frame and run CPU YOLO26n object detection."""
    if "frame" not in request.files:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "No frame provided. Expected form field 'frame'.",
                }
            ),
            400,
        )

    uploaded = request.files["frame"]
    mime_type = (uploaded.mimetype or "").lower().strip()
    if mime_type and mime_type not in ALLOWED_MIME_TYPES:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": (
                        f"Unsupported frame MIME type '{mime_type}'. "
                        "Expected image/jpeg, image/png, or image/webp."
                    ),
                }
            ),
            415,
        )

    filename = (uploaded.filename or "").strip()
    if filename:
        ext = _extract_extension(filename)
        if ext and ext not in ALLOWED_EXTENSIONS:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": f"Unsupported frame extension '.{ext}'.",
                    }
                ),
                415,
            )

    frame_bytes = uploaded.read()
    if not frame_bytes:
        return (
            jsonify({"status": "error", "error": "Captured frame payload is empty."}),
            400,
        )

    if len(frame_bytes) > MAX_FRAME_BYTES:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": f"Frame exceeds maximum allowed size of {MAX_FRAME_MB} MB.",
                }
            ),
            413,
        )

    conf = _parse_confidence(request.form.get("conf") or request.args.get("conf"))

    try:
        payload = detector.detect_frame(
            frame_bytes=frame_bytes,
            conf=conf,
            max_dim=FRAME_MAX_DIM,
        )
    except InvalidImageError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except Exception:
        current_app.logger.exception("YOLO26n live frame inference failed")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Object detection failed while processing live frame.",
                }
            ),
            500,
        )

    return jsonify(payload), 200
