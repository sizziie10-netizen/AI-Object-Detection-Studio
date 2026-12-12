"""Flask API routes and image validation for AI Object Detection Studio."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Blueprint, Response, current_app, jsonify, request

from .config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    BASE_CONFIDENCE,
    DB_PATH,
    FRAME_MAX_DIM,
    INFERENCE_DEVICE,
    MAX_FRAME_BYTES,
    MAX_FRAME_MB,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MODEL_PATH,
    TRACKING_BASE_CONFIDENCE,
)
from .database import (
    SESSION_UID_PATTERN,
    ValidationError,
    build_session_csv,
    delete_session,
    get_analytics,
    get_session,
    list_sessions,
    save_session,
    utc_now_iso,
)
from .detector import InvalidImageError, ModelLoadError, detector

api_bp = Blueprint("api", __name__, url_prefix="/api")


def _extract_extension(filename: str) -> str:
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].lower().strip()


def _parse_bool(raw_value: str | None) -> bool:
    if raw_value is None:
        return False
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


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
            "weights_cached": MODEL_PATH.exists(),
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
    except ModelLoadError as exc:
        current_app.logger.exception("YOLO26n model loading failed")
        return jsonify({"status": "error", "error": str(exc)}), 503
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

    # Persist lightweight metadata summary for this image detection session.
    try:
        class_stats: dict[str, dict[str, float | int]] = {}
        for det in payload.get("detections", []):
            label = det["label"]
            entry = class_stats.setdefault(label, {"count": 0, "_conf_sum": 0.0})
            entry["count"] = int(entry["count"]) + 1
            entry["_conf_sum"] = float(entry["_conf_sum"]) + float(det["confidence"])

        normalized_classes = [
            {
                "class_name": label,
                "detection_count": int(stats["count"]),
                "avg_confidence": round(float(stats["_conf_sum"]) / int(stats["count"]), 4),
            }
            for label, stats in class_stats.items()
        ]
        now_iso = utc_now_iso()
        saved, _created = save_session(
            {
                "session_type": "image",
                "source_name": Path(filename).name,
                "model_name": payload.get("model", "yolo26n"),
                "device": payload.get("device", INFERENCE_DEVICE),
                "tracking_enabled": False,
                "started_at": now_iso,
                "ended_at": now_iso,
                "duration_sec": round(float(payload.get("inference_ms", 0.0)) / 1000.0, 3),
                "frames_processed": 1,
                "total_detections": int(payload.get("count", 0)),
                "avg_confidence": float(payload.get("avg_confidence", 0.0)),
                "avg_inference_ms": float(payload.get("inference_ms", 0.0)),
                "unique_tracked_objects": 0,
                "class_counts": normalized_classes,
            },
            db_path=current_app.config.get("DB_PATH", DB_PATH),
        )
        payload["session_uid"] = saved["session_uid"]
    except Exception:
        current_app.logger.exception("Failed to record image session in SQLite")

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

    track_enabled = _parse_bool(request.form.get("track") or request.args.get("track"))
    raw_conf = request.form.get("conf") or request.args.get("conf")
    conf = (
        TRACKING_BASE_CONFIDENCE
        if track_enabled and (raw_conf is None or raw_conf == "")
        else _parse_confidence(raw_conf)
    )

    try:
        payload = detector.detect_frame(
            frame_bytes=frame_bytes,
            conf=conf,
            max_dim=FRAME_MAX_DIM,
            track=track_enabled,
        )
    except InvalidImageError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except ModelLoadError as exc:
        current_app.logger.exception("YOLO26n model loading failed")
        return jsonify({"status": "error", "error": str(exc)}), 503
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


@api_bp.post("/tracking/reset")
def reset_tracking():
    """Reset ByteTrack state and unique track statistics without reloading YOLO26n."""
    result = detector.reset_tracking()
    return jsonify(result), 200


@api_bp.get("/sessions")
def api_list_sessions():
    """List saved detection sessions from SQLite with optional filters."""
    search = request.args.get("search", "")
    session_type = request.args.get("type", "all")
    try:
        min_conf = float(request.args.get("min_conf", "0") or 0.0)
    except ValueError:
        min_conf = 0.0
    try:
        limit = int(request.args.get("limit", "100") or 100)
        offset = int(request.args.get("offset", "0") or 0)
    except ValueError:
        return jsonify({"status": "error", "error": "Invalid pagination parameters."}), 400

    db_path = current_app.config.get("DB_PATH", DB_PATH)
    result = list_sessions(
        search=search,
        session_type=session_type,
        min_conf=min_conf,
        limit=limit,
        offset=offset,
        db_path=db_path,
    )
    return jsonify({"status": "ok", **result}), 200


@api_bp.post("/sessions")
def api_create_session():
    """Validate and save a completed webcam detection session in SQLite."""
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"status": "error", "error": "Expected valid JSON body."}), 400

    db_path = current_app.config.get("DB_PATH", DB_PATH)
    try:
        session, created = save_session(payload, db_path=db_path)
    except ValidationError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400
    except Exception:
        current_app.logger.exception("Failed to save detection session")
        return jsonify({"status": "error", "error": "Unable to save session."}), 500

    return jsonify({"status": "ok", "created": created, "session": session}), (201 if created else 200)


@api_bp.get("/sessions/<session_uid>")
def api_get_session(session_uid: str):
    """Fetch complete details for a single saved session."""
    if not SESSION_UID_PATTERN.match(session_uid):
        return jsonify({"status": "error", "error": "Invalid session ID."}), 400

    db_path = current_app.config.get("DB_PATH", DB_PATH)
    session = get_session(session_uid, db_path=db_path)
    if session is None:
        return jsonify({"status": "error", "error": "Session not found."}), 404
    return jsonify({"status": "ok", "session": session}), 200


@api_bp.delete("/sessions/<session_uid>")
def api_delete_session(session_uid: str):
    """Delete an individual session and its cascaded class counts."""
    if not SESSION_UID_PATTERN.match(session_uid):
        return jsonify({"status": "error", "error": "Invalid session ID."}), 400

    db_path = current_app.config.get("DB_PATH", DB_PATH)
    deleted = delete_session(session_uid, db_path=db_path)
    if not deleted:
        return jsonify({"status": "error", "error": "Session not found."}), 404
    return jsonify({"status": "ok", "deleted": True, "session_uid": session_uid}), 200


@api_bp.get("/sessions/<session_uid>/export")
def api_export_session(session_uid: str):
    """Export a saved session summary and class breakdown as CSV or JSON."""
    if not SESSION_UID_PATTERN.match(session_uid):
        return jsonify({"status": "error", "error": "Invalid session ID."}), 400

    fmt = (request.args.get("format", "json") or "json").strip().lower()
    if fmt not in {"csv", "json"}:
        return jsonify({"status": "error", "error": "Export format must be 'csv' or 'json'."}), 400

    db_path = current_app.config.get("DB_PATH", DB_PATH)
    session = get_session(session_uid, db_path=db_path)
    if session is None:
        return jsonify({"status": "error", "error": "Session not found."}), 404

    if fmt == "csv":
        csv_body = build_session_csv(session)
        return Response(
            csv_body,
            status=200,
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_uid}.csv"'},
        )

    json_body = json.dumps({"status": "ok", "session": session}, indent=2)
    return Response(
        json_body,
        status=200,
        mimetype="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{session_uid}.json"'},
    )


@api_bp.get("/analytics")
def api_analytics():
    """Return SQLite-computed detection analytics across all stored sessions."""
    db_path = current_app.config.get("DB_PATH", DB_PATH)
    return jsonify(get_analytics(db_path=db_path)), 200
