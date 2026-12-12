"""Lightweight SQLite persistence and analytics for AI Object Detection Studio."""

from __future__ import annotations

import csv
import io
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH

SESSION_UID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


class ValidationError(ValueError):
    """Raised when incoming session metadata fails validation."""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with seconds precision."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_session_uid() -> str:
    """Generate a collision-resistant session identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"SES-{stamp}-{suffix}"


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite schema and indexes idempotently with zero seed records."""
    conn = _connect(db_path)
    try:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS detection_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_uid TEXT UNIQUE NOT NULL,
                    session_type TEXT NOT NULL CHECK (session_type IN ('image', 'webcam')),
                    source_name TEXT NOT NULL,
                    model_name TEXT NOT NULL DEFAULT 'yolo26n',
                    device TEXT NOT NULL DEFAULT 'cpu',
                    tracking_enabled INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    ended_at TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    frames_processed INTEGER NOT NULL DEFAULT 1,
                    total_detections INTEGER NOT NULL DEFAULT 0,
                    avg_confidence REAL NOT NULL DEFAULT 0.0,
                    avg_inference_ms REAL NOT NULL DEFAULT 0.0,
                    unique_tracked_objects INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS session_class_counts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES detection_sessions(id) ON DELETE CASCADE,
                    class_name TEXT NOT NULL,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    avg_confidence REAL NOT NULL DEFAULT 0.0,
                    UNIQUE(session_id, class_name)
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_started_at
                    ON detection_sessions(started_at DESC);

                CREATE INDEX IF NOT EXISTS idx_class_counts_class_name
                    ON session_class_counts(class_name);
                """
            )
    finally:
        conn.close()


def _parse_non_negative_int(value: Any, field: str, minimum: int = 0) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{field}' must be an integer.") from exc
    if parsed < minimum:
        raise ValidationError(f"Field '{field}' must be >= {minimum}.")
    return parsed


def _parse_non_negative_float(
    value: Any,
    field: str,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{field}' must be a number.") from exc
    if parsed < minimum or (maximum is not None and parsed > maximum):
        bound_msg = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValidationError(f"Field '{field}' must be {bound_msg}.")
    return parsed


def _normalize_class_entries(raw_classes: Any) -> list[dict[str, Any]]:
    """Normalize dict or list class breakdown into validated rows."""
    if raw_classes is None:
        return []

    entries: list[dict[str, Any]] = []
    if isinstance(raw_classes, dict):
        for name, val in raw_classes.items():
            cls_name = str(name).strip()[:64]
            if not cls_name:
                raise ValidationError("Class name cannot be empty.")
            if isinstance(val, dict):
                count = _parse_non_negative_int(val.get("count", 0), f"class_counts.{cls_name}.count", 0)
                conf = _parse_non_negative_float(val.get("avg_confidence", 0.0), f"class_counts.{cls_name}.avg_confidence", 0.0, 1.0)
            else:
                count = _parse_non_negative_int(val, f"class_counts.{cls_name}", 0)
                conf = 0.0
            if count > 0:
                entries.append(
                    {
                        "class_name": cls_name,
                        "detection_count": count,
                        "avg_confidence": round(conf, 4),
                    }
                )
        return entries

    if isinstance(raw_classes, list):
        for idx, item in enumerate(raw_classes):
            if not isinstance(item, dict):
                raise ValidationError(f"class_counts[{idx}] must be an object.")
            cls_name = str(item.get("class_name") or item.get("label") or "").strip()[:64]
            if not cls_name:
                raise ValidationError(f"class_counts[{idx}].class_name is required.")
            count = _parse_non_negative_int(
                item.get("detection_count", item.get("count", 0)),
                f"class_counts[{idx}].detection_count",
                0,
            )
            conf = _parse_non_negative_float(
                item.get("avg_confidence", 0.0),
                f"class_counts[{idx}].avg_confidence",
                0.0,
                1.0,
            )
            if count > 0:
                entries.append(
                    {
                        "class_name": cls_name,
                        "detection_count": count,
                        "avg_confidence": round(conf, 4),
                    }
                )
        return entries

    raise ValidationError("Field 'class_counts' must be an object or array.")


def validate_session_payload(payload: Any) -> dict[str, Any]:
    """Validate and sanitize an incoming detection session payload."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    raw_uid = payload.get("session_uid")
    if raw_uid is not None and str(raw_uid).strip() != "":
        session_uid = str(raw_uid).strip()
        if not SESSION_UID_PATTERN.match(session_uid):
            raise ValidationError("Invalid 'session_uid' format.")
    else:
        session_uid = generate_session_uid()

    session_type = str(payload.get("session_type", "")).strip().lower()
    if session_type not in {"image", "webcam"}:
        raise ValidationError("Field 'session_type' must be 'image' or 'webcam'.")

    source_name = str(payload.get("source_name", "")).strip()[:160]
    if not source_name:
        raise ValidationError("Field 'source_name' is required.")

    model_name = str(payload.get("model_name", "yolo26n")).strip()[:64] or "yolo26n"
    device = str(payload.get("device", "cpu")).strip()[:32] or "cpu"
    tracking_enabled = 1 if bool(payload.get("tracking_enabled", False)) else 0

    started_at = str(payload.get("started_at") or utc_now_iso()).strip()[:40]
    ended_at = str(payload.get("ended_at") or started_at).strip()[:40]

    duration_sec = round(
        _parse_non_negative_float(payload.get("duration_sec", 0.0), "duration_sec", 0.0),
        3,
    )
    frames_processed = _parse_non_negative_int(
        payload.get("frames_processed", 1),
        "frames_processed",
        1,
    )
    total_detections = _parse_non_negative_int(
        payload.get("total_detections", 0),
        "total_detections",
        0,
    )
    avg_confidence = round(
        _parse_non_negative_float(payload.get("avg_confidence", 0.0), "avg_confidence", 0.0, 1.0),
        4,
    )
    avg_inference_ms = round(
        _parse_non_negative_float(payload.get("avg_inference_ms", 0.0), "avg_inference_ms", 0.0),
        2,
    )
    unique_tracked_objects = _parse_non_negative_int(
        payload.get("unique_tracked_objects", 0),
        "unique_tracked_objects",
        0,
    )
    if not tracking_enabled:
        unique_tracked_objects = 0

    class_entries = _normalize_class_entries(payload.get("class_counts"))

    return {
        "session_uid": session_uid,
        "session_type": session_type,
        "source_name": source_name,
        "model_name": model_name,
        "device": device,
        "tracking_enabled": tracking_enabled,
        "started_at": started_at,
        "ended_at": ended_at,
        "duration_sec": duration_sec,
        "frames_processed": frames_processed,
        "total_detections": total_detections,
        "avg_confidence": avg_confidence,
        "avg_inference_ms": avg_inference_ms,
        "unique_tracked_objects": unique_tracked_objects,
        "classes": class_entries,
    }


def _row_to_session(row: sqlite3.Row, classes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "session_uid": row["session_uid"],
        "session_type": row["session_type"],
        "source_name": row["source_name"],
        "model_name": row["model_name"],
        "device": row["device"],
        "tracking_enabled": bool(row["tracking_enabled"]),
        "started_at": row["started_at"],
        "ended_at": row["ended_at"],
        "duration_sec": row["duration_sec"],
        "frames_processed": row["frames_processed"],
        "total_detections": row["total_detections"],
        "avg_confidence": row["avg_confidence"],
        "avg_inference_ms": row["avg_inference_ms"],
        "unique_tracked_objects": row["unique_tracked_objects"],
        "created_at": row["created_at"],
        "classes": classes,
    }


def _fetch_classes_for_session_ids(
    conn: sqlite3.Connection,
    session_ids: list[int],
) -> dict[int, list[dict[str, Any]]]:
    if not session_ids:
        return {}
    placeholders = ",".join("?" for _ in session_ids)
    rows = conn.execute(
        f"""
        SELECT session_id, class_name, detection_count, avg_confidence
        FROM session_class_counts
        WHERE session_id IN ({placeholders})
        ORDER BY detection_count DESC, class_name ASC
        """,
        session_ids,
    ).fetchall()

    grouped: dict[int, list[dict[str, Any]]] = {sid: [] for sid in session_ids}
    for row in rows:
        grouped[row["session_id"]].append(
            {
                "class_name": row["class_name"],
                "detection_count": row["detection_count"],
                "avg_confidence": row["avg_confidence"],
            }
        )
    return grouped


def save_session(payload: dict[str, Any], db_path: Path = DB_PATH) -> tuple[dict[str, Any], bool]:
    """Persist a validated session atomically; idempotent on duplicate session_uid."""
    data = validate_session_payload(payload)
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT * FROM detection_sessions WHERE session_uid = ?",
            (data["session_uid"],),
        ).fetchone()
        if existing is not None:
            classes = _fetch_classes_for_session_ids(conn, [existing["id"]]).get(existing["id"], [])
            return _row_to_session(existing, classes), False

        with conn:
            cursor = conn.execute(
                """
                INSERT INTO detection_sessions (
                    session_uid, session_type, source_name, model_name, device,
                    tracking_enabled, started_at, ended_at, duration_sec,
                    frames_processed, total_detections, avg_confidence,
                    avg_inference_ms, unique_tracked_objects
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["session_uid"],
                    data["session_type"],
                    data["source_name"],
                    data["model_name"],
                    data["device"],
                    data["tracking_enabled"],
                    data["started_at"],
                    data["ended_at"],
                    data["duration_sec"],
                    data["frames_processed"],
                    data["total_detections"],
                    data["avg_confidence"],
                    data["avg_inference_ms"],
                    data["unique_tracked_objects"],
                ),
            )
            session_id = cursor.lastrowid
            if data["classes"]:
                conn.executemany(
                    """
                    INSERT INTO session_class_counts (
                        session_id, class_name, detection_count, avg_confidence
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            session_id,
                            entry["class_name"],
                            entry["detection_count"],
                            entry["avg_confidence"],
                        )
                        for entry in data["classes"]
                    ],
                )

        row = conn.execute(
            "SELECT * FROM detection_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        classes = _fetch_classes_for_session_ids(conn, [session_id]).get(session_id, [])
        return _row_to_session(row, classes), True
    except sqlite3.IntegrityError:
        existing = conn.execute(
            "SELECT * FROM detection_sessions WHERE session_uid = ?",
            (data["session_uid"],),
        ).fetchone()
        if existing is not None:
            classes = _fetch_classes_for_session_ids(conn, [existing["id"]]).get(existing["id"], [])
            return _row_to_session(existing, classes), False
        raise
    finally:
        conn.close()


def list_sessions(
    search: str = "",
    session_type: str = "all",
    min_conf: float = 0.0,
    limit: int = 100,
    offset: int = 0,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Query saved sessions with parameterized filters."""
    conn = _connect(db_path)
    try:
        where_clauses: list[str] = []
        params: list[Any] = []

        norm_type = (session_type or "all").strip().lower()
        if norm_type in {"image", "webcam"}:
            where_clauses.append("s.session_type = ?")
            params.append(norm_type)

        if min_conf > 0.0:
            where_clauses.append("s.avg_confidence >= ?")
            params.append(min_conf)

        clean_search = (search or "").strip().lower()
        if clean_search:
            like_term = f"%{clean_search}%"
            where_clauses.append(
                """
                (
                    LOWER(s.session_uid) LIKE ?
                    OR LOWER(s.source_name) LIKE ?
                    OR LOWER(s.session_type) LIKE ?
                    OR EXISTS (
                        SELECT 1 FROM session_class_counts c
                        WHERE c.session_id = s.id AND LOWER(c.class_name) LIKE ?
                    )
                )
                """
            )
            params.extend([like_term, like_term, like_term, like_term])

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        total_stored = conn.execute("SELECT COUNT(*) FROM detection_sessions").fetchone()[0]
        total_matching = conn.execute(
            f"SELECT COUNT(*) FROM detection_sessions s {where_sql}",
            params,
        ).fetchone()[0]

        safe_limit = max(1, min(250, int(limit)))
        safe_offset = max(0, int(offset))

        rows = conn.execute(
            f"""
            SELECT s.*
            FROM detection_sessions s
            {where_sql}
            ORDER BY s.started_at DESC, s.id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, safe_limit, safe_offset],
        ).fetchall()

        session_ids = [row["id"] for row in rows]
        classes_map = _fetch_classes_for_session_ids(conn, session_ids)
        sessions = [_row_to_session(row, classes_map.get(row["id"], [])) for row in rows]

        return {
            "total_stored": total_stored,
            "total_matching": total_matching,
            "sessions": sessions,
        }
    finally:
        conn.close()


def get_session(session_uid: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Fetch a single session with its class breakdown by session_uid."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM detection_sessions WHERE session_uid = ?",
            (session_uid,),
        ).fetchone()
        if row is None:
            return None
        classes = _fetch_classes_for_session_ids(conn, [row["id"]]).get(row["id"], [])
        return _row_to_session(row, classes)
    finally:
        conn.close()


def delete_session(session_uid: str, db_path: Path = DB_PATH) -> bool:
    """Delete a session by session_uid; cascades to session_class_counts."""
    conn = _connect(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "DELETE FROM detection_sessions WHERE session_uid = ?",
                (session_uid,),
            )
        return cursor.rowcount > 0
    finally:
        conn.close()


def get_analytics(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Compute SQLite aggregate analytics across all stored detection sessions."""
    conn = _connect(db_path)
    try:
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_sessions,
                COALESCE(SUM(CASE WHEN session_type = 'image' THEN 1 ELSE 0 END), 0) AS image_sessions,
                COALESCE(SUM(CASE WHEN session_type = 'webcam' THEN 1 ELSE 0 END), 0) AS webcam_sessions,
                COALESCE(SUM(total_detections), 0) AS total_detections,
                COALESCE(SUM(frames_processed), 0) AS total_frames,
                COALESCE(SUM(unique_tracked_objects), 0) AS total_unique_tracked,
                COALESCE(AVG(duration_sec), 0.0) AS avg_duration_sec,
                CASE
                    WHEN COALESCE(SUM(total_detections), 0) > 0
                    THEN SUM(avg_confidence * total_detections) / SUM(total_detections)
                    ELSE 0.0
                END AS weighted_avg_confidence
            FROM detection_sessions
            """
        ).fetchone()

        class_rows = conn.execute(
            """
            SELECT
                class_name,
                COALESCE(SUM(detection_count), 0) AS total_count,
                CASE
                    WHEN COALESCE(SUM(detection_count), 0) > 0
                    THEN SUM(avg_confidence * detection_count) / SUM(detection_count)
                    ELSE 0.0
                END AS avg_confidence
            FROM session_class_counts
            GROUP BY class_name
            ORDER BY total_count DESC, class_name ASC
            LIMIT 10
            """
        ).fetchall()

        total_class_detections = sum(r["total_count"] for r in class_rows) or 0
        top_classes = [
            {
                "class_name": r["class_name"],
                "total_count": int(r["total_count"]),
                "avg_confidence": round(float(r["avg_confidence"]), 4),
                "share_pct": round((r["total_count"] / total_class_detections) * 100.0, 1)
                if total_class_detections > 0
                else 0.0,
            }
            for r in class_rows
        ]

        activity_rows = conn.execute(
            """
            SELECT
                SUBSTR(started_at, 1, 13) || ':00' AS bucket,
                COUNT(*) AS session_count,
                COALESCE(SUM(total_detections), 0) AS detection_count
            FROM detection_sessions
            GROUP BY bucket
            ORDER BY bucket DESC
            LIMIT 24
            """
        ).fetchall()

        activity_over_time = [
            {
                "bucket": r["bucket"],
                "session_count": int(r["session_count"]),
                "detection_count": int(r["detection_count"]),
            }
            for r in reversed(activity_rows)
        ]

        return {
            "status": "ok",
            "summary": {
                "total_sessions": int(summary_row["total_sessions"]),
                "image_sessions": int(summary_row["image_sessions"]),
                "webcam_sessions": int(summary_row["webcam_sessions"]),
                "total_detections": int(summary_row["total_detections"]),
                "total_frames": int(summary_row["total_frames"]),
                "unique_tracked_ids": int(summary_row["total_unique_tracked"]),
                "avg_duration_sec": round(float(summary_row["avg_duration_sec"]), 2),
                "avg_confidence": round(float(summary_row["weighted_avg_confidence"]), 4),
            },
            "top_classes": top_classes,
            "activity_over_time": activity_over_time,
        }
    finally:
        conn.close()


def build_session_csv(session: dict[str, Any]) -> str:
    """Serialize a session summary and its class counts to CSV."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["Section", "Field", "Value"])
    writer.writerow(["Session", "Session UID", session["session_uid"]])
    writer.writerow(["Session", "Session Type", session["session_type"]])
    writer.writerow(["Session", "Source Name", session["source_name"]])
    writer.writerow(["Session", "Model", session["model_name"]])
    writer.writerow(["Session", "Device", session["device"]])
    writer.writerow(["Session", "Tracking Enabled", str(session["tracking_enabled"]).lower()])
    writer.writerow(["Session", "Started At (UTC)", session["started_at"]])
    writer.writerow(["Session", "Ended At (UTC)", session["ended_at"]])
    writer.writerow(["Session", "Duration (sec)", session["duration_sec"]])
    writer.writerow(["Session", "Frames Processed", session["frames_processed"]])
    writer.writerow(["Session", "Total Detections", session["total_detections"]])
    writer.writerow(["Session", "Average Confidence", f"{session['avg_confidence']:.4f}"])
    writer.writerow(["Session", "Average Inference (ms)", session["avg_inference_ms"]])
    writer.writerow(["Session", "Unique Tracked IDs", session["unique_tracked_objects"]])

    writer.writerow([])
    writer.writerow(["Class Name", "Detection Count", "Average Confidence"])
    for entry in session.get("classes", []):
        writer.writerow(
            [
                entry["class_name"],
                entry["detection_count"],
                f"{entry['avg_confidence']:.4f}",
            ]
        )

    return output.getvalue()
