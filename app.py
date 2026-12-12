"""Flask entry point for AI Object Detection Studio (Production + Local)."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.middleware.proxy_fix import ProxyFix

from backend.config import (
    BASE_DIR,
    CORS_ORIGINS,
    DB_PATH,
    HOST,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    PORT,
)
from backend.database import init_db
from backend.routes import api_bp


def create_app(db_path: str | Path | None = None) -> Flask:
    """Create and configure the Flask application with strict static serving."""
    # Disable Flask's default static folder so backend/, weights/, .env, and .git/ are never exposed.
    app = Flask(__name__, static_folder=None)
    app.config["DEBUG"] = False
    app.config["PROPAGATE_EXCEPTIONS"] = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    # Respect Render/reverse-proxy X-Forwarded-* headers without exposing internal debug info.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    resolved_db_path = Path(db_path) if db_path is not None else DB_PATH
    app.config["DB_PATH"] = resolved_db_path
    init_db(resolved_db_path)

    app.register_blueprint(api_bp)

    @app.after_request
    def apply_security_and_cors_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

        if CORS_ORIGINS and request.path.startswith("/api/"):
            origin = request.headers.get("Origin", "")
            if "*" in CORS_ORIGINS:
                response.headers["Access-Control-Allow-Origin"] = "*"
            elif origin in CORS_ORIGINS:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Vary"] = "Origin"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"
        return response

    @app.get("/")
    def serve_index():
        return send_from_directory(BASE_DIR, "index.html")

    @app.get("/index.html")
    def serve_index_alias():
        return send_from_directory(BASE_DIR, "index.html")

    @app.get("/css/<path:filename>")
    def serve_css(filename: str):
        return send_from_directory(BASE_DIR / "css", filename)

    @app.get("/js/<path:filename>")
    def serve_js(filename: str):
        return send_from_directory(BASE_DIR / "js", filename)

    @app.errorhandler(413)
    def handle_payload_too_large(_err):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "error": "API endpoint not found."}), 404
        return ("Not Found", 404)

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "error": "Method not allowed."}), 405
        return ("Method Not Allowed", 405)

    @app.errorhandler(500)
    def handle_internal_error(_err):
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Internal server error while processing request.",
                    }
                ),
                500,
            )
        return ("Internal Server Error", 500)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
