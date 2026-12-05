"""Flask application factory for SignScribe."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from .api.v1 import api_v1
from .config import Settings, get_settings
from .dataset.registry import ModelRegistry
from .dataset.store import DatasetStore
from .vision.engine import RecognitionEngine


def _configure_logging() -> None:
    root = logging.getLogger("signscribe")
    if not root.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_app(settings: Settings | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    _configure_logging()
    cfg = settings or get_settings()

    frontend_dist = cfg.base_dir.parent / "frontend" / "dist"
    app = Flask(
        __name__,
        static_folder=str(frontend_dist) if frontend_dist.exists() else None,
        static_url_path="/",
    )
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes + (512 * 1024)

    CORS(
        app,
        resources={r"/api/*": {"origins": cfg.cors_origins}},
        supports_credentials=False,
    )

    registry = ModelRegistry(cfg)
    engine = RecognitionEngine(cfg, registry=registry)
    store = DatasetStore(cfg, hand_detector=engine.hand_detector)

    app.extensions["signscribe"] = {
        "settings": cfg,
        "registry": registry,
        "engine": engine,
        "store": store,
    }

    app.register_blueprint(api_v1)

    @app.after_request
    def apply_security_headers(response: Any) -> Any:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        return response

    @app.errorhandler(413)
    def handle_payload_too_large(_err: Any) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    "error": {
                        "code": "payload_too_large",
                        "message": "Request payload exceeds server upload size limit.",
                    }
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(err: Any) -> tuple[Any, int]:
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "error": {
                            "code": "not_found",
                            "message": "Requested API endpoint does not exist.",
                        }
                    }
                ),
                404,
            )
        if frontend_dist.exists() and (frontend_dist / "index.html").exists():
            return send_from_directory(frontend_dist, "index.html"), 200
        return (
            jsonify(
                {
                    "service": "SignScribe API",
                    "api_base": "/api/v1",
                    "note": "Frontend build not found at frontend/dist; run Vite dev server or build frontend.",
                }
            ),
            200,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_error(exc: Exception) -> tuple[Any, int]:
        logging.getLogger("signscribe").exception("Unhandled server exception: %s", exc)
        return (
            jsonify(
                {
                    "error": {
                        "code": "internal_error",
                        "message": "An unexpected internal error occurred.",
                    }
                }
            ),
            500,
        )

    @app.get("/")
    def serve_root() -> Any:
        if frontend_dist.exists() and (frontend_dist / "index.html").exists():
            return send_from_directory(frontend_dist, "index.html")
        return jsonify(
            {
                "service": "SignScribe API",
                "version": "v1",
                "endpoints": [
                    "/api/v1/health",
                    "/api/v1/gestures",
                    "/api/v1/model/info",
                    "/api/v1/predict/image",
                    "/api/v1/predict/frame",
                    "/api/v1/dataset",
                    "/api/v1/models",
                ],
            }
        )

    return app
