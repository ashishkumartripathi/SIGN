"""REST API v1 endpoints for SignScribe."""

from __future__ import annotations

import logging
from typing import Any

from flask import Blueprint, current_app, jsonify, request

from ..config import Settings
from ..dataset.registry import ModelRegistry
from ..dataset.store import DatasetError, DatasetStore
from ..vision.engine import SUPPORTED_MODES, RecognitionEngine
from ..vision.image_io import (
    ImageValidationError,
    decode_and_validate_image_bytes,
    decode_base64_image_payload,
)
from ...training.train_landmark import train_landmark_model

logger = logging.getLogger("signscribe.api.v1")

api_v1 = Blueprint("api_v1", __name__, url_prefix="/api/v1")


def _error(code: str, message: str, status_code: int) -> tuple[Any, int]:
    return jsonify({"error": {"code": code, "message": message}}), status_code


def _services() -> tuple[Settings, RecognitionEngine, DatasetStore, ModelRegistry]:
    ext = current_app.extensions["signscribe"]
    return ext["settings"], ext["engine"], ext["store"], ext["registry"]


@api_v1.get("/health")
def health() -> tuple[Any, int]:
    _, engine, _, _ = _services()
    payload = engine.get_health()
    code = 200 if payload["status"] == "ok" else 503
    return jsonify(payload), code


@api_v1.get("/gestures")
def gestures() -> tuple[Any, int]:
    _, engine, _, _ = _services()
    mode = request.args.get("mode")
    if mode and mode not in {"landmark_core", "asl_cnn"}:
        return _error(
            "invalid_mode",
            "Query parameter 'mode' must be 'landmark_core' or 'asl_cnn'.",
            400,
        )
    return jsonify(engine.get_vocabulary(mode=mode)), 200


@api_v1.get("/model/info")
def model_info() -> tuple[Any, int]:
    settings, engine, _, registry = _services()
    reg_data = registry.list_models()
    return (
        jsonify(
            {
                "product": "SignScribe",
                "default_mode": settings.default_mode,
                "supported_modes": list(SUPPORTED_MODES),
                "thresholds": {
                    "landmark_min_confidence": settings.landmark_min_confidence,
                    "landmark_min_margin": settings.landmark_min_margin,
                    "cnn_min_confidence": settings.cnn_min_confidence,
                    "cnn_min_margin": settings.cnn_min_margin,
                },
                "active_models": reg_data.get("active", {}),
                "health": engine.get_health(),
            }
        ),
        200,
    )


@api_v1.post("/predict/image")
def predict_image() -> tuple[Any, int]:
    settings, engine, _, _ = _services()
    mode = request.form.get("mode") or request.args.get("mode") or settings.default_mode
    if mode not in SUPPORTED_MODES:
        return _error(
            "invalid_mode",
            f"Unsupported mode '{mode}'. Choose from {SUPPORTED_MODES}.",
            400,
        )

    if "image" not in request.files:
        return _error("missing_image", "Multipart form field 'image' is required.", 400)

    upload = request.files["image"]
    raw_bytes = upload.read(settings.max_upload_bytes + 1)
    try:
        validated = decode_and_validate_image_bytes(
            raw_bytes,
            max_bytes=settings.max_upload_bytes,
            min_dim=settings.min_image_dim,
            max_dim=settings.max_image_dim,
        )
        result = engine.predict_rgb(validated.rgb, mode=mode)
        return jsonify(result), 200
    except ImageValidationError as exc:
        return _error(exc.code, exc.message, exc.status_code)
    except RuntimeError as exc:
        logger.warning("Prediction runtime error: %s", exc)
        return _error("model_unavailable", str(exc), 503)


@api_v1.post("/predict/frame")
def predict_frame() -> tuple[Any, int]:
    settings, engine, _, _ = _services()
    if not request.is_json:
        return _error("invalid_content_type", "Expected application/json payload.", 415)

    body = request.get_json(silent=True) or {}
    mode = body.get("mode") or settings.default_mode
    if mode not in SUPPORTED_MODES:
        return _error(
            "invalid_mode",
            f"Unsupported mode '{mode}'. Choose from {SUPPORTED_MODES}.",
            400,
        )

    img_b64 = body.get("image_base64")
    try:
        validated = decode_base64_image_payload(
            img_b64,
            max_bytes=settings.max_upload_bytes,
            min_dim=settings.min_image_dim,
            max_dim=settings.max_image_dim,
        )
        result = engine.predict_rgb(validated.rgb, mode=mode)
        return jsonify(result), 200
    except ImageValidationError as exc:
        return _error(exc.code, exc.message, exc.status_code)
    except RuntimeError as exc:
        logger.warning("Frame prediction runtime error: %s", exc)
        return _error("model_unavailable", str(exc), 503)


@api_v1.get("/dataset")
def list_datasets() -> tuple[Any, int]:
    _, _, store, _ = _services()
    return jsonify({"datasets": store.list_datasets()}), 200


@api_v1.get("/dataset/<dataset_id>")
def get_dataset(dataset_id: str) -> tuple[Any, int]:
    _, _, store, _ = _services()
    try:
        summary = store.get_dataset_summary(dataset_id)
        return jsonify(summary), 200
    except DatasetError as exc:
        return _error(exc.code, exc.message, exc.status_code)


@api_v1.post("/dataset/samples")
def add_dataset_sample() -> tuple[Any, int]:
    settings, _, store, _ = _services()
    if not request.is_json:
        return _error("invalid_content_type", "Expected application/json payload.", 415)

    body = request.get_json(silent=True) or {}
    dataset_id = body.get("dataset_id", "local_custom")
    label = body.get("label", "")
    subject_id = body.get("subject_id", "local_user")
    session_id = body.get("session_id", "session_1")
    consent_granted = bool(body.get("consent_granted", False))
    allow_duplicates = bool(body.get("allow_duplicates", False))
    image_b64 = body.get("image_base64", "")

    try:
        validated = decode_base64_image_payload(
            image_b64,
            max_bytes=settings.max_upload_bytes,
            min_dim=settings.min_image_dim,
            max_dim=settings.max_image_dim,
        )
        saved = store.add_sample(
            dataset_id=dataset_id,
            label=label,
            validated_image=validated,
            consent_granted=consent_granted,
            subject_id=subject_id,
            session_id=session_id,
            allow_duplicates=allow_duplicates,
        )
        return jsonify({"saved": saved}), 201
    except (ImageValidationError, DatasetError) as exc:
        return _error(exc.code, exc.message, exc.status_code)


@api_v1.post("/dataset/<dataset_id>/train")
def train_dataset(dataset_id: str) -> tuple[Any, int]:
    settings, engine, store, registry = _services()
    body = request.get_json(silent=True) or {}
    min_test_f1 = float(body.get("min_test_f1", 0.70))
    auto_promote = bool(body.get("auto_promote", False))

    try:
        store.get_dataset_summary(dataset_id)
        outcome = train_landmark_model(
            settings=settings,
            store=store,
            registry=registry,
            dataset_id=dataset_id,
            min_test_f1=min_test_f1,
            auto_promote=auto_promote,
        )
        if outcome.get("auto_promoted"):
            engine.refresh_registry()
        return jsonify(outcome), 201
    except DatasetError as exc:
        return _error(exc.code, exc.message, exc.status_code)
    except ValueError as exc:
        return _error("training_validation_error", str(exc), 400)


@api_v1.get("/models")
def list_models() -> tuple[Any, int]:
    _, _, _, registry = _services()
    return jsonify(registry.list_models()), 200


@api_v1.post("/models/<version>/promote")
def promote_model(version: str) -> tuple[Any, int]:
    _, engine, _, registry = _services()
    try:
        promoted = registry.promote(version)
        engine.refresh_registry()
        return jsonify({"promoted": promoted}), 200
    except KeyError as exc:
        return _error("model_not_found", str(exc), 404)
    except ValueError as exc:
        return _error("promotion_rejected", str(exc), 400)


@api_v1.post("/models/rollback")
def rollback_model() -> tuple[Any, int]:
    _, engine, _, registry = _services()
    body = request.get_json(silent=True) or {}
    family = body.get("model_family", "landmark_ml")
    try:
        rolled = registry.rollback(family)
        engine.refresh_registry()
        return jsonify({"active": rolled}), 200
    except ValueError as exc:
        return _error("rollback_unavailable", str(exc), 400)
