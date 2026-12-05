"""Versioned API routes for inference, vocabulary, health, and model metadata."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, Request
from pydantic import ValidationError as PydanticValidationError

from .errors import InvalidRequest, PayloadTooLarge
from .logging_setup import get_logger
from .schemas import FrameRequest, ImageUrlRequest, SequenceRequest
from .vocabulary import (
    MOTION_LETTERS,
    public_core_vocabulary,
    public_vocabulary,
    reference_vocabulary_summary,
)

log = get_logger(__name__)

router = APIRouter()

_MULTIPART = "multipart/form-data"
_JSON = "application/json"


def _service(request: Request):
    return request.app.state.service


@router.get("/health", tags=["meta"], summary="Liveness and readiness")
def health(request: Request) -> dict:
    return _service(request).health()


@router.get("/gestures", tags=["vocabulary"], summary="Supported gesture vocabularies")
def gestures(
    request: Request,
    engine: str | None = Query(default=None, description="Optional engine filter: landmark_core or asl_cnn"),
) -> dict:
    service = _service(request)
    settings = request.app.state.settings

    if engine == "landmark_core":
        core_items = public_core_vocabulary()
        return {
            "schemaVersion": 2,
            "engine": "landmark_core",
            "engineType": "deterministic_geometric_rules",
            "scope": {
                "summary": "Deterministic geometric recognition of 12 static hand gestures over 21 MediaPipe landmarks.",
                "isFullLanguageTranslation": False,
                "supportsMotion": False,
                "supportsGrammar": False,
                "supportsFacialExpression": False,
                "trained": False,
                "calibrated": False,
                "notes": "Uses anatomical joint-angle and ratio rules, not a trained ML classifier.",
            },
            "counts": {
                "words": sum(1 for g in core_items if g["kind"] == "word"),
                "controls": sum(1 for g in core_items if g["kind"] == "control"),
                "total": len(core_items),
            },
            "gestures": core_items,
            "referenceVocabulary19": reference_vocabulary_summary(),
        }

    if engine not in (None, "asl_cnn"):
        raise InvalidRequest("Query parameter 'engine' must be 'landmark_core' or 'asl_cnn'.")

    try:
        cnn_model = getattr(service, "cnn_model", None) or service.model
        mapping = getattr(cnn_model, "mapping", {})
    except Exception:
        mapping = {}
    items = public_vocabulary(mapping)
    letters = [g for g in items if g["kind"] == "letter"]
    core_items = public_core_vocabulary()
    return {
        "schemaVersion": 2,
        "activeEngine": getattr(settings, "default_engine", "landmark_core"),
        "scope": {
            "summary": (
                "Static handshape and fingerspelling recognition over closed, documented vocabularies. "
                "The active landmark_core engine handles 12 deterministic static gestures; the inherited "
                "29-class ASL CNN (signary-cnn-v1) failed external evaluation (3.85% top-1) and is marked unusable."
            ),
            "isFullLanguageTranslation": False,
            "supportsMotion": False,
            "supportsGrammar": False,
            "supportsFacialExpression": False,
            "notes": (
                "Signary recognises static handshapes only. ASL grammar, non-manual "
                "markers, spatial reference and motion are outside its scope."
            ),
        },
        "counts": {
            "letters": len(letters),
            "controls": len(items) - len(letters),
            "total": len(items),
        },
        "coreCount": len(core_items),
        "motionLetters": sorted(MOTION_LETTERS),
        "gestures": items,
        "coreGestures": core_items,
    }


@router.get("/model/info", tags=["model"], summary="Active model metadata and engine audit status")
def model_info(request: Request) -> dict:
    service = _service(request)
    settings = request.app.state.settings
    cnn_entry = getattr(service, "cnn_model", None)
    return {
        "model": service.model.public_info(),
        "defaultEngine": getattr(settings, "default_engine", "landmark_core"),
        "engines": {
            "landmark_core": {
                "available": service.status.detector == "ok",
                "engineType": "deterministic_geometric_rules",
                "trained": False,
                "calibrated": False,
                "usable": True,
                "vocabularySize": 12,
            },
            "landmark_ml": {
                "available": bool(
                    getattr(service, "_registry", None)
                    and service._registry.active_for_family("landmark_ml") is not None
                ),
                "engineType": "sklearn_landmark_classifier",
            },
            "landmark_temporal": {
                "available": True,
                "engineType": "temporal_sequence_classifier",
                "trained": False,
                "calibrated": False,
                "usable": False,
                "status": "experimental_uncalibrated",
                "windowSizeTarget": [16, 24],
            },
            "asl_cnn": (
                cnn_entry.public_info()
                if cnn_entry is not None
                else {"id": "signary-cnn-v1", "status": "unavailable", "usable": False}
            ),
        },
        "decisionPolicy": {
            "confidenceThreshold": (
                service._landmark_core.min_confidence
                if getattr(settings, "default_engine", "landmark_core") == "landmark_core"
                and hasattr(service, "_landmark_core")
                else settings.confidence_threshold
            ),
            "marginThreshold": (
                service._landmark_core.min_margin
                if getattr(settings, "default_engine", "landmark_core") == "landmark_core"
                and hasattr(service, "_landmark_core")
                else settings.margin_threshold
            ),
            "handDetectionConfidence": settings.hand_detection_confidence,
            "cropPadding": settings.crop_padding,
            "minHandFraction": settings.min_hand_fraction,
        },
        "runtime": {
            "engines": service.status.engines,
            "registry": service.status.registry,
            "classifier": service.status.classifier,
            "detector": service.status.detector,
            "startupError": service.startup_error,
        },
    }


async def _guard_content_length(request: Request, limit: int) -> None:
    header = request.headers.get("content-length")
    if header is None:
        return
    try:
        declared = int(header)
    except ValueError:
        raise InvalidRequest("Malformed Content-Length header.") from None
    if declared < 0:
        raise InvalidRequest("Malformed Content-Length header.")
    if declared > limit + 64 * 1024:
        raise PayloadTooLarge(limit, internal=f"content-length {declared}")


async def _read_limited(upload, limit: int) -> bytes:
    data = await upload.read()
    if len(data) > limit:
        raise PayloadTooLarge(limit, internal=f"upload {len(data)} bytes")
    if not data:
        raise InvalidRequest("Uploaded file is empty.")
    return data


@router.post("/predict/image", tags=["predict"], summary="Classify a single uploaded image")
async def predict_image(
    request: Request,
    engine: str | None = Query(default=None, description="Optional engine override"),
) -> dict:
    service = _service(request)
    settings = request.app.state.settings
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()

    if content_type == _MULTIPART:
        await _guard_content_length(request, settings.max_upload_bytes)
        form = await request.form()
        upload = form.get("file") or form.get("image")
        if upload is None or isinstance(upload, str):
            raise InvalidRequest("Attach the image as a multipart field named 'file'.")
        data = await _read_limited(upload, settings.max_upload_bytes)
        preview = str(form.get("includePreview", "")).lower() in {"1", "true", "yes"}
        form_engine = form.get("engine")
        selected_engine = str(form_engine) if isinstance(form_engine, str) and form_engine else engine
        return await asyncio.to_thread(
            service.predict_bytes,
            data,
            source="image",
            include_preview=preview,
            engine=selected_engine,
        )

    if content_type == _JSON:
        body = await request.body()
        await _guard_content_length(request, settings.max_base64_chars)
        if len(body) > settings.max_base64_chars:
            raise PayloadTooLarge(settings.max_base64_chars)
        try:
            payload = ImageUrlRequest.model_validate_json(body)
        except PydanticValidationError as exc:
            raise InvalidRequest("JSON body must contain 'imageBase64'.", internal=str(exc)) from exc
        return await asyncio.to_thread(
            service.predict_base64,
            payload.image_base64,
            source="image",
            include_preview=payload.include_preview,
            engine=payload.engine or engine,
        )

    raise InvalidRequest(
        "Send multipart/form-data with a 'file' field, or application/json with 'imageBase64'."
    )


@router.post("/predict/frame", tags=["predict"], summary="Classify a camera frame")
async def predict_frame(
    payload: FrameRequest,
    request: Request,
    engine: str | None = Query(default=None, description="Optional engine override"),
) -> dict:
    service = _service(request)
    settings = request.app.state.settings
    if len(payload.image) > settings.max_base64_chars:
        raise PayloadTooLarge(settings.max_base64_chars)
    return await asyncio.to_thread(
        service.predict_base64,
        payload.image,
        source="frame",
        include_preview=payload.include_preview,
        confidence_threshold=payload.confidence_threshold,
        margin_threshold=payload.margin_threshold,
        engine=payload.engine or engine,
    )


@router.post("/predict/sequence", tags=["predict"], summary="Run temporal multi-hand sequence inference")
async def predict_sequence(
    payload: SequenceRequest,
    request: Request,
) -> dict:
    service = _service(request)
    return await asyncio.to_thread(
        service.predict_sequence,
        frames=[(item.image, item.timestamp_ms) for item in payload.frames] if payload.frames else None,
        session_id=payload.session_id,
        single_frame=payload.frame,
        timestamp_ms=payload.timestamp_ms,
        window_size=payload.window_size,
        reset_buffer=payload.reset_buffer,
        confidence_threshold=payload.confidence_threshold,
        margin_threshold=payload.margin_threshold,
        engine_override=payload.engine,
    )


@router.delete("/predict/sequence/{session_id}", tags=["predict"], summary="Clear an in-memory temporal session buffer")
def clear_sequence_session(session_id: str, request: Request) -> dict:
    import re

    if not re.match(r"^[a-zA-Z0-9_-]{1,64}$", session_id):
        raise InvalidRequest("'session_id' must match [a-zA-Z0-9_-] (1..64 chars).")
    _service(request).clear_sequence_session(session_id)
    return {"cleared": True, "sessionId": session_id}
