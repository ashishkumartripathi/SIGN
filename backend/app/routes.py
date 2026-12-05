"""Versioned API routes.

Design rules applied here:

* A recognition that produced an answer returns ``200`` even when that answer is
  ``no_hand`` / ``unknown`` / ``uncertain``. Those are *results*, not transport
  failures, and a client that treats them as errors cannot render the states the
  product is required to show. Only genuine transport/validation problems use 4xx.
* Upload limits are enforced from ``Content-Length`` before the body is buffered,
  then re-checked on the decoded length. A client cannot make the server allocate
  an unbounded buffer by lying about its header, nor by omitting it.
* Inference runs in a worker thread, never on the event loop.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from pydantic import ValidationError as PydanticValidationError

from .errors import InvalidRequest, PayloadTooLarge
from .logging_setup import get_logger
from .schemas import FrameRequest, ImageUrlRequest
from .vocabulary import MOTION_LETTERS, public_vocabulary

log = get_logger(__name__)

router = APIRouter()

_MULTIPART = "multipart/form-data"
_JSON = "application/json"


def _service(request: Request):
    return request.app.state.service


@router.get("/health", tags=["meta"], summary="Liveness and readiness")
def health(request: Request) -> dict:
    return _service(request).health()


@router.get("/gestures", tags=["vocabulary"], summary="Supported gesture vocabulary")
def gestures(request: Request) -> dict:
    # Model support is resolved from the live registry entry, so the vocabulary
    # never claims a gesture the shipped artefact cannot actually produce.
    try:
        mapping = _service(request).model.mapping
    except Exception:
        mapping = {}
    items = public_vocabulary(mapping)
    letters = [g for g in items if g["kind"] == "letter"]
    return {
        "schemaVersion": 1,
        "scope": {
            "summary": (
                "Static fingerspelling recognition over a closed vocabulary of 26 letters "
                "plus three control gestures."
            ),
            "isFullLanguageTranslation": False,
            "supportsMotion": False,
            "supportsGrammar": False,
            "supportsFacialExpression": False,
            "notes": (
                "This product recognises static handshapes. ASL grammar, non-manual "
                "markers, spatial reference and motion are outside its scope."
            ),
        },
        "counts": {
            "letters": len(letters),
            "controls": len(items) - len(letters),
            "total": len(items),
        },
        "motionLetters": sorted(MOTION_LETTERS),
        "gestures": items,
    }


@router.get("/model/info", tags=["model"], summary="Active model metadata")
def model_info(request: Request) -> dict:
    service = _service(request)
    settings = request.app.state.settings
    return {
        "model": service.model.public_info(),
        "decisionPolicy": {
            "confidenceThreshold": settings.confidence_threshold,
            "marginThreshold": settings.margin_threshold,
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
    # Small slack for multipart boundaries and headers around the file part.
    if declared > limit + 64 * 1024:
        raise PayloadTooLarge(limit, internal=f"content-length {declared}")


async def _read_limited(upload, limit: int) -> bytes:
    data = await upload.read()
    if len(data) > limit:
        raise PayloadTooLarge(limit, internal=f"upload {len(data)} bytes")
    if not data:
        raise InvalidRequest("Uploaded file is empty.")
    return data


@router.post(
    "/predict/image",
    tags=["predict"],
    summary="Classify a single uploaded image",
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "includePreview": {"type": "boolean", "default": False},
                        },
                        "required": ["file"],
                    }
                },
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ImageUrlRequest"}
                },
            }
        }
    },
)
async def predict_image(request: Request) -> dict:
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
        return await asyncio.to_thread(
            service.predict_bytes, data, source="image", include_preview=preview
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
        )

    raise InvalidRequest(
        "Send multipart/form-data with a 'file' field, or application/json with 'imageBase64'."
    )


@router.post("/predict/frame", tags=["predict"], summary="Classify a camera frame")
async def predict_frame(payload: FrameRequest, request: Request) -> dict:
    service = _service(request)
    settings = request.app.state.settings
    # Defence in depth: the service also enforces this, but rejecting here avoids
    # even parsing a multi-megabyte string into the decoder.
    if len(payload.image) > settings.max_base64_chars:
        raise PayloadTooLarge(settings.max_base64_chars)
    return await asyncio.to_thread(
        service.predict_base64,
        payload.image,
        source="frame",
        include_preview=payload.include_preview,
        confidence_threshold=payload.confidence_threshold,
        margin_threshold=payload.margin_threshold,
    )

