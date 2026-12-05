"""Transport schemas.

Response payloads are documented in docs/API_DOCUMENTATION.md and produced by the
service layer; they are typed here as permissive ``dict`` aliases because the shape
is derived from the vocabulary and model card at runtime. Request bodies are strict:
every field a client may send is declared, bounded, and validated before it reaches
the engine.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PredictResponse = dict[str, Any]


class FrameRequest(BaseModel):
    """JSON body for ``POST /api/v1/predict/frame``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    image: Annotated[
        str,
        Field(
            min_length=32,
            description="Base64 JPEG/PNG of the frame, optionally as a data URI.",
        ),
    ]
    #: Client-side capture time (ms, epoch). Echoed back so a client can discard
    #: a result that arrived after it moved on. Advisory only.
    captured_at: Annotated[float | None, Field(default=None, alias="capturedAt")] = None
    #: Ask the server to return the exact crop it classified, as a PNG data URI.
    #: Useful for debugging framing problems; off by default to save bandwidth.
    include_preview: Annotated[bool, Field(default=False, alias="includePreview")] = False
    #: Per-request threshold override, bounded to a sane range so a client cannot
    #: disable rejection entirely and manufacture confident-looking output.
    confidence_threshold: Annotated[
        float | None, Field(default=None, ge=0.2, le=0.99, alias="confidenceThreshold")
    ] = None
    margin_threshold: Annotated[
        float | None, Field(default=None, ge=0.0, le=0.99, alias="marginThreshold")
    ] = None
    engine: Annotated[
        Literal["landmark_core", "landmark_ml", "asl_cnn"] | None,
        Field(default=None, description="Optional recognition engine override."),
    ] = None


class ImageUrlRequest(BaseModel):
    """JSON body for ``POST /api/v1/predict/image`` when no file is attached."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    image_base64: Annotated[str, Field(min_length=32, alias="imageBase64")]
    include_preview: Annotated[bool, Field(default=False, alias="includePreview")] = False
    engine: Annotated[
        Literal["landmark_core", "landmark_ml", "asl_cnn"] | None,
        Field(default=None, description="Optional recognition engine override."),
    ] = None


class SequenceFrameItem(BaseModel):
    """One timestamped image item inside a temporal recognition sequence."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    image: Annotated[str, Field(min_length=32)]
    timestamp_ms: Annotated[float, Field(ge=0.0, alias="timestampMs")]


class SequenceRequest(BaseModel):
    """JSON body for ``POST /api/v1/predict/sequence``.

    Supports either an explicit chronological batch (`frames`) or incremental
    per-frame appends into a server-side session buffer (`sessionId` + `frame` +
    `timestampMs`).
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    session_id: Annotated[
        str | None,
        Field(default=None, min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]{1,64}$", alias="sessionId"),
    ] = None
    frame: Annotated[str | None, Field(default=None, min_length=32)] = None
    timestamp_ms: Annotated[float | None, Field(default=None, ge=0.0, alias="timestampMs")] = None
    frames: Annotated[list[SequenceFrameItem] | None, Field(default=None, min_length=1, max_length=32)] = None
    window_size: Annotated[int | None, Field(default=None, ge=8, le=32, alias="windowSize")] = None
    reset_buffer: Annotated[bool, Field(default=False, alias="resetBuffer")] = False
    confidence_threshold: Annotated[
        float | None, Field(default=None, ge=0.2, le=0.99, alias="confidenceThreshold")
    ] = None
    margin_threshold: Annotated[
        float | None, Field(default=None, ge=0.0, le=0.99, alias="marginThreshold")
    ] = None
    engine: Annotated[
        Literal["landmark_temporal"] | None,
        Field(default="landmark_temporal", description="Versioned temporal engine selector."),
    ] = "landmark_temporal"


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: Annotated[str | None, Field(default=None, alias="requestId")]


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "starting"]
    version: str
    uptime_seconds: Annotated[float, Field(alias="uptimeSeconds")]
    checks: dict[str, str]
    model: dict[str, Any] | None = None
    engines: int
