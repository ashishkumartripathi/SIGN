"""Error taxonomy for the public API.

Clients receive a stable machine-readable ``code`` plus a human message. Internal
exception text, file paths and stack frames never cross the boundary — a defect
the legacy API had (`{"error": ..., "detail": str(e)}`).

The shape is intentionally boring so the frontend can switch on ``code``:

    {"error": {"code": "unsupported_media_type", "message": "...",
               "requestId": "..."}}
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Exception text that looks like an OS path. Registry and training errors routinely
#: embed absolute paths ("artifact missing at C:\\models\\..."), and several call sites
#: passed such text straight into the client-facing ``message``.
_PATH_SHAPED = re.compile(
    r"[A-Za-z]:[\\/]"                              # Windows drive path
    r"|\\\\"                                       # UNC path
    r"|/(?:home|Users|var|tmp|usr|opt|root|etc)/"  # POSIX absolute path
)

_MAX_PUBLIC_DETAIL = 300


def safe_detail(exc: BaseException, fallback: str = "The request could not be completed.") -> str:
    """Render an exception for a client without disclosing filesystem locations.

    Actionable messages (e.g. "Model 'v3' is not validated and cannot be promoted")
    are preserved; anything path-shaped, empty or oversized is replaced by
    ``fallback``. The unredacted text must be passed to ``internal=`` so it still
    reaches the log.
    """
    message = str(exc).strip()
    if not message or len(message) > _MAX_PUBLIC_DETAIL or _PATH_SHAPED.search(message):
        return fallback
    return message


@dataclass
class ApiError(Exception):
    """Base class for errors that map onto an HTTP response."""

    status_code: int
    code: str
    message: str
    #: Server-side only. Logged, never serialised.
    internal: str | None = None

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.code}: {self.message}"


class InvalidRequest(ApiError):
    def __init__(self, message: str = "The request could not be understood.", internal: str | None = None):
        super().__init__(400, "invalid_request", message, internal)


class PayloadTooLarge(ApiError):
    def __init__(self, limit_bytes: int, internal: str | None = None):
        mb = limit_bytes / (1024 * 1024)
        super().__init__(
            413,
            "payload_too_large",
            f"Uploaded payload exceeds the {mb:.1f} MB limit.",
            internal,
        )


class UnsupportedMediaType(ApiError):
    def __init__(self, detail: str = "", internal: str | None = None):
        msg = "Unsupported image format. Use PNG, JPEG, WebP or BMP."
        if detail:
            msg = f"{msg} ({detail})"
        super().__init__(415, "unsupported_media_type", msg, internal)


class ImageDecodeError(ApiError):
    def __init__(self, message: str = "The image could not be decoded.", internal: str | None = None):
        super().__init__(422, "image_decode_failed", message, internal)


class ImageTooLarge(ApiError):
    def __init__(self, pixels: int, limit: int, internal: str | None = None):
        super().__init__(
            422,
            "image_dimensions_too_large",
            f"Image has {pixels:,} pixels; the limit is {limit:,}. Resize before uploading.",
            internal,
        )


class ModelUnavailable(ApiError):
    def __init__(self, message: str = "The recognition model is not available.", internal: str | None = None):
        super().__init__(503, "model_unavailable", message, internal)


class InferenceBusy(ApiError):
    def __init__(self, internal: str | None = None):
        super().__init__(
            503,
            "inference_busy",
            "The recognition engine is saturated. Retry shortly or lower the frame rate.",
            internal,
        )


class InferenceFailed(ApiError):
    def __init__(self, internal: str | None = None):
        super().__init__(
            500,
            "inference_failed",
            "Recognition failed on this input. Try a clearer frame.",
            internal,
        )


class NotFound(ApiError):
    def __init__(self, message: str = "Resource not found.", internal: str | None = None):
        super().__init__(404, "not_found", message, internal)


class Forbidden(ApiError):
    def __init__(
        self,
        code: str = "forbidden",
        message: str = "Operation is not permitted.",
        internal: str | None = None,
    ):
        super().__init__(403, code, message, internal)


class ConflictError(ApiError):
    def __init__(
        self,
        code: str = "conflict",
        message: str = "Resource conflict.",
        internal: str | None = None,
    ):
        super().__init__(409, code, message, internal)
