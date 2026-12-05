"""Hardened image ingestion.

The legacy API handed a client-controlled byte stream straight to ``Image.open``
with no size limit, no format check and no pixel budget. Everything here exists to
close that: magic-byte sniffing before decode, an explicit pixel budget, EXIF
orientation correction, and a hard cap on base64 input length.
"""

from __future__ import annotations

import base64
import binascii
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..errors import (
    ImageDecodeError,
    ImageTooLarge,
    PayloadTooLarge,
    UnsupportedMediaType,
)

# Magic-byte signatures. We never trust the client-supplied Content-Type.
_PNG = b"\x89PNG\r\n\x1a\n"
_JPEG = b"\xff\xd8\xff"
_BMP = b"BM"
_RIFF = b"RIFF"
_WEBP = b"WEBP"
_GIF = b"GIF8"


def sniff_mime(data: bytes) -> str | None:
    """Return the image MIME type implied by the payload's first bytes."""
    if len(data) < 12:
        return None
    if data.startswith(_PNG):
        return "image/png"
    if data.startswith(_JPEG):
        return "image/jpeg"
    if data.startswith(_BMP):
        return "image/bmp"
    if data.startswith(_RIFF) and data[8:12] == _WEBP:
        return "image/webp"
    if data.startswith(_GIF):
        return "image/gif"
    return None


def decode_base64_image(payload: str, *, max_chars: int) -> bytes:
    """Decode a data-URI or bare base64 string, bounded before allocation."""
    if not isinstance(payload, str) or not payload.strip():
        raise ImageDecodeError("Image payload was empty.")
    if len(payload) > max_chars:
        raise PayloadTooLarge(max_chars, internal=f"base64 length {len(payload)}")

    raw = payload.strip()
    if raw.startswith("data:"):
        comma = raw.find(",")
        if comma == -1:
            raise ImageDecodeError("Malformed data URI.")
        header, raw = raw[:comma], raw[comma + 1 :]
        if ";base64" not in header:
            raise UnsupportedMediaType("data URI is not base64-encoded")
    try:
        return base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageDecodeError("Malformed base64 image data.", internal=str(exc)) from exc


def decode_rgb(data: bytes, *, max_pixels: int, allowed_mime: tuple[str, ...]) -> tuple[np.ndarray, str]:
    """Decode bytes to an oriented, RGB ``uint8`` array of shape (H, W, 3).

    Returns the array and the detected MIME type.
    """
    if not data:
        raise ImageDecodeError("Empty image payload.")

    mime = sniff_mime(data)
    if mime is None:
        raise UnsupportedMediaType("payload is not a recognised image")
    if mime == "image/gif":
        raise UnsupportedMediaType("animated GIF is not supported; export a still frame")
    if mime not in allowed_mime:
        raise UnsupportedMediaType(mime)

    # Guard PIL's own bomb check with our configured budget.
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise ImageDecodeError("Image reported zero dimensions.")
            if width * height > max_pixels:
                raise ImageTooLarge(width * height, max_pixels)
            probe.load()
            # Phones ship rotation in EXIF; without this a portrait capture
            # arrives sideways and every handshape is misoriented.
            oriented = ImageOps.exif_transpose(probe)
            rgb = oriented.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8)
    except Image.DecompressionBombError as exc:
        # PIL enforces our configured budget before allocating the raster.
        raise ImageTooLarge(max_pixels + 1, max_pixels, internal=str(exc)) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageDecodeError(
            "The image is corrupt or uses an unsupported encoding.", internal=str(exc)
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit

    if array.ndim != 3 or array.shape[2] != 3:
        raise ImageDecodeError("Decoded image did not yield three colour channels.")
    return np.ascontiguousarray(array, dtype=np.uint8), mime


def encode_png(array: np.ndarray) -> bytes:
    """Encode an RGB array as PNG bytes (used for debug/preview artefacts)."""
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()
