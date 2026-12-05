"""Secure image decoding and validation utilities."""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP"})
# Bound Pillow pixel count to prevent decompression bombs (~16.7 MP)
Image.MAX_IMAGE_PIXELS = 4096 * 4096


class ImageValidationError(ValueError):
    """Raised when an uploaded or streamed image fails validation."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedImage:
    """Normalized RGB numpy array alongside safe metadata."""

    rgb: np.ndarray
    width: int
    height: int
    image_format: str
    byte_length: int


def decode_and_validate_image_bytes(
    raw_bytes: bytes,
    max_bytes: int,
    min_dim: int = 32,
    max_dim: int = 4096,
) -> ValidatedImage:
    """Validate raw image bytes, normalize EXIF orientation, and convert to RGB."""
    if not raw_bytes:
        raise ImageValidationError("empty_image", "Image payload is empty.", 400)
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            "payload_too_large",
            f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            413,
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "invalid_image",
            "Uploaded content could not be verified as a valid image.",
            400,
        ) from exc

    if img_format not in ALLOWED_IMAGE_FORMATS:
        raise ImageValidationError(
            "unsupported_format",
            f"Unsupported image format '{img_format or 'unknown'}'. Allowed formats: JPEG, PNG, WEBP, BMP.",
            415,
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < min_dim or height < min_dim:
                raise ImageValidationError(
                    "image_too_small",
                    f"Image dimensions ({width}x{height}) are below minimum {min_dim}x{min_dim}.",
                    400,
                )
            if width > max_dim or height > max_dim:
                raise ImageValidationError(
                    "image_too_large",
                    f"Image dimensions ({width}x{height}) exceed maximum {max_dim}x{max_dim}.",
                    400,
                )
            rgb_img = img.convert("RGB")
            rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError(
            "corrupted_image",
            "Image data is corrupted or truncated.",
            400,
        ) from exc

    return ValidatedImage(
        rgb=rgb_arr,
        width=width,
        height=height,
        image_format=img_format,
        byte_length=len(raw_bytes),
    )


def decode_base64_image_payload(
    payload: str,
    max_bytes: int,
    min_dim: int = 32,
    max_dim: int = 4096,
) -> ValidatedImage:
    """Decode a raw or data-URI base64 image string and validate its image contents."""
    if not isinstance(payload, str) or not payload.strip():
        raise ImageValidationError("missing_image", "Missing base64 image payload.", 400)

    cleaned = payload.strip()
    if cleaned.startswith("data:"):
        header, sep, b64_part = cleaned.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ImageValidationError(
                "invalid_data_uri",
                "Data URI must specify base64 image encoding.",
                400,
            )
        cleaned = b64_part.strip()

    # Pre-check encoded string size (~4/3 expansion) before decoding into memory.
    max_b64_chars = int(max_bytes * 1.4) + 64
    if len(cleaned) > max_b64_chars:
        raise ImageValidationError(
            "payload_too_large",
            f"Encoded image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            413,
        )

    try:
        raw_bytes = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError(
            "invalid_base64",
            "Image payload is not valid base64 data.",
            400,
        ) from exc

    return decode_and_validate_image_bytes(
        raw_bytes,
        max_bytes=max_bytes,
        min_dim=min_dim,
        max_dim=max_dim,
    )
