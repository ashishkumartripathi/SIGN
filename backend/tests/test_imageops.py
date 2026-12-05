from __future__ import annotations

import base64

import numpy as np
import pytest
from PIL import Image

from app.errors import ImageDecodeError, ImageTooLarge, PayloadTooLarge, UnsupportedMediaType
from app.vision.imageops import decode_base64_image, decode_rgb, sniff_mime
from conftest import encode, make_image

ALLOWED = ("image/png", "image/jpeg", "image/webp", "image/bmp")


def test_sniff_identifies_supported_formats():
    array = make_image(32, 32)
    assert sniff_mime(encode(array, "PNG")) == "image/png"
    assert sniff_mime(encode(array, "JPEG")) == "image/jpeg"
    assert sniff_mime(encode(array, "BMP")) == "image/bmp"
    assert sniff_mime(encode(array, "WEBP")) == "image/webp"


def test_sniff_rejects_non_image_payloads():
    assert sniff_mime(b"not an image at all, just text") is None
    assert sniff_mime(b"") is None


def test_decode_returns_rgb_uint8_of_expected_shape():
    array = make_image(80, 40)
    decoded, mime = decode_rgb(encode(array), max_pixels=1_000_000, allowed_mime=ALLOWED)
    assert mime == "image/png"
    assert decoded.shape == (40, 80, 3)
    assert decoded.dtype == np.uint8


def test_gif_is_explicitly_refused():
    buffer = __import__("io").BytesIO()
    Image.fromarray(make_image(16, 16), mode="RGB").save(buffer, format="GIF")
    with pytest.raises(UnsupportedMediaType):
        decode_rgb(buffer.getvalue(), max_pixels=1_000_000, allowed_mime=ALLOWED)


def test_corrupt_png_raises_decode_error():
    payload = encode(make_image(32, 32))[:40]  # truncated header only
    with pytest.raises(ImageDecodeError):
        decode_rgb(payload, max_pixels=1_000_000, allowed_mime=ALLOWED)


def test_pixel_budget_is_enforced_before_decode():
    payload = encode(make_image(200, 200))
    with pytest.raises(ImageTooLarge):
        decode_rgb(payload, max_pixels=1000, allowed_mime=ALLOWED)


def test_base64_limit_is_checked_before_decoding():
    with pytest.raises(PayloadTooLarge):
        decode_base64_image("A" * 500, max_chars=100)


def test_base64_accepts_data_uri_prefix():
    raw = encode(make_image(24, 24))
    uri = "data:image/png;base64," + base64.b64encode(raw).decode()
    assert decode_base64_image(uri, max_chars=10_000) == raw


def test_malformed_base64_is_rejected():
    with pytest.raises(ImageDecodeError):
        decode_base64_image("!!!not-base64!!!", max_chars=10_000)


def test_empty_base64_is_rejected():
    with pytest.raises(ImageDecodeError):
        decode_base64_image("   ", max_chars=10_000)
