"""Unit tests for CV preprocessing, landmark normalization, classifiers, and rejection gates."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend.app.vision.cnn_classifier import LegacyASLClassifier
from backend.app.vision.image_io import (
    ImageValidationError,
    decode_and_validate_image_bytes,
    decode_base64_image_payload,
)
from backend.app.vision.landmark_classifier import LandmarkCoreClassifier
from backend.app.vision.landmark_features import (
    LandmarkValidationError,
    extract_landmark_features,
)
from backend.tests.conftest import encode_png_bytes, make_hand_landmarks


def test_image_validation_accepts_valid_png():
    raw = encode_png_bytes(160, 120)
    res = decode_and_validate_image_bytes(raw, max_bytes=1024 * 1024)
    assert res.width == 160
    assert res.height == 120
    assert res.image_format == "PNG"
    assert res.rgb.shape == (120, 160, 3)


def test_image_validation_rejects_oversized_and_corrupted():
    raw = encode_png_bytes(64, 64)
    with pytest.raises(ImageValidationError) as exc_size:
        decode_and_validate_image_bytes(raw, max_bytes=10)
    assert exc_size.value.code == "payload_too_large"

    with pytest.raises(ImageValidationError) as exc_bad:
        decode_and_validate_image_bytes(b"not-an-image", max_bytes=1024)
    assert exc_bad.value.code == "invalid_image"

    with pytest.raises(ImageValidationError) as exc_b64:
        decode_base64_image_payload("!!!not_base64!!!", max_bytes=1024)
    assert exc_b64.value.code == "invalid_base64"


def test_image_validation_rejects_too_small_and_gif():
    tiny = encode_png_bytes(16, 16)
    with pytest.raises(ImageValidationError) as exc_small:
        decode_and_validate_image_bytes(tiny, max_bytes=1024 * 1024, min_dim=32)
    assert exc_small.value.code == "image_too_small"

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="GIF")
    with pytest.raises(ImageValidationError) as exc_fmt:
        decode_and_validate_image_bytes(buf.getvalue(), max_bytes=1024 * 1024)
    assert exc_fmt.value.code == "unsupported_format"


def test_landmark_validation_rejects_nan_and_collapsed():
    bad = np.zeros((21, 3), dtype=np.float32)
    with pytest.raises(LandmarkValidationError):
        extract_landmark_features(bad)

    pts = make_hand_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    pts[5, 0] = np.nan
    with pytest.raises(LandmarkValidationError):
        extract_landmark_features(pts)


@pytest.mark.parametrize(
    "expected_id,kwargs",
    [
        ("open_palm", {"extended": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}, "spread": 0.08}),
        ("closed_fist", {"extended": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}}),
        ("thumbs_up", {"extended": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False}, "thumb_up": True}),
        ("thumbs_down", {"extended": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False}, "thumb_down": True}),
        ("ok_sign", {"extended": {"thumb": False, "index": False, "middle": True, "ring": True, "pinky": True}, "pinch_thumb_index": True}),
        ("peace_sign", {"extended": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}, "spread": 0.07}),
        ("pointing_index", {"extended": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False}}),
        ("three_fingers", {"extended": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False}}),
        ("four_fingers", {"extended": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True}}),
        ("i_love_you", {"extended": {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": True}}),
        ("call_me", {"extended": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True}}),
        ("l_sign", {"extended": {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": False}}),
    ],
)
def test_landmark_core_recognizes_all_12_vocabulary_gestures(expected_id, kwargs):
    clf = LandmarkCoreClassifier()
    pts = make_hand_landmarks(**kwargs)
    feats = extract_landmark_features(pts, handedness="Right")
    out = clf.predict(feats)
    assert not out.rejected, f"Expected {expected_id}, got rejected: {out}"
    assert out.gesture_id == expected_id
    assert out.confidence >= 0.62


def test_landmark_core_invariance_scale_rotation_and_left_hand():
    clf = LandmarkCoreClassifier()
    # Peace sign rotated 28 degrees, scaled to 0.65x, mirrored for Left hand
    pts = make_hand_landmarks(
        extended={"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        spread=0.07,
        angle_deg=28.0,
        scale=0.65,
        offset=(0.35, 0.62),
        mirror_x=True,
    )
    feats = extract_landmark_features(pts, handedness="Left")
    out = clf.predict(feats)
    assert not out.rejected
    assert out.gesture_id == "peace_sign"


def test_landmark_core_rejects_unsupported_ambiguous_pose():
    clf = LandmarkCoreClassifier()
    # Unsupported pose: index=curled, middle=curled, ring=extended, pinky=curled (not in vocabulary)
    pts = make_hand_landmarks(
        extended={"thumb": False, "index": False, "middle": False, "ring": True, "pinky": False}
    )
    feats = extract_landmark_features(pts, handedness="Right")
    out = clf.predict(feats)
    assert out.rejected
    assert out.gesture_id is None


def test_legacy_cnn_loads_and_gates_uncertainty():
    repo_backend = Path(__file__).resolve().parents[1]
    clf = LegacyASLClassifier(
        model_path=repo_backend / "models" / "legacy_asl_cnn" / "sign_language_model.h5",
        labels_path=repo_backend / "models" / "legacy_asl_cnn" / "labels.json",
        min_confidence=0.95,
        min_margin=0.50,
    )
    assert clf.is_available
    # Constant blank gray patch should either classify 'nothing' or fail strict margin/confidence gate
    blank_roi = np.full((128, 128, 3), 128, dtype=np.uint8)
    out = clf.predict_roi(blank_roi)
    assert isinstance(out.confidence, float)
    assert len(out.top_candidates) >= 1
    assert out.rejected
