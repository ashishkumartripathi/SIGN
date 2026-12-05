"""Unit tests for landmark normalization, deterministic landmark_core rules, and rejection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.vision.landmark_classifier import LandmarkCoreClassifier
from app.vision.landmark_features import (
    LandmarkValidationError,
    extract_landmark_features,
)


def make_hand_landmarks(
    extended: dict[str, bool],
    thumb_up: bool = False,
    thumb_down: bool = False,
    pinch_thumb_index: bool = False,
    spread: float = 0.08,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.5, 0.72),
    mirror_x: bool = False,
) -> np.ndarray:
    """Construct anatomically plausible 21 (x, y, z) landmarks in [0, 1] image coordinates."""
    pts = np.zeros((21, 3), dtype=np.float32)

    mcp_x = {"index": -0.055, "middle": -0.015, "ring": 0.025, "pinky": 0.065}
    mcp_y = {"index": -0.17, "middle": -0.18, "ring": -0.17, "pinky": -0.155}
    lengths = {"index": 0.055, "middle": 0.062, "ring": 0.057, "pinky": 0.046}
    indices = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }

    for idx_pos, name in enumerate(["index", "middle", "ring", "pinky"]):
        mcp, pip, dip, tip = indices[name]
        bx, by = mcp_x[name], mcp_y[name]
        seg = lengths[name]
        pts[mcp] = [bx, by, 0.0]
        fan = (idx_pos - 1.5) * spread
        if extended.get(name, False):
            pts[pip] = [bx + fan * 0.35, by - seg, 0.0]
            pts[dip] = [bx + fan * 0.70, by - seg * 1.85, 0.0]
            pts[tip] = [bx + fan * 1.05, by - seg * 2.65, 0.0]
        else:
            pts[pip] = [bx, by - seg * 0.55, -0.02]
            pts[dip] = [bx, by + seg * 0.15, -0.04]
            pts[tip] = [bx, by + seg * 0.65, -0.03]

    pts[1] = [-0.045, -0.045, 0.0]
    pts[2] = [-0.08, -0.095, 0.0]
    if pinch_thumb_index:
        pts[6] = [-0.065, -0.21, -0.01]
        pts[7] = [-0.075, -0.18, -0.02]
        pts[8] = [-0.085, -0.15, -0.02]
        pts[3] = [-0.09, -0.125, -0.01]
        pts[4] = [-0.086, -0.148, -0.02]
    elif thumb_up:
        pts[2] = [-0.06, -0.13, 0.0]
        pts[3] = [-0.06, -0.21, 0.0]
        pts[4] = [-0.06, -0.29, 0.0]
    elif thumb_down:
        pts[1] = [-0.04, 0.04, 0.0]
        pts[2] = [-0.06, 0.11, 0.0]
        pts[3] = [-0.06, 0.19, 0.0]
        pts[4] = [-0.06, 0.27, 0.0]
    elif extended.get("thumb", False):
        pts[3] = [-0.135, -0.13, 0.0]
        pts[4] = [-0.185, -0.165, 0.0]
    else:
        pts[3] = [-0.03, -0.11, -0.02]
        pts[4] = [0.02, -0.12, -0.03]

    if mirror_x:
        pts[:, 0] = -pts[:, 0]

    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot_xy = np.stack(
        [pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c],
        axis=1,
    )
    pts[:, :2] = rot_xy * scale
    pts[:, 2] *= scale
    pts[:, 0] += offset[0]
    pts[:, 1] += offset[1]
    return pts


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
    assert not out.rejected
    assert out.gesture_id == expected_id
    assert out.confidence >= 0.62


def test_landmark_core_invariance_scale_rotation_and_left_hand():
    clf = LandmarkCoreClassifier()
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
    pts = make_hand_landmarks(
        extended={"thumb": False, "index": False, "middle": False, "ring": True, "pinky": False}
    )
    feats = extract_landmark_features(pts, handedness="Right")
    out = clf.predict(feats)
    assert out.rejected
    assert out.gesture_id is None
