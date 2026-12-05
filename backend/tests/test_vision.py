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


@pytest.mark.parametrize("aspect_ratio", [0.75, 1.0, 4.0 / 3.0, 16.0 / 9.0])
def test_aspect_ratio_normalization_preserves_geometry_across_camera_and_uploads(aspect_ratio):
    clf = LandmarkCoreClassifier()
    square_pts = make_hand_landmarks(
        extended={"thumb": True, "index": True, "middle": False, "ring": False, "pinky": False},
        angle_deg=42.0,
        scale=0.85,
        offset=(0.5, 0.5),
    )
    # Simulate projecting that isotropic hand onto a frame with W/H = aspect_ratio
    projected = square_pts.copy()
    projected[:, 0] = 0.5 + (square_pts[:, 0] - 0.5) / aspect_ratio
    projected[:, 2] = square_pts[:, 2] / aspect_ratio

    feats_square = extract_landmark_features(square_pts, handedness="Right", aspect_ratio=1.0)
    feats_proj = extract_landmark_features(projected, handedness="Right", aspect_ratio=aspect_ratio)

    for k in feats_square.finger_extension:
        assert abs(feats_square.finger_extension[k] - feats_proj.finger_extension[k]) < 1e-4
    assert abs(feats_square.thumb_index_pinch_ratio - feats_proj.thumb_index_pinch_ratio) < 1e-4

    out = clf.predict(feats_proj)
    assert not out.rejected
    assert out.gesture_id == "l_sign"


def test_left_and_right_hand_consistency_for_all_12_gestures():
    clf = LandmarkCoreClassifier()
    cases = [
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
    ]
    for expected_id, kwargs in cases:
        pts_left = make_hand_landmarks(mirror_x=True, **kwargs)
        feats_left = extract_landmark_features(pts_left, handedness="Left")
        out_left = clf.predict(feats_left)
        assert not out_left.rejected, f"Left-hand failed for {expected_id}: {out_left}"
        assert out_left.gesture_id == expected_id


def test_boundary_separation_and_negative_ood_poses():
    clf = LandmarkCoreClassifier()

    # 1. Closed fist with thumb tucked near index and tilted vertically should stay closed_fist
    fist = make_hand_landmarks({"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False})
    fist[3] = [0.47, 0.56, -0.02]
    fist[4] = [0.47, 0.50, -0.02]
    out_fist = clf.predict(extract_landmark_features(fist, handedness="Right"))
    assert not out_fist.rejected
    assert out_fist.gesture_id == "closed_fist"

    # 2. Horizontal sideways thumb with curled fingers (neither thumbs_up nor thumbs_down) must be rejected
    sideways_thumb = make_hand_landmarks({"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False})
    sideways_thumb[2] = [0.40, 0.65, 0.0]
    sideways_thumb[3] = [0.33, 0.65, 0.0]
    sideways_thumb[4] = [0.25, 0.65, 0.0]
    out_sideways = clf.predict(extract_landmark_features(sideways_thumb, handedness="Right"))
    assert out_sideways.rejected
    assert out_sideways.gesture_id is None

    # 3. Unseparated two fingers (ASL 'U' — unsupported) must not pass as peace_sign
    asl_u = make_hand_landmarks(
        {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        spread=0.005,
    )
    out_u = clf.predict(extract_landmark_features(asl_u, handedness="Right"))
    assert out_u.rejected
    assert out_u.gesture_id is None

    # 4. Flat open_palm with fingers held closer together remains open_palm rather than four_fingers
    relaxed_palm = make_hand_landmarks(
        {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        spread=0.055,
    )
    out_palm = clf.predict(extract_landmark_features(relaxed_palm, handedness="Right"))
    assert not out_palm.rejected
    assert out_palm.gesture_id == "open_palm"


def test_landmark_core_classification_latency_regression_budget():
    import time

    clf = LandmarkCoreClassifier()
    pts = make_hand_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    timings_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        feats = extract_landmark_features(pts, handedness="Right", aspect_ratio=16.0 / 9.0)
        clf.predict(feats)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    p95 = sorted(timings_ms)[47]
    assert p95 < 10.0, f"Pure landmark extraction + rule classification regressed: p95={p95:.2f}ms"
