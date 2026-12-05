"""Scale-, translation-, and orientation-invariant MediaPipe 21-landmark feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# MediaPipe 21 HandLandmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class LandmarkValidationError(ValueError):
    """Raised when extracted hand landmarks are malformed or degenerate."""


@dataclass(frozen=True)
class NormalizedHandFeatures:
    """Structured canonical pose vector and anatomical descriptors for a single hand."""

    raw_landmarks: np.ndarray  # (21, 3) in [0, 1] image coords
    canonical_coords: np.ndarray  # (21, 3) wrist-centered, palm-scaled, rotated & handedness-aligned
    palm_size: float
    handedness: str
    bbox_norm: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)
    bbox_area: float
    edge_clipped: bool
    tilt_cos: float
    tilt_sin: float
    finger_extension: dict[str, float]  # thumb, index, middle, ring, pinky in [0, 1]
    finger_straightness: dict[str, float]  # cosine alignment [-1, 1]
    thumb_vertical_score: float  # +1 up, -1 down in image space
    thumb_out_ratio: float
    thumb_index_pinch_ratio: float
    index_middle_sep_ratio: float
    finger_spread_ratio: float
    feature_vector: np.ndarray  # 79-dim ML-ready vector
    palm_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def finger_state_summary(self) -> dict[str, str]:
        return {
            name: (
                "extended"
                if score >= 0.62
                else ("curled" if score <= 0.40 else "ambiguous")
            )
            for name, score in self.finger_extension.items()
        }


def _safe_unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.zeros_like(vec)
    return vec / norm


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def compute_palm_orientation(
    pts_iso: np.ndarray,
    handedness: str = "Right",
) -> tuple[float, float, float]:
    """Compute anatomical 3D palm normal unit vector from isotropic landmarks.

    Standardizes chirality so the Z component distinguishes palm-facing vs
    dorsal/back-of-hand orientation consistently across Left and Right hands.
    """
    v_index = pts_iso[INDEX_MCP] - pts_iso[WRIST]
    v_pinky = pts_iso[PINKY_MCP] - pts_iso[WRIST]
    cross = np.cross(v_index, v_pinky)
    if str(handedness).lower().startswith("l"):
        cross = -cross
    unit = _safe_unit(cross.astype(np.float32))
    return (float(unit[0]), float(unit[1]), float(unit[2]))


def extract_landmark_features(
    landmarks: Sequence[tuple[float, float, float]] | np.ndarray,
    handedness: str = "Right",
    *,
    aspect_ratio: float = 1.0,
) -> NormalizedHandFeatures:
    """Validate 21 hand landmarks and compute invariant geometric + ML features.

    Args:
        landmarks: Sequence or array of 21 `(x, y, z)` normalized MediaPipe coordinates.
        handedness: `'Left'` or `'Right'` physical handedness label.
        aspect_ratio: Frame `width / height`. MediaPipe normalizes `x` and `z` by image
            width and `y` by image height; multiplying `(x, z)` by `aspect_ratio`
            restores isotropic Euclidean geometry across 16:9 camera frames and
            portrait/square uploaded images.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise LandmarkValidationError(
            f"Expected shape (21, 3) for hand landmarks, got {pts.shape}."
        )
    if not np.all(np.isfinite(pts)):
        raise LandmarkValidationError("Hand landmarks contain NaN or infinite values.")
    if not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise LandmarkValidationError("Frame aspect_ratio must be a finite positive number.")

    xy = pts[:, :2]
    x_min, y_min = float(np.min(xy[:, 0])), float(np.min(xy[:, 1]))
    x_max, y_max = float(np.max(xy[:, 0])), float(np.max(xy[:, 1]))
    bbox_area = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    if bbox_area < 1e-4:
        raise LandmarkValidationError("Hand bounding box area is too small or collapsed.")

    edge_clipped = bool(
        x_min < 0.012 or y_min < 0.012 or x_max > 0.988 or y_max > 0.988
    )

    # Convert to isotropic height-scaled coordinates so camera frames (e.g. 16:9)
    # and uploaded photos (e.g. 3:4 portrait or 1:1) obey identical geometry.
    iso = pts.copy()
    if abs(aspect_ratio - 1.0) > 1e-6:
        iso[:, 0] *= float(aspect_ratio)
        iso[:, 2] *= float(aspect_ratio)
    iso_xy = iso[:, :2]

    # Palm scale: 2D/3D distance from wrist (0) to middle MCP (9), stabilized with index->pinky width
    palm_axis_2d = iso_xy[MIDDLE_MCP] - iso_xy[WRIST]
    palm_len_2d = float(np.linalg.norm(palm_axis_2d))
    palm_len_3d = float(np.linalg.norm(iso[MIDDLE_MCP] - iso[WRIST]))
    palm_width_3d = float(np.linalg.norm(iso[INDEX_MCP] - iso[PINKY_MCP]))
    palm_size = max(palm_len_3d, palm_width_3d, 1e-4)
    if palm_len_2d < 1e-4 and palm_len_3d < 1e-4:
        raise LandmarkValidationError("Degenerate palm scale detected.")

    # Translation & scale normalization
    centered = (iso - iso[WRIST]) / palm_size

    # Canonical 2D orientation alignment: rotate so wrist->middle_mcp aligns along (0, -1)
    if palm_len_2d >= 1e-4:
        ux, uy = palm_axis_2d / palm_len_2d
        # Angle from current axis (ux, uy) to (0, -1): cos_a = -uy, sin_a = -ux
        cos_a = -uy
        sin_a = -ux
        tilt_cos = float(-uy)
        tilt_sin = float(ux)
    else:
        cos_a, sin_a = 1.0, 0.0
        tilt_cos, tilt_sin = 1.0, 0.0

    rot_x = centered[:, 0] * cos_a - centered[:, 1] * sin_a
    rot_y = centered[:, 0] * sin_a + centered[:, 1] * cos_a
    canonical = np.stack([rot_x, rot_y, centered[:, 2]], axis=1).astype(np.float32)

    # Canonicalize handedness (mirror canonical X for Left hand)
    norm_handedness = "Left" if str(handedness).lower().startswith("l") else "Right"
    if norm_handedness == "Left":
        canonical[:, 0] = -canonical[:, 0]

    palm_normal = compute_palm_orientation(iso, handedness=norm_handedness)

    # Anatomical extension & joint straightness scores (rotation & distance invariant)
    finger_specs = {
        "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
        "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    }
    finger_extension: dict[str, float] = {}
    finger_straightness: dict[str, float] = {}

    for name, (mcp, pip, dip, tip) in finger_specs.items():
        d_tip_wrist = float(np.linalg.norm(iso[tip] - iso[WRIST]))
        d_pip_wrist = float(np.linalg.norm(iso[pip] - iso[WRIST]))
        d_mcp_wrist = max(float(np.linalg.norm(iso[mcp] - iso[WRIST])), 1e-5)

        ratio_tip_mcp = d_tip_wrist / d_mcp_wrist
        # Extended fingers typically have tip/mcp >= 1.65; curled <= 1.15
        ext_from_ratio = _clip01((ratio_tip_mcp - 1.10) / 0.65)
        tip_beyond_pip = _clip01(((d_tip_wrist - d_pip_wrist) / palm_size + 0.10) / 0.45)

        v1 = _safe_unit(iso[pip] - iso[mcp])
        v2 = _safe_unit(iso[tip] - iso[pip])
        straight = float(np.dot(v1, v2))
        ext_from_angle = _clip01((straight - 0.15) / 0.70)

        finger_extension[name] = float(
            0.45 * ext_from_ratio + 0.30 * ext_from_angle + 0.25 * tip_beyond_pip
        )
        finger_straightness[name] = straight

    # Thumb extension uses opposition away from palm/wrist + joint straightness
    thumb_v1 = _safe_unit(iso[THUMB_IP] - iso[THUMB_MCP])
    thumb_v2 = _safe_unit(iso[THUMB_TIP] - iso[THUMB_IP])
    thumb_straight = float(np.dot(thumb_v1, thumb_v2))
    thumb_out_pinky = float(np.linalg.norm(iso[THUMB_TIP] - iso[PINKY_MCP])) / palm_size
    thumb_out_index = float(np.linalg.norm(iso[THUMB_TIP] - iso[INDEX_MCP])) / palm_size
    thumb_tip_wrist = float(np.linalg.norm(iso[THUMB_TIP] - iso[WRIST])) / palm_size
    thumb_ext_score = float(
        0.35 * _clip01((thumb_out_index - 0.38) / 0.45)
        + 0.30 * _clip01((thumb_out_pinky - 0.80) / 0.55)
        + 0.20 * _clip01((thumb_tip_wrist - 0.85) / 0.55)
        + 0.15 * _clip01((thumb_straight - 0.20) / 0.65)
    )
    finger_extension["thumb"] = thumb_ext_score
    finger_straightness["thumb"] = thumb_straight

    # Image-space vertical polarity for Thumbs Up / Thumbs Down (+1 = straight up, -1 = straight down)
    thumb_vec_img = iso_xy[THUMB_TIP] - iso_xy[THUMB_MCP]
    thumb_len_img = float(np.linalg.norm(thumb_vec_img))
    thumb_vertical_score = (
        float(-thumb_vec_img[1] / thumb_len_img) if thumb_len_img > 1e-4 else 0.0
    )

    thumb_index_pinch_ratio = (
        float(np.linalg.norm(iso[THUMB_TIP] - iso[INDEX_TIP])) / palm_size
    )
    index_middle_sep_ratio = (
        float(np.linalg.norm(iso[INDEX_TIP] - iso[MIDDLE_TIP])) / palm_size
    )
    mid_ring_sep = float(np.linalg.norm(iso[MIDDLE_TIP] - iso[RING_TIP])) / palm_size
    ring_pky_sep = float(np.linalg.norm(iso[RING_TIP] - iso[PINKY_TIP])) / palm_size
    finger_spread_ratio = (index_middle_sep_ratio + mid_ring_sep + ring_pky_sep) / 3.0

    # Assemble 79-dim ML feature vector:
    # 63 canonical coords + 5 finger extensions + 5 straightness + 6 relational/orientation metrics
    extra = np.array(
        [
            finger_extension["thumb"],
            finger_extension["index"],
            finger_extension["middle"],
            finger_extension["ring"],
            finger_extension["pinky"],
            finger_straightness["thumb"],
            finger_straightness["index"],
            finger_straightness["middle"],
            finger_straightness["ring"],
            finger_straightness["pinky"],
            thumb_vertical_score,
            thumb_out_pinky,
            thumb_index_pinch_ratio,
            index_middle_sep_ratio,
            finger_spread_ratio,
            tilt_cos,
        ],
        dtype=np.float32,
    )
    feature_vector = np.concatenate([canonical.reshape(-1), extra], axis=0)

    return NormalizedHandFeatures(
        raw_landmarks=pts,
        canonical_coords=canonical,
        palm_size=palm_size,
        handedness=norm_handedness,
        bbox_norm=(x_min, y_min, x_max, y_max),
        bbox_area=bbox_area,
        edge_clipped=edge_clipped,
        tilt_cos=tilt_cos,
        tilt_sin=tilt_sin,
        finger_extension=finger_extension,
        finger_straightness=finger_straightness,
        thumb_vertical_score=thumb_vertical_score,
        thumb_out_ratio=thumb_out_pinky,
        thumb_index_pinch_ratio=thumb_index_pinch_ratio,
        index_middle_sep_ratio=index_middle_sep_ratio,
        finger_spread_ratio=finger_spread_ratio,
        feature_vector=feature_vector,
        palm_normal=palm_normal,
    )
