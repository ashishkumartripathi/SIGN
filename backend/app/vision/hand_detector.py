"""MediaPipe HandLandmarker integration with multi-hand selection and ROI extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .landmark_features import (
    LandmarkValidationError,
    NormalizedHandFeatures,
    extract_landmark_features,
)


@dataclass(frozen=True)
class HandDetectionResult:
    """Result of running hand detection and landmark normalization on a frame."""

    detected: bool
    hand_count: int
    reason: str | None = None
    features: NormalizedHandFeatures | None = None
    roi_rgb: np.ndarray | None = None
    roi_bbox_px: tuple[int, int, int, int] | None = None


class HandDetector:
    """Thread-safe wrapper around MediaPipe Tasks HandLandmarker."""

    def __init__(
        self,
        model_path: Path,
        max_num_hands: int = 2,
        min_hand_detection_confidence: float = 0.55,
        min_hand_presence_confidence: float = 0.50,
    ) -> None:
        self.model_path = Path(model_path)
        self.max_num_hands = max_num_hands
        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_hand_presence_confidence = min_hand_presence_confidence
        self._landmarker: Any = None
        self._backend_name: str = "uninitialized"
        self._load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        self._ensure_loaded()
        return self._landmarker is not None

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_loaded(self) -> None:
        if self._landmarker is not None or self._load_error is not None:
            return
        if not self.model_path.exists():
            self._load_error = f"MediaPipe task asset not found at {self.model_path}"
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base_options = mp_python.BaseOptions(
                model_asset_path=str(self.model_path.resolve())
            )
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_hand_detection_confidence,
                min_hand_presence_confidence=self.min_hand_presence_confidence,
            )
            self._mp = mp
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
            self._backend_name = f"mediapipe_tasks_{getattr(mp, '__version__', 'unknown')}"
        except Exception as exc:  # pragma: no cover - environment dependency guard
            self._load_error = f"{type(exc).__name__}: {exc}"

    def detect(self, rgb_image: np.ndarray) -> HandDetectionResult:
        """Detect hands in an RGB uint8 image and extract primary hand features + ROI crop."""
        self._ensure_loaded()
        if self._landmarker is None:
            raise RuntimeError(self._load_error or "HandLandmarker failed to initialize.")

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_image, dtype=np.uint8),
        )
        result = self._landmarker.detect(mp_image)
        hand_landmarks_list = getattr(result, "hand_landmarks", None) or []
        handedness_list = getattr(result, "handedness", None) or []

        if not hand_landmarks_list:
            return HandDetectionResult(
                detected=False,
                hand_count=0,
                reason="no_hand_detected",
            )

        candidates: list[NormalizedHandFeatures] = []
        for idx, raw_lms in enumerate(hand_landmarks_list):
            coords = [(float(lm.x), float(lm.y), float(lm.z)) for lm in raw_lms]
            handed_label = "Right"
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                handed_label = getattr(cat, "category_name", None) or getattr(
                    cat, "display_name", "Right"
                )
            try:
                feats = extract_landmark_features(coords, handedness=handed_label)
                candidates.append(feats)
            except LandmarkValidationError:
                continue

        if not candidates:
            return HandDetectionResult(
                detected=False,
                hand_count=len(hand_landmarks_list),
                reason="invalid_landmarks",
            )

        # Select primary hand by largest bounding box area
        primary = max(candidates, key=lambda f: f.bbox_area)
        if primary.bbox_area < 0.004:
            return HandDetectionResult(
                detected=False,
                hand_count=len(candidates),
                reason="hand_too_small",
            )

        roi_rgb, roi_bbox_px = self._extract_square_roi(rgb_image, primary.bbox_norm)
        return HandDetectionResult(
            detected=True,
            hand_count=len(candidates),
            features=primary,
            roi_rgb=roi_rgb,
            roi_bbox_px=roi_bbox_px,
        )

    @staticmethod
    def _extract_square_roi(
        rgb_image: np.ndarray,
        bbox_norm: tuple[float, float, float, float],
        padding_ratio: float = 0.28,
        target_size: int = 128,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Crop a padded square region around the detected hand landmarks."""
        h, w, _ = rgb_image.shape
        x_min, y_min, x_max, y_max = bbox_norm
        bw = max(x_max - x_min, 0.05) * w
        bh = max(y_max - y_min, 0.05) * h
        side = max(bw, bh) * (1.0 + 2.0 * padding_ratio)
        cx = ((x_min + x_max) * 0.5) * w
        cy = ((y_min + y_max) * 0.5) * h

        left = max(0, int(round(cx - side * 0.5)))
        top = max(0, int(round(cy - side * 0.5)))
        right = min(w, int(round(cx + side * 0.5)))
        bottom = min(h, int(round(cy + side * 0.5)))

        if right <= left or bottom <= top:
            resized = np.asarray(
                Image.fromarray(rgb_image).resize((target_size, target_size)),
                dtype=np.uint8,
            )
            return resized, (0, 0, w, h)

        crop = rgb_image[top:bottom, left:right]
        # Pad non-square edge crops cleanly with border replication/neutral gray to avoid distortion
        ch, cw, _ = crop.shape
        max_dim = max(ch, cw)
        square = np.full((max_dim, max_dim, 3), 128, dtype=np.uint8)
        y_off = (max_dim - ch) // 2
        x_off = (max_dim - cw) // 2
        square[y_off : y_off + ch, x_off : x_off + cw] = crop
        resized = np.asarray(
            Image.fromarray(square).resize((target_size, target_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        return resized, (left, top, right, bottom)

    def close(self) -> None:
        if self._landmarker is not None and hasattr(self._landmarker, "close"):
            self._landmarker.close()
            self._landmarker = None
