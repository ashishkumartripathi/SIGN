"""Hand detection and landmark extraction.

Pinned MediaPipe is 1.x, where the legacy ``mp.solutions.hands`` graph was removed
and replaced by the **Tasks** API (``vision.HandLandmarker``). That successor is
what this module targets; a legacy ``solutions`` path is kept as a fallback so the
package also runs on 0.10.x deployments.

Mode choice
-----------
The Tasks API offers IMAGE and VIDEO running modes. VIDEO mode requires a strictly
increasing timestamp per stream and carries tracker state between calls. A server
that receives independent HTTP requests from several clients cannot honour that
contract: frames are dropped, reordered across clients, and uploaded images are not
part of any stream at all. We therefore use the stateless IMAGE path for both camera
frames and uploads, which has two benefits:

* camera and upload results come from *identical* processing, so the "same
  pipeline" claim in the product is literally true;
* there is no cross-request tracker state to corrupt.

The cost is a slightly higher per-frame latency than tracked video mode; measured
values are in docs/AI_MODEL_CARD.md.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..logging_setup import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class DetectedHand:
    """Single detected hand within a frame."""

    landmarks: np.ndarray  # (21, 3) normalised, z is relative depth
    landmarks_px: np.ndarray  # (21, 2) pixels in the source frame
    handedness: str | None = None
    score: float = 0.0
    bbox_px: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1
    too_small: bool = False

    def as_public(self, frame_w: int, frame_h: int) -> dict:
        box = None
        if self.bbox_px:
            x0, y0, x1, y1 = self.bbox_px
            box = {
                "x": round(x0 / frame_w, 4),
                "y": round(y0 / frame_h, 4),
                "w": round((x1 - x0) / frame_w, 4),
                "h": round((y1 - y0) / frame_h, 4),
            }
        return {
            "handedness": self.handedness,
            "score": round(self.score, 4),
            "bbox": box,
            "tooSmall": self.too_small,
            "landmarks": [[round(float(x), 4), round(float(y), 4)] for x, y, _z in self.landmarks],
        }


@dataclass(slots=True)
class HandObservation:
    """What the detector saw, independent of any classification."""

    present: bool
    hand_count: int = 0
    landmarks: np.ndarray | None = None  # (21, 3) normalised, z is relative depth
    landmarks_px: np.ndarray | None = None  # (21, 2) pixels in the source frame
    handedness: str | None = None
    score: float = 0.0
    bbox_px: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1
    too_small: bool = False
    hands: tuple[DetectedHand, ...] = ()

    def as_public(self, frame_w: int, frame_h: int) -> dict:
        box = None
        if self.bbox_px:
            x0, y0, x1, y1 = self.bbox_px
            box = {
                "x": round(x0 / frame_w, 4),
                "y": round(y0 / frame_h, 4),
                "w": round((x1 - x0) / frame_w, 4),
                "h": round((y1 - y0) / frame_h, 4),
            }
        landmarks = None
        if self.landmarks is not None:
            # The client draws these over the preview, so they must be in the same
            # coordinate space as the frame it sent: normalised, origin top-left.
            landmarks = [
                [round(float(x), 4), round(float(y), 4)] for x, y, _z in self.landmarks
            ]
        return {
            "detected": self.present,
            "count": self.hand_count,
            "handedness": self.handedness,
            "score": round(self.score, 4),
            "bbox": box,
            "tooSmall": self.too_small,
            "landmarks": landmarks,
            "hands": [h.as_public(frame_w, frame_h) for h in self.hands],
        }


EMPTY = HandObservation(present=False)


def _square_bbox(
    xs: np.ndarray,
    ys: np.ndarray,
    frame_w: int,
    frame_h: int,
    padding: float,
) -> tuple[int, int, int, int]:
    """Turn a landmark extent into a padded square, clamped to the frame.

    Square so the 64x64 resize does not anisotropically squash the hand: finger
    length ratios are discriminative for letters like G/H/P/Q.
    """
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())

    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0)
    side = max(side, 8.0)  # guard collapsed landmarks
    side *= 1.0 + 2.0 * padding
    half = side / 2.0

    left = max(0, int(round(cx - half)))
    top = max(0, int(round(cy - half)))
    right = min(frame_w, int(round(cx + half)))
    bottom = min(frame_h, int(round(cy + half)))

    w, h = right - left, bottom - top
    if w <= 0 or h <= 0:
        return (0, 0, frame_w, frame_h)
    if w != h:
        # Clamping ate one axis; re-square around the surviving centre so the hand
        # stays centred instead of being pushed into a corner.
        side_px = min(w, h)
        cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
        left = int(max(0, min(frame_w - side_px, round(cx - side_px / 2))))
        top = int(max(0, min(frame_h - side_px, round(cy - side_px / 2))))
        right, bottom = left + side_px, top + side_px
    return (left, top, right, bottom)


class HandDetector:
    """One landmarker instance. Not thread-safe: owned by exactly one engine."""

    def __init__(
        self,
        *,
        model_path: Path | None,
        detection_confidence: float,
        tracking_confidence: float,
        presence_confidence: float | None = None,
        max_hands: int = 2,
        swap_handedness: bool = True,
    ) -> None:
        import mediapipe as mp  # lazy: ~0.5s and noisy at import

        self._mp = mp
        self._lock = threading.Lock()
        self._swap = swap_handedness
        self._backend = "tasks"

        options = None
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            if model_path is None or not Path(model_path).exists():
                raise FileNotFoundError(
                    "hand_landmarker.task not found; run scripts/fetch_models.py"
                )
            options = vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=presence_confidence
                if presence_confidence is not None
                else detection_confidence,
                min_tracking_confidence=tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp_format = mp.ImageFormat.SRGB
        except Exception:
            # Older mediapipe (0.10.x) keeps the legacy graph API.
            legacy_hands = getattr(getattr(mp, "solutions", None), "hands", None)
            if legacy_hands is None:
                raise
            log.warning("falling back to legacy mediapipe solutions API")
            self._backend = "solutions"
            self._legacy = legacy_hands.Hands(
                static_image_mode=True,
                max_num_hands=max_hands,
                min_detection_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence,
                model_complexity=1,
            )

    def close(self) -> None:
        target = getattr(self, "_landmarker", None) or getattr(self, "_legacy", None)
        try:
            target.close()  # type: ignore[union-attr]
        except Exception:  # pragma: no cover - teardown best effort
            log.warning("hand detector close failed", exc_info=True)

    # -- internals ---------------------------------------------------------
    def _swap_label(self, label: str | None) -> str | None:
        if not self._swap or label is None:
            return label
        # MediaPipe's handedness assumes horizontally mirrored (selfie) input. The
        # browser sends the unmirrored sensor frame, so the physical hand is the
        # opposite of the reported one.
        if label == "Left":
            return "Right"
        if label == "Right":
            return "Left"
        return label

    def _from_tasks(self, results, rgb: np.ndarray) -> HandObservation:
        hands = getattr(results, "hand_landmarks", None) or []
        if not hands:
            return HandObservation(present=False)

        frame_h, frame_w = rgb.shape[:2]
        handedness_list = getattr(results, "handedness", None) or []
        parsed: list[DetectedHand] = []
        for idx, chosen in enumerate(hands):
            raw = np.array([[lm.x, lm.y, lm.z] for lm in chosen], dtype=np.float32)
            if raw.shape != (21, 3) or not np.isfinite(raw).all():
                log.warning("discarding malformed landmark matrix", extra={"shape": list(raw.shape)})
                continue
            score = 0.0
            label = None
            if idx < len(handedness_list) and handedness_list[idx]:
                score = float(handedness_list[idx][0].score)
                label = self._swap_label(handedness_list[idx][0].category_name)
            xs = np.clip(raw[:, 0] * frame_w, 0, frame_w - 1)
            ys = np.clip(raw[:, 1] * frame_h, 0, frame_h - 1)
            bbox = _square_bbox(xs, ys, frame_w, frame_h, padding=0.0)
            too_small = bool((bbox[2] - bbox[0]) < 40 or (bbox[3] - bbox[1]) < 40)
            parsed.append(
                DetectedHand(
                    landmarks=raw,
                    landmarks_px=np.stack([xs, ys], axis=1),
                    handedness=label,
                    score=score if score > 0 else 0.0,
                    bbox_px=bbox,
                    too_small=too_small,
                )
            )

        if not parsed:
            return HandObservation(present=False)

        ordered = sorted(parsed, key=lambda h: h.score, reverse=True)
        primary = ordered[0]
        return HandObservation(
            present=True,
            hand_count=len(ordered),
            landmarks=primary.landmarks,
            landmarks_px=primary.landmarks_px,
            handedness=primary.handedness,
            score=primary.score,
            bbox_px=primary.bbox_px,
            too_small=primary.too_small,
            hands=tuple(ordered),
        )

    def _from_solutions(self, results, rgb: np.ndarray) -> HandObservation:
        if not results.multi_hand_landmarks:
            return HandObservation(present=False)
        frame_h, frame_w = rgb.shape[:2]
        handedness_list = getattr(results, "multi_handedness", None) or []
        parsed: list[DetectedHand] = []
        for idx, chosen in enumerate(results.multi_hand_landmarks):
            raw = np.array([[lm.x, lm.y, lm.z] for lm in chosen.landmark], dtype=np.float32)
            if raw.shape != (21, 3) or not np.isfinite(raw).all():
                continue
            score = 0.0
            label = None
            if idx < len(handedness_list):
                score = float(handedness_list[idx].classification[0].score)
                label = self._swap_label(handedness_list[idx].classification[0].label)
            xs = np.clip(raw[:, 0] * frame_w, 0, frame_w - 1)
            ys = np.clip(raw[:, 1] * frame_h, 0, frame_h - 1)
            bbox = _square_bbox(xs, ys, frame_w, frame_h, padding=0.0)
            too_small = bool((bbox[2] - bbox[0]) < 40 or (bbox[3] - bbox[1]) < 40)
            parsed.append(
                DetectedHand(
                    landmarks=raw,
                    landmarks_px=np.stack([xs, ys], axis=1),
                    handedness=label,
                    score=score if score > 0 else 0.0,
                    bbox_px=bbox,
                    too_small=too_small,
                )
            )

        if not parsed:
            return HandObservation(present=False)

        ordered = sorted(parsed, key=lambda h: h.score, reverse=True)
        primary = ordered[0]
        return HandObservation(
            present=True,
            hand_count=len(ordered),
            landmarks=primary.landmarks,
            landmarks_px=primary.landmarks_px,
            handedness=primary.handedness,
            score=primary.score,
            bbox_px=primary.bbox_px,
            too_small=primary.too_small,
            hands=tuple(ordered),
        )

    # -- public ------------------------------------------------------------
    def detect(self, rgb: np.ndarray) -> HandObservation:
        """Run detection on an RGB uint8 frame."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("detect() expects an (H, W, 3) RGB array")
        height, width = rgb.shape[:2]
        if width < 16 or height < 16:
            return EMPTY

        buffer = np.ascontiguousarray(rgb)
        with self._lock:
            if self._backend == "tasks":
                image = self._mp.Image(image_format=self._mp_format, data=buffer)
                results = self._landmarker.detect(image)
                observation = self._from_tasks(results, buffer)
            else:
                results = self._legacy.process(buffer)
                observation = self._from_solutions(results, buffer)

        if observation.present and observation.bbox_px:
            x0, y0, x1, y1 = observation.bbox_px
            if (x1 - x0) < 40 or (y1 - y0) < 40:
                observation.too_small = True
        return observation
