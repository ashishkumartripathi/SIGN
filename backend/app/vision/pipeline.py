"""The recognition engine: detect -> crop -> classify -> decide.

This is the component the whole product rests on, and the only place where a
prediction is produced. Both entry points (uploaded image, camera frame) run
through :meth:`RecognitionEngine.recognize`, so there is no "good" path for
uploads and a weaker path for the camera. The only difference between the two
modes is the MediaPipe tracking mode and the input size budget.

Ordering matters for both honesty and cost: detection runs first, and if there is
no hand the classifier is never invoked. That makes ``no_hand`` a genuine
observation rather than a low-confidence class, and it removes most of the wasted
compute on empty frames.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Settings
from ..logging_setup import get_logger
from ..model_registry import ModelEntry
from ..vocabulary import Gesture
from .cnn import CnnClassifier
from .hand_detector import HandDetector, HandObservation, _square_bbox
from .rejection import Candidate, Decision, decide, merge_aliases

log = get_logger(__name__)


@dataclass(slots=True)
class RecognitionResult:
    decision: Decision
    hand: HandObservation
    frame_width: int
    frame_height: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    image_source: str = "image"
    debug_preview_png: bytes | None = None

    def as_public(self, model: ModelEntry) -> dict:
        top: Gesture | None = self.decision.gesture
        gesture_payload = None
        if top is not None:
            gesture_payload = {
                "id": top.id,
                "label": top.label,
                "display": top.display,
                "kind": top.kind,
                "meaning": top.meaning,
                "limitations": top.limitations,
            }
        return {
            "status": self.decision.status,
            "gesture": gesture_payload,
            "confidence": round(self.decision.confidence, 4),
            "margin": round(self.decision.margin, 4),
            "rejection": {
                "reason": self.decision.reason,
                "confidenceAccepted": self.decision.status == "recognized",
            },
            "alternatives": [c.as_public() for c in self.decision.candidates],
            "hand": self.hand.as_public(self.frame_width, self.frame_height),
            "frame": {"width": self.frame_width, "height": self.frame_height},
            "timing": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "source": self.image_source,
            "model": {"id": model.id, "version": model.version},
        }


def crop_hand(
    frame: np.ndarray,
    observation: HandObservation,
    *,
    padding: float,
) -> np.ndarray:
    """Square crop around the detected hand, re-padded and re-squared.

    The detector reports an unpadded box; padding is applied here so the policy is
    one number in config, and so the crop can be reproduced in tests from a
    landmark matrix alone.
    """
    height, width = frame.shape[:2]
    if not observation.present or observation.landmarks_px is None:
        return frame

    xs = np.clip(observation.landmarks_px[:, 0], 0, width - 1)
    ys = np.clip(observation.landmarks_px[:, 1], 0, height - 1)
    x0, y0, x1, y1 = _square_bbox(xs, ys, width, height, padding=max(0.0, padding))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return frame
    return frame[y0:y1, x0:x1]


class RecognitionEngine:
    """Owns one detector + one classifier. Not thread-safe by design.

    Concurrency is handled one level up by :class:`EnginePool`, which gives each
    in-flight request exclusive use of an engine.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        model: ModelEntry,
        detector: HandDetector,
        classifier: CnnClassifier,
        unknown_floor: float = 0.33,
    ) -> None:
        self.settings = settings
        self.model = model
        self.detector = detector
        self.classifier = classifier
        self.unknown_floor = unknown_floor

    def close(self) -> None:
        self.detector.close()

    # -- public ------------------------------------------------------------
    def recognize(
        self,
        rgb: np.ndarray,
        *,
        source: str = "image",
        include_preview: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
    ) -> RecognitionResult:
        started = time.perf_counter()
        height, width = rgb.shape[:2]

        detection_started = time.perf_counter()
        # Identical call for both sources: the detector is stateless per frame.
        observation = self.detector.detect(rgb)
        detect_ms = (time.perf_counter() - detection_started) * 1000.0

        if not observation.present:
            total_ms = (time.perf_counter() - started) * 1000.0
            return RecognitionResult(
                decision=decide(
                    [],
                    hand_present=False,
                    hand_too_small=False,
                    confidence_threshold=self.settings.confidence_threshold,
                    margin_threshold=self.settings.margin_threshold,
                    unknown_floor=self.unknown_floor,
                ),
                hand=observation,
                frame_width=width,
                frame_height=height,
                timings_ms={"detect": detect_ms, "classify": 0.0, "total": total_ms},
                image_source=source,
            )

        crop = crop_hand(rgb, observation, padding=self.settings.crop_padding)

        classify_started = time.perf_counter()
        probs = self.classifier.predict_proba(crop)
        classify_ms = (time.perf_counter() - classify_started) * 1000.0

        candidates: list[Candidate] = merge_aliases(probs, self.model.labels, self.model.mapping)
        decision = decide(
            candidates,
            hand_present=True,
            hand_too_small=observation.too_small,
            confidence_threshold=(
                self.settings.confidence_threshold
                if confidence_threshold is None
                else confidence_threshold
            ),
            margin_threshold=(
                self.settings.margin_threshold if margin_threshold is None else margin_threshold
            ),
            unknown_floor=self.unknown_floor,
        )

        preview = None
        if include_preview:
            from .imageops import encode_png  # local import keeps the hot path lean

            preview = encode_png(crop)

        total_ms = (time.perf_counter() - started) * 1000.0
        return RecognitionResult(
            decision=decision,
            hand=observation,
            frame_width=width,
            frame_height=height,
            timings_ms={"detect": detect_ms, "classify": classify_ms, "total": total_ms},
            image_source=source,
            debug_preview_png=preview,
        )


class EnginePool:
    """Bounded pool of engines, giving each request exclusive detector/classifier use.

    MediaPipe graphs hold internal state and are not safe to share across threads.
    Rather than serialising every request behind one global lock (which collapses
    throughput under a camera loop plus an upload), requests lease an engine. When
    the lease cannot be acquired the request fails fast with ``inference_busy``,
    which is a better contract for a throttled client than an unbounded queue.
    """

    def __init__(self, engines: list[RecognitionEngine], *, timeout: float = 5.0) -> None:
        import queue

        if not engines:
            raise ValueError("EnginePool requires at least one engine")
        self._queue: queue.Queue[RecognitionEngine] = queue.Queue()
        for engine in engines:
            self._queue.put(engine)
        self._engines = engines
        self._timeout = timeout

    @property
    def size(self) -> int:
        return len(self._engines)

    def acquire(self, timeout: float | None = None) -> RecognitionEngine | None:
        import queue

        try:
            return self._queue.get(timeout=self._timeout if timeout is None else timeout)
        except queue.Empty:
            return None

    def release(self, engine: RecognitionEngine) -> None:
        self._queue.put(engine)

    def close(self) -> None:
        for engine in self._engines:
            engine.close()
