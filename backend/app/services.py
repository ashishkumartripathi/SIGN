"""Service layer: owns the model registry, the engine pool and the recognition paths.

Routes stay thin. Everything that could fail in an interesting way lives here, so
it can be exercised directly from tests without an HTTP client.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .errors import (
    ImageDecodeError,
    InferenceBusy,
    InferenceFailed,
    InvalidRequest,
    ModelUnavailable,
    PayloadTooLarge,
)
from .logging_setup import get_logger
from .model_registry import ModelEntry, ModelRegistry, RegistryError
from .vision.cnn import ClassifierUnavailable, CnnClassifier
from .vision.hand_detector import HandDetector
from .vision.imageops import decode_base64_image, decode_rgb
from .vision.pipeline import EnginePool, RecognitionEngine

log = get_logger(__name__)


@dataclass(slots=True)
class ServiceStatus:
    registry: str = "unknown"
    classifier: str = "unknown"
    detector: str = "unknown"
    engines: int = 0

    @property
    def healthy(self) -> bool:
        return self.classifier == "ok" and self.detector == "ok" and self.engines > 0


class RecognitionService:
    """Process-wide recognition service."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.status = ServiceStatus()
        self._pool: EnginePool | None = None
        self._registry: ModelRegistry | None = None
        self._model: ModelEntry | None = None
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.startup_error: str | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Load registry -> model -> detector pool. Never raises.

        A failure leaves the process running in a *degraded* state so that
        ``/health`` can explain itself, instead of the container dying with a
        traceback and no diagnostic surface.
        """
        started = time.perf_counter()
        try:
            registry = ModelRegistry(self.settings.model_dir).load()
            self._registry = registry
            self.status.registry = "ok"
            entry = registry.get(self.settings.model_id) if self.settings.model_id else registry.active()
            self._model = entry
        except (RegistryError, OSError) as exc:
            self.startup_error = f"registry: {exc}"
            self.status.registry = "failed"
            log.error("model registry failed to load", exc_info=True)
            return

        try:
            classifier = CnnClassifier(
                model_path=entry.keras_path,
                labels=entry.labels,
                prefer_tflite=self.settings.prefer_tflite,
                tflite_path=entry.tflite_path,
                backend=self.settings.inference_backend,
            )
            self.status.classifier = "ok"
        except ClassifierUnavailable as exc:
            self.startup_error = f"classifier: {exc}"
            self.status.classifier = "failed"
            log.error("classifier failed to load", exc_info=True)
            return

        try:
            engines = [
                RecognitionEngine(
                    settings=self.settings,
                    model=entry,
                    detector=HandDetector(
                        model_path=self.settings.hand_model_path,
                        detection_confidence=self.settings.hand_detection_confidence,
                        tracking_confidence=self.settings.hand_tracking_confidence,
                        max_hands=self.settings.max_hands,
                    ),
                    classifier=classifier,
                )
                for _ in range(self.settings.inference_workers)
            ]
            self._pool = EnginePool(engines, timeout=self.settings.inference_queue_timeout)
            self.status.detector = "ok"
            self.status.engines = len(engines)
        except Exception as exc:  # noqa: BLE001 - mediapipe import/runtime failure
            self.startup_error = f"detector: {exc}"
            self.status.detector = "failed"
            log.error("hand detector failed to initialise", exc_info=True)
            return

        log.info(
            "recognition service ready",
            extra={
                "modelId": entry.id,
                "modelVersion": entry.version,
                "classifierMode": classifier.mode,
                "engines": len(engines),
                "startupSeconds": round(time.perf_counter() - started, 2),
            },
        )

    def stop(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    @property
    def model(self) -> ModelEntry:
        if self._model is None:
            raise ModelUnavailable("No model is loaded.")
        return self._model

    @property
    def registry(self) -> ModelRegistry:
        if self._registry is None:
            raise ModelUnavailable("Model registry is unavailable.")
        return self._registry

    # -- recognition -------------------------------------------------------
    def _require_pool(self) -> EnginePool:
        if not self.status.healthy or self._pool is None:
            raise ModelUnavailable(
                "Recognition engine is not ready on this instance."
            )
        return self._pool

    def _run(
        self,
        rgb: np.ndarray,
        *,
        source: str,
        include_preview: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
    ) -> dict:
        pool = self._require_pool()
        engine = pool.acquire()
        if engine is None:
            raise InferenceBusy()
        try:
            result = engine.recognize(
                rgb,
                source=source,
                include_preview=include_preview,
                confidence_threshold=confidence_threshold,
                margin_threshold=margin_threshold,
            )
        except Exception as exc:  # noqa: BLE001 - any engine failure is a 500, not a crash
            log.exception("inference failed")
            raise InferenceFailed(internal=str(exc)) from exc
        finally:
            pool.release(engine)

        payload = result.as_public(self.model)
        if result.debug_preview_png is not None:
            import base64

            payload["debugPreview"] = (
                "data:image/png;base64," + base64.b64encode(result.debug_preview_png).decode("ascii")
            )
        log.info(
            "prediction",
            extra={
                "status": payload["status"],
                "label": (payload["gesture"] or {}).get("label"),
                "confidence": payload["confidence"],
                "source": source,
                "totalMs": payload["timing"]["total"],
            },
        )
        return payload

    def predict_bytes(
        self,
        data: bytes,
        *,
        source: str = "image",
        include_preview: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
    ) -> dict:
        limit = self.settings.max_frame_bytes if source == "frame" else self.settings.max_upload_bytes
        if len(data) > limit:
            raise PayloadTooLarge(limit)
        if not data:
            raise ImageDecodeError("Empty image payload.")
        rgb, _mime = decode_rgb(
            data,
            max_pixels=self.settings.max_image_pixels,
            allowed_mime=self.settings.allowed_mime_types,
        )
        return self._run(
            rgb,
            source=source,
            include_preview=include_preview,
            confidence_threshold=confidence_threshold,
            margin_threshold=margin_threshold,
        )

    def predict_base64(
        self,
        payload: str,
        *,
        source: str = "frame",
        include_preview: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
    ) -> dict:
        if not isinstance(payload, str) or not payload.strip():
            raise InvalidRequest("Field 'image' is required.")
        data = decode_base64_image(payload, max_chars=self.settings.max_base64_chars)
        limit = self.settings.max_frame_bytes if source == "frame" else self.settings.max_upload_bytes
        if len(data) > limit:
            raise PayloadTooLarge(limit)
        return self.predict_bytes(
            data,
            source=source,
            include_preview=include_preview,
            confidence_threshold=confidence_threshold,
            margin_threshold=margin_threshold,
        )

    # -- introspection -----------------------------------------------------
    def health(self) -> dict:
        meta = None
        if self._model is not None:
            meta = {
                "id": self._model.id,
                "version": self._model.version,
                "loaded": self.status.classifier == "ok",
            }
        status = "ok" if self.status.healthy else ("starting" if self._pool is None and not self.startup_error else "degraded")
        return {
            "status": status,
            "version": self.settings.version,
            "uptimeSeconds": round(time.time() - self.started_at, 1),
            "checks": {
                "registry": self.status.registry,
                "classifier": self.status.classifier,
                "detector": self.status.detector,
            },
            "model": meta,
            "engines": self.status.engines,
        }
