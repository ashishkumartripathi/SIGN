"""Service layer: owns the model registry, engine pool, landmark classifiers, and dataset store."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import Settings
from .dataset.store import DatasetStore
from .dataset.temporal_store import HumanTemporalDatasetStore
from .dataset.versioning import DatasetVersionManager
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
from .privacy_audit import SecurityAuditLog
from .vision.cnn import ClassifierUnavailable, CnnClassifier
from .vision.hand_detector import HandDetector, HandObservation
from .vision.imageops import decode_base64_image, decode_rgb
from .vision.landmark_classifier import LandmarkCoreClassifier, LandmarkMLClassifier
from .vision.landmark_features import LandmarkValidationError, extract_landmark_features
from .vision.pipeline import EnginePool, RecognitionEngine, crop_hand
from .vision.temporal_buffer import SessionBufferStore, TemporalBufferConfig
from .vision.temporal_classifier import TemporalFoundationRecognizer, TemporalRecognizer
from .vision.temporal_features import (
    TemporalFrameSample,
    TemporalSequenceError,
    extract_window_kinematics,
)
from .vocabulary import CORE_LANDMARK_MAP

log = get_logger(__name__)

SUPPORTED_ENGINES = ("landmark_core", "landmark_ml", "asl_cnn")


@dataclass(slots=True)
class ServiceStatus:
    registry: str = "unknown"
    classifier: str = "unknown"
    detector: str = "unknown"
    engines: int = 0

    @property
    def healthy(self) -> bool:
        return self.registry == "ok" and self.detector == "ok" and self.engines > 0


class RecognitionService:
    """Process-wide recognition service orchestrating landmark and CNN pipelines."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.status = ServiceStatus()
        self._pool: EnginePool | None = None
        self._registry: ModelRegistry | None = None
        self._model: ModelEntry | None = None
        self._cnn_entry: ModelEntry | None = None
        self._landmark_core = LandmarkCoreClassifier()
        self._landmark_ml: LandmarkMLClassifier | None = None
        self._active_ml_id: str | None = None
        self._temporal_buffers = SessionBufferStore(
            config=TemporalBufferConfig(window_size=20, min_frames=8)
        )
        self._temporal_recognizer: TemporalRecognizer = TemporalFoundationRecognizer(
            window_size=20, min_frames=8
        )
        self._dataset_store: DatasetStore | None = None
        self._temporal_dataset_store = HumanTemporalDatasetStore(settings)
        self._dataset_versions = DatasetVersionManager(
            settings.data_dir,
            self._temporal_dataset_store,
            self._temporal_dataset_store.consent,
        )
        self.audit_log = SecurityAuditLog(settings.data_dir)
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.startup_error: str | None = None

    def start(self) -> None:
        """Load registry -> CNN (for diagnostic availability) -> detector pool. Never raises."""
        started = time.perf_counter()
        try:
            registry = ModelRegistry(self.settings.model_dir).load()
            self._registry = registry
            self.status.registry = "ok"
            entry = (
                registry.get(self.settings.model_id)
                if self.settings.model_id
                else registry.active()
            )
            self._model = entry
            try:
                self._cnn_entry = registry.get("signary-cnn-v1")
            except RegistryError:
                self._cnn_entry = entry if entry.keras_path else None
        except (RegistryError, OSError) as exc:
            self.startup_error = f"registry: {exc}"
            self.status.registry = "failed"
            log.error("model registry failed to load", exc_info=True)
            return

        cnn_classifier: CnnClassifier | None = None
        if self._cnn_entry and self._cnn_entry.keras_path:
            try:
                cnn_classifier = CnnClassifier(
                    model_path=self._cnn_entry.keras_path,
                    labels=self._cnn_entry.labels,
                    prefer_tflite=self.settings.prefer_tflite,
                    tflite_path=self._cnn_entry.tflite_path,
                    backend=self.settings.inference_backend,
                )
                self.status.classifier = "ok"
            except ClassifierUnavailable as exc:
                self.status.classifier = "degraded"
                log.warning("cnn diagnostic classifier unavailable", extra={"reason": str(exc)})
        else:
            self.status.classifier = "ok"

        try:
            detectors = [
                HandDetector(
                    model_path=self.settings.hand_model_path,
                    detection_confidence=self.settings.hand_detection_confidence,
                    tracking_confidence=self.settings.hand_tracking_confidence,
                    max_hands=self.settings.max_hands,
                )
                for _ in range(self.settings.inference_workers)
            ]
            # Keep EnginePool compatibility when CNN is available; otherwise wrap detectors directly.
            if cnn_classifier is not None and self._cnn_entry is not None:
                engines = [
                    RecognitionEngine(
                        settings=self.settings,
                        model=self._cnn_entry,
                        detector=det,
                        classifier=cnn_classifier,
                    )
                    for det in detectors
                ]
            else:
                class _DummyCnn:
                    def predict_proba(self, _rgb: np.ndarray) -> np.ndarray:
                        raise ClassifierUnavailable("No CNN artefact loaded.")

                engines = [
                    RecognitionEngine(
                        settings=self.settings,
                        model=entry,
                        detector=det,
                        classifier=_DummyCnn(),  # type: ignore[arg-type]
                    )
                    for det in detectors
                ]

            self._pool = EnginePool(engines, timeout=self.settings.inference_queue_timeout)
            self._dataset_store = DatasetStore(self.settings, detectors[0])
            self.status.detector = "ok"
            self.status.engines = len(engines)
        except Exception as exc:  # noqa: BLE001
            self.startup_error = f"detector: {exc}"
            self.status.detector = "failed"
            log.error("hand detector failed to initialise", exc_info=True)
            return

        log.info(
            "recognition service ready",
            extra={
                "modelId": entry.id,
                "modelVersion": entry.version,
                "defaultEngine": self.settings.default_engine,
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
    def cnn_model(self) -> ModelEntry | None:
        return self._cnn_entry

    @property
    def registry(self) -> ModelRegistry:
        if self._registry is None:
            raise ModelUnavailable("Model registry is unavailable.")
        return self._registry

    @property
    def dataset_store(self) -> DatasetStore:
        if self._dataset_store is None:
            raise ModelUnavailable("Dataset store is unavailable until detector initializes.")
        return self._dataset_store

    @property
    def temporal_dataset_store(self) -> HumanTemporalDatasetStore:
        return self._temporal_dataset_store

    @property
    def dataset_versions(self) -> DatasetVersionManager:
        return self._dataset_versions

    def refresh_registry(self) -> None:
        with self._lock:
            if self._registry is not None:
                self._registry.load()
                self._model = self._registry.active()
            self._landmark_ml = None
            self._active_ml_id = None

    def _get_landmark_ml(self) -> LandmarkMLClassifier | None:
        if self._registry is None:
            return None
        entry = self._registry.active_for_family("landmark_ml")
        if entry is None or entry.artifact_path is None:
            return None
        if self._landmark_ml is None or self._active_ml_id != entry.id:
            self._landmark_ml = LandmarkMLClassifier(artifact_path=entry.artifact_path)
            self._active_ml_id = entry.id
        return self._landmark_ml

    def _require_pool(self) -> EnginePool:
        if not self.status.healthy or self._pool is None:
            raise ModelUnavailable("Recognition engine is not ready on this instance.")
        return self._pool

    def _run_landmark(
        self,
        engine_name: str,
        engine: RecognitionEngine,
        rgb: np.ndarray,
        *,
        source: str,
        include_preview: bool,
        confidence_threshold: float | None,
        margin_threshold: float | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        height, width = rgb.shape[:2]

        t0 = time.perf_counter()
        obs: HandObservation = engine.detector.detect(rgb)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        if not obs.present or obs.landmarks is None:
            total_ms = (time.perf_counter() - started) * 1000.0
            model_entry = self._registry.active_for_family(engine_name) if self._registry else self._model
            model_id = model_entry.id if model_entry else f"signary-{engine_name}"
            model_ver = model_entry.version if model_entry else "1.0.0"
            return {
                "status": "no_hand",
                "gesture": None,
                "confidence": 0.0,
                "margin": 0.0,
                "rejection": {"reason": "no_hand_detected", "confidenceAccepted": False},
                "alternatives": [],
                "hand": obs.as_public(width, height),
                "frame": {"width": width, "height": height},
                "timing": {"detect": round(detect_ms, 2), "classify": 0.0, "total": round(total_ms, 2)},
                "source": source,
                "model": {
                    "id": model_id,
                    "version": model_ver,
                    "engine": engine_name,
                    "engineType": (
                        "deterministic_geometric_rules"
                        if engine_name == "landmark_core"
                        else "sklearn_landmark_classifier"
                    ),
                    "usable": True,
                    "trained": engine_name != "landmark_core",
                    "calibrated": False,
                },
            }

        t1 = time.perf_counter()
        aspect_ratio = width / max(1, height)
        try:
            feats = extract_landmark_features(
                obs.landmarks,
                handedness=obs.handedness or "Right",
                aspect_ratio=aspect_ratio,
            )
        except LandmarkValidationError as exc:
            total_ms = (time.perf_counter() - started) * 1000.0
            return {
                "status": "unknown",
                "gesture": None,
                "confidence": 0.0,
                "margin": 0.0,
                "rejection": {"reason": str(exc), "confidenceAccepted": False},
                "alternatives": [],
                "hand": obs.as_public(width, height),
                "frame": {"width": width, "height": height},
                "timing": {"detect": round(detect_ms, 2), "classify": 0.0, "total": round(total_ms, 2)},
                "source": source,
                "model": {"id": f"signary-{engine_name}", "version": "1.0.0", "engine": engine_name, "usable": True},
            }

        if engine_name == "landmark_ml":
            ml_clf = self._get_landmark_ml()
            if ml_clf is None or not ml_clf.is_available:
                raise ModelUnavailable(
                    "No trained landmark_ml model is currently promoted in registry.json."
                )
            cls_out = ml_clf.predict(
                feats,
                min_confidence=confidence_threshold,
                min_margin=margin_threshold,
            )
            model_entry = self._registry.active_for_family("landmark_ml") if self._registry else None
        else:
            cls_out = self._landmark_core.predict(
                feats,
                min_confidence=confidence_threshold,
                min_margin=margin_threshold,
            )
            model_entry = self._registry.active_for_family("landmark_core") if self._registry else self._model

        classify_ms = (time.perf_counter() - t1) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0

        alternatives = []
        for c in cls_out.top_candidates:
            gid = c["gesture_id"]
            core_g = CORE_LANDMARK_MAP.get(gid)
            alternatives.append(
                {
                    "id": gid,
                    "label": core_g.label if core_g else gid,
                    "display": core_g.display if core_g else gid,
                    "kind": core_g.kind if core_g else "word",
                    "meaning": core_g.meaning if core_g else gid,
                    "confidence": round(float(c["probability"]), 4),
                }
            )

        if obs.too_small:
            status = "unknown"
            gesture_payload = None
            reason = "hand_too_small"
        elif cls_out.rejected or not cls_out.gesture_id:
            status = (
                "unknown"
                if cls_out.rejection_reason == "unsupported_or_low_confidence" and cls_out.confidence < 0.35
                else "uncertain"
            )
            gesture_payload = None
            reason = cls_out.rejection_reason or "low_confidence"
        else:
            status = "recognized"
            reason = None
            core_g = CORE_LANDMARK_MAP.get(cls_out.gesture_id)
            gesture_payload = {
                "id": cls_out.gesture_id,
                "label": core_g.label if core_g else cls_out.gesture_id,
                "display": core_g.display if core_g else cls_out.gesture_id,
                "kind": core_g.kind if core_g else "word",
                "meaning": core_g.meaning if core_g else cls_out.gesture_id,
                "limitations": (
                    core_g.limitations
                    if core_g
                    else "Locally trained landmark ML class."
                ),
            }

        payload: dict[str, Any] = {
            "status": status,
            "gesture": gesture_payload,
            "confidence": round(float(cls_out.confidence), 4),
            "margin": round(float(cls_out.margin), 4),
            "rejection": {"reason": reason, "confidenceAccepted": status == "recognized"},
            "alternatives": alternatives,
            "hand": obs.as_public(width, height),
            "frame": {"width": width, "height": height},
            "timing": {
                "detect": round(detect_ms, 2),
                "classify": round(classify_ms, 2),
                "total": round(total_ms, 2),
            },
            "source": source,
            "model": {
                "id": model_entry.id if model_entry else f"signary-{engine_name}",
                "version": model_entry.version if model_entry else "1.0.0",
                "engine": engine_name,
                "engineType": (
                    "deterministic_geometric_rules"
                    if engine_name == "landmark_core"
                    else "sklearn_landmark_classifier"
                ),
                "usable": True,
                "trained": engine_name != "landmark_core",
                "calibrated": False,
            },
        }
        if include_preview:
            import base64
            from .vision.imageops import encode_png

            crop = crop_hand(rgb, obs, padding=self.settings.crop_padding)
            payload["debugPreview"] = (
                "data:image/png;base64," + base64.b64encode(encode_png(crop)).decode("ascii")
            )
        return payload

    def _run(
        self,
        rgb: np.ndarray,
        *,
        source: str,
        include_preview: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
        engine_override: str | None = None,
    ) -> dict[str, Any]:
        selected_engine = engine_override or self.settings.default_engine
        if selected_engine not in SUPPORTED_ENGINES:
            raise InvalidRequest(
                f"Unsupported engine {selected_engine!r}. Choose from {SUPPORTED_ENGINES}."
            )

        pool = self._require_pool()
        engine = pool.acquire()
        if engine is None:
            raise InferenceBusy()
        try:
            if selected_engine in ("landmark_core", "landmark_ml"):
                payload = self._run_landmark(
                    selected_engine,
                    engine,
                    rgb,
                    source=source,
                    include_preview=include_preview,
                    confidence_threshold=confidence_threshold,
                    margin_threshold=margin_threshold,
                )
            else:
                if self._cnn_entry is None:
                    raise ModelUnavailable("CNN diagnostic model is not loaded.")
                result = engine.recognize(
                    rgb,
                    source=source,
                    include_preview=include_preview,
                    confidence_threshold=confidence_threshold,
                    margin_threshold=margin_threshold,
                )
                payload = result.as_public(self._cnn_entry)
                payload["model"]["engine"] = "asl_cnn"
                payload["model"]["engineType"] = self._cnn_entry.engine_type
                payload["model"]["usable"] = self._cnn_entry.usable
                payload["model"]["status"] = self._cnn_entry.status
                if not self._cnn_entry.usable:
                    payload["modelWarning"] = (
                        "signary-cnn-v1 failed external evaluation (3.85% top-1 accuracy, chance-level) and is marked unusable."
                    )
                if result.debug_preview_png is not None:
                    import base64

                    payload["debugPreview"] = (
                        "data:image/png;base64,"
                        + base64.b64encode(result.debug_preview_png).decode("ascii")
                    )
        except (ModelUnavailable, InvalidRequest):
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("inference failed")
            raise InferenceFailed(internal=str(exc)) from exc
        finally:
            pool.release(engine)

        log.info(
            "prediction",
            extra={
                "status": payload["status"],
                "engine": selected_engine,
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
        engine: str | None = None,
    ) -> dict[str, Any]:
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
            engine_override=engine,
        )

    def predict_base64(
        self,
        payload: str,
        *,
        source: str = "frame",
        include_preview: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
        engine: str | None = None,
    ) -> dict[str, Any]:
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
            engine=engine,
        )

    def predict_sequence(
        self,
        *,
        frames: list[tuple[str, float]] | None = None,
        session_id: str | None = None,
        single_frame: str | None = None,
        timestamp_ms: float | None = None,
        window_size: int | None = None,
        reset_buffer: bool = False,
        confidence_threshold: float | None = None,
        margin_threshold: float | None = None,
        engine_override: str | None = None,
    ) -> dict[str, Any]:
        """Run multi-hand detection and temporal window inference without altering static defaults."""
        if engine_override not in (None, "landmark_temporal"):
            raise InvalidRequest(
                f"Unsupported temporal engine {engine_override!r}. Expected 'landmark_temporal'."
            )
        if not frames and not (session_id and single_frame is not None and timestamp_ms is not None):
            raise InvalidRequest(
                "Provide either 'frames' (list of {image, timestampMs}) or 'sessionId' + 'frame' + 'timestampMs'."
            )

        pool = self._require_pool()
        engine = pool.acquire()
        if engine is None:
            raise InferenceBusy()

        started = time.perf_counter()
        detect_ms_total = 0.0
        try:
            def _detect_one(b64: str, ts_ms: float) -> TemporalFrameSample:
                nonlocal detect_ms_total
                raw_bytes = decode_base64_image(b64, max_chars=self.settings.max_base64_chars)
                if len(raw_bytes) > self.settings.max_frame_bytes:
                    raise PayloadTooLarge(self.settings.max_frame_bytes)
                rgb, _mime = decode_rgb(
                    raw_bytes,
                    max_pixels=self.settings.max_image_pixels,
                    allowed_mime=self.settings.allowed_mime_types,
                )
                h, w = rgb.shape[:2]
                t0 = time.perf_counter()
                obs = engine.detector.detect(rgb)
                detect_ms_total += (time.perf_counter() - t0) * 1000.0
                return TemporalFrameSample(
                    timestamp_ms=float(ts_ms),
                    frame_width=w,
                    frame_height=h,
                    hands=obs.hands,
                )

            if frames:
                window_samples = tuple(_detect_one(b64, ts) for b64, ts in frames)
            else:
                assert session_id is not None and single_frame is not None and timestamp_ms is not None
                if reset_buffer:
                    self._temporal_buffers.clear_session(session_id)
                sample = _detect_one(single_frame, timestamp_ms)
                window_samples = self._temporal_buffers.append(
                    session_id,
                    sample,
                    window_size=window_size,
                )
        finally:
            pool.release(engine)

        t_cls0 = time.perf_counter()
        try:
            kinematics = extract_window_kinematics(window_samples)
            out = self._temporal_recognizer.predict_sequence(
                kinematics,
                min_confidence=confidence_threshold,
                min_margin=margin_threshold,
            )
        except TemporalSequenceError as exc:
            raise InvalidRequest(str(exc)) from exc
        classify_ms = (time.perf_counter() - t_cls0) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0

        latest_sample = window_samples[-1]
        payload: dict[str, Any] = {
            "status": out.status,
            "gesture": (
                {
                    "id": out.gesture_id,
                    "label": out.gesture_id,
                    "display": out.gesture_id,
                    "kind": "word",
                    "meaning": out.gesture_id,
                }
                if out.gesture_id is not None and out.status == "recognized"
                else None
            ),
            "confidence": round(out.confidence, 4),
            "margin": round(out.margin, 4),
            "rejection": {"reason": out.rejection_reason, "confidenceAccepted": out.status == "recognized"},
            "alternatives": out.top_candidates,
            "windowStats": out.window_stats,
            "frame": {"width": latest_sample.frame_width, "height": latest_sample.frame_height},
            "timing": {
                "detect": round(detect_ms_total, 2),
                "classify": round(classify_ms, 2),
                "total": round(total_ms, 2),
            },
            "source": "sequence",
            "model": {
                "id": self._temporal_recognizer.engine_id,
                "version": self._temporal_recognizer.version,
                "engine": "landmark_temporal",
                "engineType": "temporal_sequence_classifier",
                "usable": self._temporal_recognizer.trained and self._temporal_recognizer.validated,
                "trained": self._temporal_recognizer.trained,
                "calibrated": False,
                "status": "validated" if self._temporal_recognizer.validated else "experimental_uncalibrated",
            },
        }
        if not self._temporal_recognizer.trained:
            payload["modelWarning"] = (
                "signary-temporal-foundation-v1 is an untrained temporal foundation scaffold; dynamic signs require consented human evaluation before enabling predictions."
            )
        return payload

    def clear_sequence_session(self, session_id: str) -> None:
        self._temporal_buffers.clear_session(session_id)

    def health(self) -> dict[str, Any]:
        meta = None
        if self._model is not None:
            meta = {
                "id": self._model.id,
                "version": self._model.version,
                "loaded": self.status.detector == "ok",
                "usable": self._model.usable,
                "engineType": self._model.engine_type,
            }
        status = (
            "ok"
            if self.status.healthy
            else ("starting" if self._pool is None and not self.startup_error else "degraded")
        )
        return {
            "status": status,
            "version": self.settings.version,
            "uptimeSeconds": round(time.time() - self.started_at, 1),
            "checks": {
                "registry": self.status.registry,
                "classifier": self.status.classifier,
                "detector": self.status.detector,
            },
            "defaultEngine": self.settings.default_engine,
            "model": meta,
            "engines": self.status.engines,
        }
