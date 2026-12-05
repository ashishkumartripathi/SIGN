"""Unified computer vision and gesture recognition engine for SignScribe."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from ..config import Settings
from ..dataset.registry import ModelRegistry
from .cnn_classifier import LegacyASLClassifier
from .hand_detector import HandDetector
from .landmark_classifier import LandmarkCoreClassifier, LandmarkMLClassifier
from .landmark_features import HAND_CONNECTIONS
from .vocabulary import (
    ASL_CNN_MAP,
    ASL_CNN_VOCABULARY,
    LANDMARK_CORE_MAP,
    LANDMARK_CORE_VOCABULARY,
)

SUPPORTED_MODES = ("landmark_core", "landmark_ml", "asl_cnn")


class RecognitionEngine:
    """Thread-safe orchestrator for hand detection, feature normalization, and classification."""

    def __init__(self, settings: Settings, registry: ModelRegistry | None = None) -> None:
        self.settings = settings
        self.registry = registry or ModelRegistry(settings)
        self._lock = threading.Lock()

        self.hand_detector = HandDetector(settings.mediapipe_task_path)
        self.landmark_core = LandmarkCoreClassifier(
            min_confidence=settings.landmark_min_confidence,
            min_margin=settings.landmark_min_margin,
        )
        self.asl_cnn = LegacyASLClassifier(
            model_path=settings.legacy_cnn_dir / "sign_language_model.h5",
            labels_path=settings.legacy_cnn_dir / "labels.json",
            min_confidence=settings.cnn_min_confidence,
            min_margin=settings.cnn_min_margin,
        )
        self._landmark_ml: LandmarkMLClassifier | None = None
        self._active_ml_version: str | None = None

    def _get_landmark_ml(self) -> LandmarkMLClassifier | None:
        active = self.registry.get_active_model("landmark_ml")
        if not active:
            return None
        version = active.get("version")
        if self._landmark_ml is None or self._active_ml_version != version:
            # Verify before unpickling: the artifact is a pickle, so loading a
            # substituted file would run attacker-supplied code.
            try:
                artifact_path = self.registry.verify_artifact(active)
            except ValueError as exc:
                raise RuntimeError(
                    f"Refusing to load model '{version}': artifact failed its integrity check."
                ) from exc
            manifest_path = (
                self.settings.models_dir / active["manifest_path"]
                if active.get("manifest_path")
                else None
            )
            self._landmark_ml = LandmarkMLClassifier(
                artifact_path=artifact_path,
                manifest_path=manifest_path,
                min_confidence=self.settings.landmark_min_confidence,
                min_margin=self.settings.landmark_min_margin,
            )
            self._active_ml_version = version
        return self._landmark_ml

    def refresh_registry(self) -> None:
        """Clear cached ML classifier so promoted/rolled-back versions load immediately."""
        with self._lock:
            self._landmark_ml = None
            self._active_ml_version = None

    def predict_rgb(
        self,
        rgb_image: np.ndarray,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end static gesture recognition on an RGB uint8 frame."""
        t0 = time.perf_counter()
        selected_mode = mode or self.settings.default_mode
        if selected_mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported recognition mode '{selected_mode}'. Choose from {SUPPORTED_MODES}."
            )

        with self._lock:
            detection = self.hand_detector.detect(rgb_image)

            if not detection.detected or detection.features is None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "status": "no_hand",
                    "mode": selected_mode,
                    "hand_detected": False,
                    "hand_count": detection.hand_count,
                    "handedness": None,
                    "edge_clipped": False,
                    "gesture_id": None,
                    "display_name": None,
                    "meaning": None,
                    "text_token": None,
                    "action": None,
                    "confidence": 0.0,
                    "margin": 0.0,
                    "rejection_reason": detection.reason or "no_hand_detected",
                    "top_candidates": [],
                    "landmarks": [],
                    "connections": [list(pair) for pair in HAND_CONNECTIONS],
                    "bbox": None,
                    "finger_states": {},
                    "model_version": self._model_version_for(selected_mode),
                    "latency_ms": latency_ms,
                }

            feats = detection.features
            landmarks_payload = [
                {"x": round(float(x), 4), "y": round(float(y), 4), "z": round(float(z), 4)}
                for x, y, z in feats.raw_landmarks
            ]
            bbox_payload = {
                "x_min": round(feats.bbox_norm[0], 4),
                "y_min": round(feats.bbox_norm[1], 4),
                "x_max": round(feats.bbox_norm[2], 4),
                "y_max": round(feats.bbox_norm[3], 4),
            }
            finger_states = feats.finger_state_summary()

            if selected_mode == "landmark_core":
                cls_out = self.landmark_core.predict(feats)
                vocab_map = LANDMARK_CORE_MAP
                mapped_from = None
            elif selected_mode == "landmark_ml":
                ml_clf = self._get_landmark_ml()
                if ml_clf is None or not ml_clf.is_available:
                    raise RuntimeError(
                        "No active trained 'landmark_ml' model is registered yet. Train and promote a model in Dataset Studio, or use 'landmark_core'."
                    )
                cls_out = ml_clf.predict(feats)
                vocab_map = LANDMARK_CORE_MAP
                mapped_from = None
            else:
                if detection.roi_rgb is None:
                    raise RuntimeError("Hand ROI extraction failed for CNN mode.")
                cnn_out = self.asl_cnn.predict_roi(detection.roi_rgb)
                cls_out = cnn_out
                vocab_map = ASL_CNN_MAP
                mapped_from = cnn_out.mapped_from_artifact

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if cls_out.rejected or not cls_out.gesture_id:
                status = (
                    "unsupported"
                    if cls_out.rejection_reason
                    in {"unsupported_or_low_confidence", "background_nothing_class"}
                    else "uncertain"
                )
                return {
                    "status": status,
                    "mode": selected_mode,
                    "hand_detected": True,
                    "hand_count": detection.hand_count,
                    "handedness": feats.handedness,
                    "edge_clipped": feats.edge_clipped,
                    "gesture_id": None,
                    "display_name": None,
                    "meaning": None,
                    "text_token": None,
                    "action": None,
                    "confidence": cls_out.confidence,
                    "margin": cls_out.margin,
                    "rejection_reason": cls_out.rejection_reason,
                    "top_candidates": cls_out.top_candidates,
                    "landmarks": landmarks_payload,
                    "connections": [list(pair) for pair in HAND_CONNECTIONS],
                    "bbox": bbox_payload,
                    "finger_states": finger_states,
                    "model_version": self._model_version_for(selected_mode),
                    "latency_ms": latency_ms,
                }

            defn = vocab_map.get(cls_out.gesture_id)
            display_name = defn.display_name if defn else cls_out.gesture_id
            meaning = defn.meaning if defn else cls_out.gesture_id
            text_token = defn.text_token if defn else cls_out.gesture_id
            action = defn.action if defn else "append_word"

            return {
                "status": "recognized",
                "mode": selected_mode,
                "hand_detected": True,
                "hand_count": detection.hand_count,
                "handedness": feats.handedness,
                "edge_clipped": feats.edge_clipped,
                "gesture_id": cls_out.gesture_id,
                "display_name": display_name,
                "meaning": meaning,
                "text_token": text_token,
                "action": action,
                "confidence": cls_out.confidence,
                "margin": cls_out.margin,
                "rejection_reason": None,
                "mapped_from_artifact": mapped_from,
                "top_candidates": cls_out.top_candidates,
                "landmarks": landmarks_payload,
                "connections": [list(pair) for pair in HAND_CONNECTIONS],
                "bbox": bbox_payload,
                "finger_states": finger_states,
                "model_version": self._model_version_for(selected_mode),
                "latency_ms": latency_ms,
            }

    def _model_version_for(self, mode: str) -> str:
        if mode == "landmark_core":
            return "landmark-core-v1.0.0"
        if mode == "landmark_ml":
            active = self.registry.get_active_model("landmark_ml")
            return active["version"] if active else "unregistered"
        return "legacy-asl-cnn-v1.0.0-audited"

    def get_vocabulary(self, mode: str | None = None) -> dict[str, Any]:
        if mode == "asl_cnn":
            items = [g.to_dict() for g in ASL_CNN_VOCABULARY]
        elif mode == "landmark_core":
            items = [g.to_dict() for g in LANDMARK_CORE_VOCABULARY]
        else:
            items = [g.to_dict() for g in LANDMARK_CORE_VOCABULARY] + [
                g.to_dict() for g in ASL_CNN_VOCABULARY
            ]
        return {"count": len(items), "gestures": items}

    def get_health(self) -> dict[str, Any]:
        ml_clf = self._get_landmark_ml()
        return {
            "status": "ok" if self.hand_detector.is_ready else "degraded",
            "hand_detector_ready": self.hand_detector.is_ready,
            "hand_detector_backend": self.hand_detector.backend_name,
            "hand_detector_error": self.hand_detector.load_error,
            "modes": {
                "landmark_core": {
                    "available": self.hand_detector.is_ready,
                    "version": self._model_version_for("landmark_core"),
                },
                "landmark_ml": {
                    "available": bool(ml_clf and ml_clf.is_available),
                    "version": self._model_version_for("landmark_ml"),
                },
                "asl_cnn": {
                    "available": (
                        self.settings.legacy_cnn_dir / "sign_language_model.h5"
                    ).exists(),
                    "version": self._model_version_for("asl_cnn"),
                },
            },
        }
