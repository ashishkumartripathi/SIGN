"""Audited wrapper for the upstream Keras ASL alphabet CNN (sign_language_model.h5)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .vocabulary import ASL_CNN_MAP

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass(frozen=True)
class CNNClassificationOutput:
    """Output from the audited legacy ASL CNN classifier."""

    gesture_id: str | None
    raw_label: str
    mapped_from_artifact: str | None
    confidence: float
    margin: float
    top_candidates: list[dict[str, Any]]
    rejected: bool
    rejection_reason: str | None = None


class LegacyASLClassifier:
    """Wraps upstream sign_language_model.h5 with label cleanup and uncertainty gating."""

    IMG_SIZE = 64

    def __init__(
        self,
        model_path: Path,
        labels_path: Path,
        min_confidence: float = 0.60,
        min_margin: float = 0.18,
    ) -> None:
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self._model: Any = None
        self._labels: dict[int, str] = {}
        self._load_error: str | None = None

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._load_error is not None:
            return
        if not self.model_path.exists():
            self._load_error = f"CNN model not found at {self.model_path}"
            return
        if not self.labels_path.exists():
            self._load_error = f"CNN labels not found at {self.labels_path}"
            return

        try:
            with open(self.labels_path, "r", encoding="utf-8") as f:
                raw_map = json.load(f)
            self._labels = {int(k): str(v) for k, v in raw_map.items()}

            import tensorflow as tf

            self._model = tf.keras.models.load_model(str(self.model_path), compile=False)
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"

    def preprocess_rgb(self, rgb_image: np.ndarray) -> np.ndarray:
        """Resize an RGB hand-ROI crop to 64x64 and scale pixels to [0, 1]."""
        pil_img = Image.fromarray(rgb_image.astype(np.uint8)).convert("RGB")
        resized = pil_img.resize((self.IMG_SIZE, self.IMG_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict_roi(self, roi_rgb: np.ndarray) -> CNNClassificationOutput:
        """Classify a hand-cropped RGB image with audited A_aug folding and rejection gates."""
        self._ensure_loaded()
        if self._model is None:
            raise RuntimeError(self._load_error or "Legacy CNN model failed to load.")

        batch = self.preprocess_rgb(roi_rgb)
        preds = np.asarray(self._model(batch, training=False).numpy()[0], dtype=np.float64)

        # Normalize only if output is logits rather than probabilities
        if not np.all((preds >= 0.0) & (preds <= 1.0)) or not np.isclose(
            float(np.sum(preds)), 1.0, atol=1e-3
        ):
            exp_p = np.exp(preds - np.max(preds))
            preds = exp_p / np.sum(exp_p)

        # Merge upstream 'A_aug' training artifact cleanly into 'A'
        aggregated: dict[str, float] = {}
        raw_winner_idx = int(np.argmax(preds))
        raw_winner_label = self._labels.get(raw_winner_idx, str(raw_winner_idx))

        for idx, prob in enumerate(preds):
            lbl = self._labels.get(idx, str(idx))
            canonical = "A" if lbl == "A_aug" else lbl
            aggregated[canonical] = aggregated.get(canonical, 0.0) + float(prob)

        ordered = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_prob = ordered[0]
        second_prob = ordered[1][1] if len(ordered) > 1 else 0.0
        margin = float(top_prob - second_prob)

        candidates = []
        for lbl, prob in ordered[:4]:
            defn = ASL_CNN_MAP.get(lbl)
            candidates.append(
                {
                    "gesture_id": lbl,
                    "display_name": defn.display_name if defn else lbl,
                    "meaning": defn.meaning if defn else lbl,
                    "probability": round(float(prob), 4),
                }
            )

        mapped_from = "A_aug" if raw_winner_label == "A_aug" else None

        if top_label == "nothing":
            return CNNClassificationOutput(
                gesture_id=None,
                raw_label=raw_winner_label,
                mapped_from_artifact=mapped_from,
                confidence=round(top_prob, 4),
                margin=round(margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="background_nothing_class",
            )

        if top_prob < self.min_confidence:
            return CNNClassificationOutput(
                gesture_id=None,
                raw_label=raw_winner_label,
                mapped_from_artifact=mapped_from,
                confidence=round(top_prob, 4),
                margin=round(margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="low_confidence",
            )

        if margin < self.min_margin:
            return CNNClassificationOutput(
                gesture_id=None,
                raw_label=raw_winner_label,
                mapped_from_artifact=mapped_from,
                confidence=round(top_prob, 4),
                margin=round(margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="ambiguous_margin",
            )

        return CNNClassificationOutput(
            gesture_id=top_label,
            raw_label=raw_winner_label,
            mapped_from_artifact=mapped_from,
            confidence=round(top_prob, 4),
            margin=round(margin, 4),
            top_candidates=candidates,
            rejected=False,
        )
