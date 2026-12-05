"""Landmark-based static gesture classifiers (calibrated geometric + trained sklearn ML)."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .landmark_features import NormalizedHandFeatures
from ..vocabulary import CORE_LANDMARK_MAP


@dataclass(frozen=True)
class ClassificationOutput:
    """Unified classification score output prior to or after rejection gating."""

    gesture_id: str | None
    confidence: float
    margin: float
    top_candidates: list[dict[str, Any]]
    rejected: bool
    rejection_reason: str | None = None


def _ext_match(val: float, target_extended: bool) -> float:
    """Smooth membership score in [0, 1] for whether a finger matches extended/curled target."""
    if target_extended:
        return float(max(0.0, min(1.0, (val - 0.32) / 0.42)))
    return float(max(0.0, min(1.0, (0.68 - val) / 0.42)))


def _range_score(val: float, low: float, high: float) -> float:
    """Triangular/plateau score: 1.0 inside [low, high], tapering smoothly outside."""
    if low <= val <= high:
        return 1.0
    span = max(0.15, (high - low) * 0.5)
    if val < low:
        return float(max(0.0, 1.0 - (low - val) / span))
    return float(max(0.0, 1.0 - (val - high) / span))


def _conjunctive(terms: list[float]) -> float:
    """Blend mean and minimum term scores so a single mismatched finger penalizes the class."""
    arr = np.asarray(terms, dtype=np.float64)
    return float(0.55 * np.mean(arr) + 0.45 * np.min(arr))


class LandmarkCoreClassifier:
    """Orientation- and scale-invariant anatomical geometry classifier for 12 core gestures."""

    def __init__(self, min_confidence: float = 0.62, min_margin: float = 0.14) -> None:
        self.min_confidence = min_confidence
        self.min_margin = min_margin

    def predict(
        self,
        features: NormalizedHandFeatures,
        *,
        min_confidence: float | None = None,
        min_margin: float | None = None,
    ) -> ClassificationOutput:
        conf_gate = self.min_confidence if min_confidence is None else min_confidence
        margin_gate = self.min_margin if min_margin is None else min_margin
        ext = features.finger_extension
        t, i, m, r, p = (
            ext["thumb"],
            ext["index"],
            ext["middle"],
            ext["ring"],
            ext["pinky"],
        )

        # Evaluate anatomical match scores in [0, 1] for each documented gesture
        raw_scores: dict[str, float] = {}

        # 1. Open Palm: all 5 extended + fingers naturally separated (avoid stiff flat-palm confusion with four_fingers)
        spread_ok = _range_score(features.finger_spread_ratio, 0.18, 1.25)
        raw_scores["open_palm"] = _conjunctive(
            [_ext_match(t, True), _ext_match(i, True), _ext_match(m, True), _ext_match(r, True), _ext_match(p, True), spread_ok]
        )

        # 2. Closed Fist: all 4 fingers curled + thumb tucked (even if tilted along index finger)
        thumb_tucked = _range_score(t, 0.0, 0.55)
        thumb_not_extended_vertical = (
            1.0 if t < 0.45 else _range_score(abs(features.thumb_vertical_score), 0.0, 0.62)
        )
        raw_scores["closed_fist"] = _conjunctive(
            [thumb_tucked, thumb_not_extended_vertical, _ext_match(i, False), _ext_match(m, False), _ext_match(r, False), _ext_match(p, False)]
        )

        # 3. Thumbs Up: thumb extended & pointing upward (+Y polarity), 4 fingers curled
        up_score = float(max(0.0, min(1.0, (features.thumb_vertical_score - 0.35) / 0.45)))
        raw_scores["thumbs_up"] = _conjunctive(
            [_ext_match(t, True), up_score, _ext_match(i, False), _ext_match(m, False), _ext_match(r, False), _ext_match(p, False)]
        )

        # 4. Thumbs Down: thumb extended & pointing downward (-Y polarity), 4 fingers curled
        down_score = float(max(0.0, min(1.0, (-features.thumb_vertical_score - 0.35) / 0.45)))
        raw_scores["thumbs_down"] = _conjunctive(
            [_ext_match(t, True), down_score, _ext_match(i, False), _ext_match(m, False), _ext_match(r, False), _ext_match(p, False)]
        )

        # 5. OK Sign: thumb-index pinch loop (index curved, not straight-extended) + middle/ring/pinky extended
        pinch_ok = float(max(0.0, min(1.0, (0.46 - features.thumb_index_pinch_ratio) / 0.26)))
        index_looped = _range_score(i, 0.0, 0.72)
        raw_scores["ok_sign"] = _conjunctive(
            [pinch_ok, index_looped, _ext_match(m, True), _ext_match(r, True), _ext_match(p, True)]
        )

        # 6. Peace / Two: index & middle extended & separated; thumb, ring, pinky curled
        v_sep = float(max(0.0, min(1.0, (features.index_middle_sep_ratio - 0.18) / 0.24)))
        raw_scores["peace_sign"] = _conjunctive(
            [_ext_match(t, False), _ext_match(i, True), _ext_match(m, True), _ext_match(r, False), _ext_match(p, False), v_sep]
        )

        # 7. Pointing Index: index extended; thumb, middle, ring, pinky curled
        raw_scores["pointing_index"] = _conjunctive(
            [_ext_match(t, False), _ext_match(i, True), _ext_match(m, False), _ext_match(r, False), _ext_match(p, False)]
        )

        # 8. Three Fingers: index, middle, ring extended; thumb & pinky curled
        raw_scores["three_fingers"] = _conjunctive(
            [_ext_match(t, False), _ext_match(i, True), _ext_match(m, True), _ext_match(r, True), _ext_match(p, False)]
        )

        # 9. Four Fingers: index, middle, ring, pinky extended; thumb clearly tucked
        four_thumb_tucked = _range_score(t, 0.0, 0.52)
        raw_scores["four_fingers"] = _conjunctive(
            [four_thumb_tucked, _ext_match(i, True), _ext_match(m, True), _ext_match(r, True), _ext_match(p, True)]
        )

        # 10. I Love You (ILY): thumb, index, pinky extended; middle & ring curled
        raw_scores["i_love_you"] = _conjunctive(
            [_ext_match(t, True), _ext_match(i, True), _ext_match(m, False), _ext_match(r, False), _ext_match(p, True)]
        )

        # 11. Call / Shaka: thumb & pinky extended; index, middle, ring curled
        raw_scores["call_me"] = _conjunctive(
            [_ext_match(t, True), _ext_match(i, False), _ext_match(m, False), _ext_match(r, False), _ext_match(p, True)]
        )

        # 12. L Shape (Space): thumb & index extended & separated (not pinched); middle, ring, pinky curled
        l_open = float(max(0.0, min(1.0, (features.thumb_index_pinch_ratio - 0.55) / 0.40)))
        raw_scores["l_sign"] = _conjunctive(
            [_ext_match(t, True), _ext_match(i, True), l_open, _ext_match(m, False), _ext_match(r, False), _ext_match(p, False)]
        )

        # Convert anatomical match scores into calibrated softmax-like distribution with explicit OOD residual
        ordered = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_id, top_raw = ordered[0]
        second_raw = ordered[1][1]
        margin = float(top_raw - second_raw)

        # Sharpened temperature softmax over conjunctive scores + explicit OOD anchor at 0.55
        logits = np.array([s for _, s in ordered] + [0.55], dtype=np.float64) * 10.0
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        calibrated_top_prob = float(probs[0])
        calibrated_second_prob = float(probs[1])
        calibrated_margin = float(calibrated_top_prob - calibrated_second_prob)

        candidates = [
            {
                "gesture_id": gid,
                "display_name": CORE_LANDMARK_MAP[gid].label,
                "meaning": CORE_LANDMARK_MAP[gid].meaning,
                "score": round(float(score), 4),
                "probability": round(float(probs[idx]), 4),
            }
            for idx, (gid, score) in enumerate(ordered[:4])
        ]

        # Reject if anatomical match itself is weak, confidence is low, or top-2 margin is ambiguous
        if top_raw < 0.72 or calibrated_top_prob < conf_gate:
            return ClassificationOutput(
                gesture_id=None,
                confidence=round(float(min(top_raw, calibrated_top_prob)), 4),
                margin=round(margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="unsupported_or_low_confidence",
            )

        if margin < 0.08 or calibrated_margin < margin_gate:
            return ClassificationOutput(
                gesture_id=None,
                confidence=round(calibrated_top_prob, 4),
                margin=round(calibrated_margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="ambiguous_margin",
            )

        return ClassificationOutput(
            gesture_id=top_id,
            confidence=round(calibrated_top_prob, 4),
            margin=round(calibrated_margin, 4),
            top_candidates=candidates,
            rejected=False,
        )


class LandmarkMLClassifier:
    """Scikit-learn classifier operating on 79-dim normalized landmark feature vectors."""

    def __init__(
        self,
        artifact_path: Path,
        manifest_path: Path | None = None,
        min_confidence: float = 0.62,
        min_margin: float = 0.14,
    ) -> None:
        self.artifact_path = Path(artifact_path)
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self._pipeline: Any = None
        self._classes: list[str] = []
        self._manifest: dict[str, Any] = {}
        self._load_error: str | None = None

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return self._pipeline is not None

    @property
    def manifest(self) -> dict[str, Any]:
        self._ensure_loaded()
        return dict(self._manifest)

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None or self._load_error is not None:
            return
        if not self.artifact_path.exists():
            self._load_error = f"Landmark ML model not found at {self.artifact_path}"
            return
        try:
            with open(self.artifact_path, "rb") as f:
                payload = pickle.load(f)
            self._pipeline = payload["pipeline"]
            self._classes = list(payload["classes"])
            if self.manifest_path and self.manifest_path.exists():
                with open(self.manifest_path, "r", encoding="utf-8") as mf:
                    self._manifest = json.load(mf)
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"

    def predict(
        self,
        features: NormalizedHandFeatures,
        *,
        min_confidence: float | None = None,
        min_margin: float | None = None,
    ) -> ClassificationOutput:
        conf_gate = self.min_confidence if min_confidence is None else min_confidence
        margin_gate = self.min_margin if min_margin is None else min_margin
        self._ensure_loaded()
        if self._pipeline is None:
            raise RuntimeError(self._load_error or "Landmark ML model not loaded.")

        vec = features.feature_vector.reshape(1, -1)
        probs = np.asarray(self._pipeline.predict_proba(vec)[0], dtype=np.float64)
        order = np.argsort(probs)[::-1]

        top_idx = int(order[0])
        top_prob = float(probs[top_idx])
        second_prob = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = float(top_prob - second_prob)

        candidates = [
            {
                "gesture_id": self._classes[int(idx)],
                "display_name": (
                    CORE_LANDMARK_MAP[self._classes[int(idx)]].label
                    if self._classes[int(idx)] in CORE_LANDMARK_MAP
                    else self._classes[int(idx)]
                ),
                "meaning": (
                    CORE_LANDMARK_MAP[self._classes[int(idx)]].meaning
                    if self._classes[int(idx)] in CORE_LANDMARK_MAP
                    else self._classes[int(idx)]
                ),
                "probability": round(float(probs[int(idx)]), 4),
            }
            for idx in order[:4]
        ]

        if top_prob < conf_gate:
            return ClassificationOutput(
                gesture_id=None,
                confidence=round(top_prob, 4),
                margin=round(margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="low_confidence",
            )
        if len(order) > 1 and margin < margin_gate:
            return ClassificationOutput(
                gesture_id=None,
                confidence=round(top_prob, 4),
                margin=round(margin, 4),
                top_candidates=candidates,
                rejected=True,
                rejection_reason="ambiguous_margin",
            )

        return ClassificationOutput(
            gesture_id=self._classes[top_idx],
            confidence=round(top_prob, 4),
            margin=round(margin, 4),
            top_candidates=candidates,
            rejected=False,
        )
