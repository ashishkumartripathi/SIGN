"""Rejection policy: deciding when the model is *not* allowed to answer.

A softmax always produces a winner, so an unguarded ``argmax`` will label a coffee
mug, an empty room or an unsupported gesture with full confidence. This module is
the gate between "the model produced scores" and "the product claims a gesture".

Two independent signals are used, because either alone fails in a different way:

* **Absolute confidence** (top-1 probability) catches inputs far from every class.
* **Margin** (top-1 minus top-2) catches inputs that sit *between* two classes —
  the common failure for handshapes that differ by one finger. These can be
  confident in absolute terms while being a coin flip between two neighbours.

Neither is a calibrated probability of correctness, so thresholds are selected on
validation data (``backend/training/calibrate.py``) and are configurable.

Status vocabulary returned to clients:

``no_hand`` / ``rest`` / ``unknown`` / ``uncertain`` / ``recognized``
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..vocabulary import VOCABULARY, Gesture

STATUS_NO_HAND = "no_hand"
STATUS_REST = "rest"
STATUS_UNKNOWN = "unknown"
STATUS_UNCERTAIN = "uncertain"
STATUS_RECOGNIZED = "recognized"


@dataclass(slots=True)
class Candidate:
    gesture: Gesture
    probability: float
    raw_labels: tuple[str, ...] = field(default_factory=tuple)

    def as_public(self) -> dict:
        return {
            "id": self.gesture.id,
            "label": self.gesture.label,
            "display": self.gesture.display,
            "kind": self.gesture.kind,
            "meaning": self.gesture.meaning,
            "confidence": round(self.probability, 4),
        }


@dataclass(slots=True)
class Decision:
    status: str
    gesture: Gesture | None
    candidates: list[Candidate]
    reason: str | None = None

    @property
    def confidence(self) -> float:
        return self.candidates[0].probability if self.candidates else 0.0

    @property
    def margin(self) -> float:
        if len(self.candidates) < 2:
            return 1.0
        return self.candidates[0].probability - self.candidates[1].probability


def merge_aliases(
    probs: np.ndarray,
    labels: tuple[str, ...],
    mapping: dict[str, str],
) -> list[Candidate]:
    """Fold raw-class probabilities onto semantic gestures, then rank them.

    ``mapping`` comes from the loaded model entry, so a model that emits
    ``A``/``A_aug`` sums both units into one letter, and a model with only
    ``A..Z`` simply never produces ``space``/``del``.
    """
    if probs.shape[0] != len(labels):
        raise ValueError(f"expected {len(labels)} scores, received {probs.shape[0]}")

    totals: dict[str, float] = {}
    raws: dict[str, list[str]] = {}
    for label, value in zip(labels, probs, strict=True):
        gesture_id = mapping.get(label)
        if gesture_id is None:
            continue
        totals[gesture_id] = totals.get(gesture_id, 0.0) + float(value)
        raws.setdefault(gesture_id, []).append(label)

    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    return [
        Candidate(gesture=VOCABULARY[gid], probability=prob, raw_labels=tuple(raws[gid]))
        for gid, prob in ranked
    ]


def decide(
    candidates: list[Candidate],
    *,
    hand_present: bool,
    hand_too_small: bool,
    confidence_threshold: float,
    margin_threshold: float,
    unknown_floor: float,
) -> Decision:
    """Apply the rejection policy to ranked candidates."""
    if not hand_present:
        return Decision(status=STATUS_NO_HAND, gesture=None, candidates=[], reason="no_hand_detected")
    if not candidates:
        return Decision(status=STATUS_UNKNOWN, gesture=None, candidates=[], reason="no_candidates")
    if hand_too_small:
        # Below ~40px the crop cannot carry finger-level detail; refusing is more
        # honest than a confident guess from an unusable crop.
        return Decision(
            status=STATUS_UNKNOWN,
            gesture=None,
            candidates=candidates[:5],
            reason="hand_too_small",
        )

    top = candidates[0]
    top_p = top.probability
    second_p = candidates[1].probability if len(candidates) > 1 else 0.0
    margin = top_p - second_p

    # The explicit rest class is a real observation, not a rejection: a hand is in
    # frame but not signing. Only trust it when it is decisive.
    if top.gesture.kind == "rest":
        if top_p >= confidence_threshold and margin >= margin_threshold:
            return Decision(status=STATUS_REST, gesture=top.gesture, candidates=candidates[:5])
        return Decision(
            status=STATUS_UNCERTAIN,
            gesture=None,
            candidates=candidates[:5],
            reason="rest_ambiguous",
        )

    if top_p < unknown_floor:
        return Decision(
            status=STATUS_UNKNOWN, gesture=None, candidates=candidates[:5], reason="low_confidence"
        )
    if top_p < confidence_threshold:
        return Decision(
            status=STATUS_UNCERTAIN, gesture=None, candidates=candidates[:5], reason="low_confidence"
        )
    if margin < margin_threshold:
        return Decision(
            status=STATUS_UNCERTAIN, gesture=None, candidates=candidates[:5], reason="low_margin"
        )
    return Decision(status=STATUS_RECOGNIZED, gesture=top.gesture, candidates=candidates[:5])
