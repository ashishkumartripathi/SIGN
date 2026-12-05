from __future__ import annotations

import numpy as np
import pytest

from app.vocabulary import build_mapping
from app.vision.rejection import (
    STATUS_NO_HAND,
    STATUS_RECOGNIZED,
    STATUS_REST,
    STATUS_UNCERTAIN,
    STATUS_UNKNOWN,
    decide,
    merge_aliases,
)

#: The 30-class layout of the inherited artefact, including the duplicated A
#: augmentation directory and the three control classes.
CLASSES = ("A", "A_aug") + tuple("BCDEFGHIJKLMNOPQRSTUVWXYZ") + ("del", "nothing", "space")
MAPPING = build_mapping(CLASSES)

POLICY = dict(
    confidence_threshold=0.55,
    margin_threshold=0.20,
    unknown_floor=0.33,
)


def probs_for(**overrides: float) -> np.ndarray:
    """Uniform background with named raw classes set explicitly."""
    base = np.full(len(CLASSES), 0.001, dtype=np.float64)
    for label, value in overrides.items():
        base[CLASSES.index(label)] = value
    return base / base.sum()


def test_duplicate_a_probabilities_are_summed():
    probs = probs_for(A=0.2, A_aug=0.25)
    candidates = merge_aliases(probs, CLASSES, MAPPING)
    letter_a = next(c for c in candidates if c.gesture.label == "A")
    # Sum, not max: both units belong to the same letter. The two contributions are
    # 0.2 and 0.25 out of a total mass of 0.30 (background) + 0.45.
    assert letter_a.probability == pytest.approx(0.45 / 0.478, abs=1e-6)
    assert set(letter_a.raw_labels) == {"A", "A_aug"}


def test_candidates_are_ranked_descending():
    candidates = merge_aliases(probs_for(B=0.5, C=0.3), CLASSES, MAPPING)
    values = [c.probability for c in candidates]
    assert values == sorted(values, reverse=True)
    assert candidates[0].gesture.label == "B"


def test_no_hand_short_circuits_before_any_class():
    decision = decide(merge_aliases(probs_for(A=0.99), CLASSES, MAPPING), hand_present=False, hand_too_small=False, **POLICY)
    assert decision.status == STATUS_NO_HAND
    assert decision.gesture is None
    assert decision.candidates == []


def test_confident_clear_winner_is_accepted():
    decision = decide(merge_aliases(probs_for(K=0.9), CLASSES, MAPPING), hand_present=True, hand_too_small=False, **POLICY)
    assert decision.status == STATUS_RECOGNIZED
    assert decision.gesture is not None and decision.gesture.label == "K"


def test_flat_distribution_is_unknown_not_confident():
    # 30 near-equal classes: argmax would still name a winner.
    decision = decide(merge_aliases(np.full(len(CLASSES), 1 / len(CLASSES)), CLASSES, MAPPING), hand_present=True, hand_too_small=False, **POLICY)
    assert decision.status == STATUS_UNKNOWN
    assert decision.reason == "low_confidence"
    assert decision.gesture is None


def test_close_runner_up_is_uncertain_even_with_high_confidence():
    # 0.45 vs 0.42: both below the absolute gate, so this trips confidence first.
    decision = decide(merge_aliases(probs_for(A=0.45, B=0.42), CLASSES, MAPPING), hand_present=True, hand_too_small=False, **POLICY)
    assert decision.status == STATUS_UNCERTAIN
    assert decision.reason == "low_confidence"


def test_margin_gate_rejects_ambiguous_pair():
    policy = dict(confidence_threshold=0.30, margin_threshold=0.20, unknown_floor=0.10)
    decision = decide(merge_aliases(probs_for(A=0.42, B=0.38), CLASSES, MAPPING), hand_present=True, hand_too_small=False, **policy)
    assert decision.status == STATUS_UNCERTAIN
    assert decision.reason == "low_margin"


def test_tiny_hand_is_refused_regardless_of_confidence():
    decision = decide(merge_aliases(probs_for(A=0.99), CLASSES, MAPPING), hand_present=True, hand_too_small=True, **POLICY)
    assert decision.status == STATUS_UNKNOWN
    assert decision.reason == "hand_too_small"


def test_rest_class_is_reported_as_rest_when_decisive():
    decision = decide(merge_aliases(probs_for(nothing=0.85), CLASSES, MAPPING), hand_present=True, hand_too_small=False, **POLICY)
    assert decision.status == STATUS_REST
    assert decision.gesture is not None and decision.gesture.kind == "rest"


def test_ambiguous_rest_is_not_accepted():
    decision = decide(merge_aliases(probs_for(nothing=0.36, A=0.30), CLASSES, MAPPING), hand_present=True, hand_too_small=False, **POLICY)
    assert decision.status == STATUS_UNCERTAIN
    assert decision.reason == "rest_ambiguous"


def test_margin_is_top1_minus_top2():
    candidates = merge_aliases(probs_for(A=0.60, B=0.20), CLASSES, MAPPING)
    decision = decide(candidates, hand_present=True, hand_too_small=False, **POLICY)
    expected = candidates[0].probability - candidates[1].probability
    assert decision.margin == pytest.approx(expected)

