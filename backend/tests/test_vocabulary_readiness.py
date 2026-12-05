"""Diagnostic tests for the 19-sign vocabulary readiness and architecture gaps (Mission 04)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.vocabulary import (
    CORE_LANDMARK_MAP,
    REFERENCE_VOCABULARY_19,
    reference_vocabulary_summary,
)
from app.vision.hand_detector import HandDetector
from training.split_dataset import split_feature_records


def test_reference_19_vocabulary_audit_and_honest_verdicts():
    summary = reference_vocabulary_summary()
    assert summary["totalTargets"] == 19
    expected_ids = {
        "hello",
        "my_name_is",
        "thank_you",
        "yes",
        "no",
        "help",
        "i_love_you",
        "please",
        "sorry",
        "stop",
        "pain",
        "eat",
        "drink",
        "more",
        "bathroom",
        "how",
        "what",
        "where",
        "when",
    }
    assert {s.id for s in REFERENCE_VOCABULARY_19} == expected_ids

    # Only i_love_you is unambiguously statically represented without motion/orientation caveats
    assert summary["feasibleStaticUnambiguous"] == 1
    assert summary["staticWithOrientationCaveat"] == 1
    assert summary["unsupportedCurrentPipeline"] == 17

    # All 19 require signer verification until reference footage/definitions are confirmed
    assert all(s.requires_signer_verification for s in REFERENCE_VOCABULARY_19)

    # Confirm the shipped handshape-alias collision on STOP vs open_palm/HELLO and closed_fist->STOP
    assert CORE_LANDMARK_MAP["open_palm"].display == "HELLO"
    assert CORE_LANDMARK_MAP["closed_fist"].display == "STOP"


def test_gestures_endpoint_surfaces_reference_vocabulary_readiness(client):
    res = client.get("/api/v1/gestures?engine=landmark_core")
    assert res.status_code == 200
    body = res.json()
    assert body["counts"]["total"] == 12
    ref = body["referenceVocabulary19"]
    assert ref["totalTargets"] == 19
    assert ref["feasibleStaticUnambiguous"] == 1
    assert ref["unsupportedCurrentPipeline"] == 17


def test_hand_detector_counts_two_hands_but_discards_second_hand_coordinates():
    # Documented architectural limitation: HandDetector detects hand_count=2 yet emits only best_idx
    fake_lm_a = [SimpleNamespace(x=0.2 + i * 0.005, y=0.5, z=0.0) for i in range(21)]
    fake_lm_b = [SimpleNamespace(x=0.7 + i * 0.005, y=0.5, z=0.0) for i in range(21)]
    fake_results = SimpleNamespace(
        hand_landmarks=[fake_lm_a, fake_lm_b],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.98)],
            [SimpleNamespace(category_name="Right", score=0.81)],
        ],
    )
    det = object.__new__(HandDetector)
    det._swap = True
    obs = det._from_tasks(fake_results, np.zeros((120, 160, 3), dtype=np.uint8))

    assert obs.present is True
    assert obs.hand_count == 2
    assert obs.landmarks is not None and obs.landmarks.shape == (21, 3)


def test_split_feature_records_prevents_participant_leakage_across_sessions():
    records = []
    # 5 participants, each with 2 sessions, so session-only splitting could leak a subject across splits
    for subj in range(5):
        for sess in ("sess_a", "sess_b"):
            for cls in ("open_palm", "i_love_you"):
                records.append(
                    {
                        "sample_id": f"p{subj}_{sess}_{cls}",
                        "label": cls,
                        "subject_id": f"participant_{subj}",
                        "session_id": sess,
                        "feature_vector": [0.0] * 79,
                    }
                )
    splits = split_feature_records(records, seed=42, group_by="subject")
    assert splits["strategy"].startswith("subject_group")
    train_subjs = {r["subject_id"] for r in splits["train"]}
    val_subjs = {r["subject_id"] for r in splits["val"]}
    test_subjs = {r["subject_id"] for r in splits["test"]}

    assert train_subjs.isdisjoint(val_subjs)
    assert train_subjs.isdisjoint(test_subjs)
    assert val_subjs.isdisjoint(test_subjs)
