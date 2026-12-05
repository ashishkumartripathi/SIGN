"""Tests for consent-gated dataset storage, leakage-resistant splitting, training, and model registry."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from backend.app.dataset.registry import ModelRegistry
from backend.app.dataset.store import DatasetError, DatasetStore
from backend.app.vision.hand_detector import HandDetectionResult, HandDetector
from backend.app.vision.image_io import decode_and_validate_image_bytes
from backend.app.vision.landmark_features import extract_landmark_features
from backend.tests.conftest import encode_png_bytes, make_hand_landmarks
from backend.training.split_dataset import split_feature_records
from backend.training.train_landmark import train_landmark_model


class _StubHandDetector(HandDetector):
    """Deterministic stub detector returning valid landmarks for synthetic test images."""

    def __init__(self) -> None:
        super().__init__(Path("unused.task"))
        self.next_pts = make_hand_landmarks(
            {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}
        )

    def detect(self, rgb_image: np.ndarray) -> HandDetectionResult:
        feats = extract_landmark_features(self.next_pts, handedness="Right")
        return HandDetectionResult(
            detected=True,
            hand_count=1,
            features=feats,
            roi_rgb=rgb_image[:128, :128],
        )


def test_dataset_consent_traversal_and_duplicate_checks(temp_settings):
    stub = _StubHandDetector()
    store = DatasetStore(temp_settings, stub)
    img = decode_and_validate_image_bytes(encode_png_bytes(128, 128), max_bytes=1024 * 1024)

    with pytest.raises(DatasetError) as exc_consent:
        store.add_sample("custom_ds", "open_palm", img, consent_granted=False)
    assert exc_consent.value.code == "consent_required"

    with pytest.raises(DatasetError) as exc_path:
        store.add_sample("../escape", "open_palm", img, consent_granted=True)
    assert exc_path.value.code == "invalid_identifier"

    saved = store.add_sample("custom_ds", "open_palm", img, consent_granted=True)
    assert saved["label"] == "open_palm"

    with pytest.raises(DatasetError) as exc_dup:
        store.add_sample("custom_ds", "open_palm", img, consent_granted=True)
    assert exc_dup.value.code == "duplicate_image"


def test_group_split_prevents_subject_session_leakage():
    records = []
    for subj_idx in range(4):
        for cls in ("open_palm", "closed_fist"):
            for s in range(3):
                records.append(
                    {
                        "sample_id": f"{subj_idx}_{cls}_{s}",
                        "label": cls,
                        "subject_id": f"user_{subj_idx}",
                        "session_id": "s1",
                        "feature_vector": [0.0] * 79,
                    }
                )
    splits = split_feature_records(records, seed=42)
    train_groups = {f"{r['subject_id']}::{r['session_id']}" for r in splits["train"]}
    val_groups = {f"{r['subject_id']}::{r['session_id']}" for r in splits["val"]}
    test_groups = {f"{r['subject_id']}::{r['session_id']}" for r in splits["test"]}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_landmark_training_evaluation_registry_promotion_and_rollback(temp_settings):
    stub = _StubHandDetector()
    store = DatasetStore(temp_settings, stub)
    registry = ModelRegistry(temp_settings)

    rng = np.random.default_rng(7)
    specs = [
        ("open_palm", {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}),
        ("closed_fist", {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}),
        ("peace_sign", {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}),
    ]

    for subj_idx in range(4):
        for label, ext in specs:
            for k in range(3):
                pts = make_hand_landmarks(
                    ext,
                    angle_deg=float(rng.uniform(-12, 12)),
                    scale=float(rng.uniform(0.85, 1.15)),
                )
                stub.next_pts = pts
                color = (
                    int(20 + subj_idx * 30 + k * 7),
                    int(40 + len(label) * 10 + k * 5),
                    int(90 + subj_idx * 15 + k * 11),
                )
                img = decode_and_validate_image_bytes(
                    encode_png_bytes(128, 128, color), max_bytes=1024 * 1024
                )
                store.add_sample(
                    dataset_id="bench_ds",
                    label=label,
                    validated_image=img,
                    consent_granted=True,
                    subject_id=f"user_{subj_idx}",
                    session_id="s1",
                    allow_duplicates=True,
                )

    res1 = train_landmark_model(
        settings=temp_settings,
        store=store,
        registry=registry,
        dataset_id="bench_ds",
        min_test_f1=0.60,
        auto_promote=True,
    )
    assert res1["validated"] is True
    assert res1["auto_promoted"] is True
    v1 = res1["model"]["version"]
    assert res1["metrics"]["macro_f1"] >= 0.60
    assert res1["metrics"]["ood_false_acceptance_rate"] is not None

    # Register a second validated model and promote it, then test rollback to v1
    res2 = train_landmark_model(
        settings=temp_settings,
        store=store,
        registry=registry,
        dataset_id="bench_ds",
        min_test_f1=0.60,
        auto_promote=True,
        seed=99,
    )
    v2 = res2["model"]["version"]
    assert v2 != v1
    assert registry.get_active_model("landmark_ml")["version"] == v2

    rolled = registry.rollback("landmark_ml")
    assert rolled["version"] == v1

    # Unvalidated model must NEVER be promotable
    bad_dir = temp_settings.landmark_ml_dir / "bad_v"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_pkl = bad_dir / "model.pkl"
    with open(bad_pkl, "wb") as f:
        pickle.dump({"pipeline": DummyClassifier(), "classes": ["a", "b"]}, f)
    registry.register_model(
        version="bad-unvalidated-v0",
        model_family="landmark_ml",
        dataset_version="bench_ds",
        classes=["a", "b"],
        metrics={"macro_f1": 0.1},
        training_config={},
        artifact_rel_path="landmark_ml/bad_v/model.pkl",
        manifest_rel_path=None,
        validated=False,
        auto_promote=False,
    )
    with pytest.raises(ValueError):
        registry.promote("bad-unvalidated-v0")
