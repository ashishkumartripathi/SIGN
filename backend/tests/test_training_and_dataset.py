"""Tests for operator boundary, consent-gated dataset storage, splitting, training, and registry gates."""

from __future__ import annotations

import base64
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from app.config import Settings
from app.dataset.store import DatasetError, DatasetStore
from app.main import create_app
from app.model_registry import ModelRegistry, RegistryError
from app.vision.hand_detector import HandDetector, HandObservation
from conftest import encode, make_image
from test_vision import make_hand_landmarks
from training.split_dataset import split_feature_records
from training.train_landmark import train_landmark_model


class _StubHandDetector(HandDetector):
    def __init__(self) -> None:
        self.next_pts = make_hand_landmarks(
            {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}
        )

    def detect(self, rgb: np.ndarray) -> HandObservation:
        h, w = rgb.shape[:2]
        pts = self.next_pts.copy()
        px = np.stack([pts[:, 0] * w, pts[:, 1] * h], axis=1).astype(np.float32)
        return HandObservation(
            present=True,
            hand_count=1,
            landmarks=pts,
            landmarks_px=px,
            handedness="Right",
            score=0.98,
            bbox_px=(10, 10, max(60, w - 10), max(60, h - 10)),
            too_small=False,
        )


@pytest.fixture()
def isolated_models_dir(tmp_path: Path) -> Path:
    src_models = Path(__file__).resolve().parent.parent / "models"
    dst_models = tmp_path / "models"
    shutil.copytree(src_models, dst_models)
    return dst_models


def test_registry_refuses_to_promote_failed_cnn_model(isolated_models_dir: Path):
    reg = ModelRegistry(isolated_models_dir).load()
    cnn = reg.get("signary-cnn-v1")
    assert cnn.status == "failed_evaluation"
    assert cnn.usable is False
    assert cnn.validated is False
    assert cnn.metrics["top1Accuracy"] == 0.0385

    with pytest.raises(RegistryError, match="unusable|validation"):
        reg.promote("signary-cnn-v1")


def test_dataset_consent_traversal_and_duplicate_checks(tmp_path: Path, isolated_models_dir: Path):
    cfg = Settings(
        model_dir=isolated_models_dir,
        data_dir=tmp_path / "data",
        enable_data_capture=True,
    )
    stub = _StubHandDetector()
    store = DatasetStore(cfg, stub)
    rgb = make_image(160, 160)

    with pytest.raises(DatasetError) as exc_consent:
        store.add_sample(
            dataset_id="custom_ds",
            label="open_palm",
            rgb=rgb,
            consent_granted=False,
        )
    assert exc_consent.value.code == "consent_required"

    with pytest.raises(DatasetError) as exc_path:
        store.add_sample(
            dataset_id="../escape",
            label="open_palm",
            rgb=rgb,
            consent_granted=True,
        )
    assert exc_path.value.code == "invalid_identifier"

    saved = store.add_sample(
        dataset_id="custom_ds",
        label="open_palm",
        rgb=rgb,
        consent_granted=True,
    )
    assert saved["label"] == "open_palm"

    with pytest.raises(DatasetError) as exc_dup:
        store.add_sample(
            dataset_id="custom_ds",
            label="open_palm",
            rgb=rgb,
            consent_granted=True,
        )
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


def test_landmark_training_evaluation_registry_promotion_and_rollback(
    tmp_path: Path, isolated_models_dir: Path
):
    cfg = Settings(
        model_dir=isolated_models_dir,
        data_dir=tmp_path / "data",
        enable_data_capture=True,
    )
    stub = _StubHandDetector()
    store = DatasetStore(cfg, stub)
    registry = ModelRegistry(isolated_models_dir).load()

    rng = np.random.default_rng(7)
    specs = [
        ("open_palm", {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}),
        ("closed_fist", {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}),
        ("peace_sign", {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}),
    ]

    for subj_idx in range(4):
        for label, ext in specs:
            for k in range(3):
                stub.next_pts = make_hand_landmarks(
                    ext,
                    angle_deg=float(rng.uniform(-12, 12)),
                    scale=float(rng.uniform(0.85, 1.15)),
                )
                color = (
                    int(20 + subj_idx * 30 + k * 7),
                    int(40 + len(label) * 10 + k * 5),
                    int(90 + subj_idx * 15 + k * 11),
                )
                rgb = make_image(128, 128, color)
                store.add_sample(
                    dataset_id="bench_ds",
                    label=label,
                    rgb=rgb,
                    consent_granted=True,
                    subject_id=f"user_{subj_idx}",
                    session_id="s1",
                    allow_duplicates=True,
                )

    res1 = train_landmark_model(
        settings=cfg,
        store=store,
        registry=registry,
        dataset_id="bench_ds",
        min_test_f1=0.60,
        auto_promote=True,
    )
    assert res1["validated"] is True
    assert res1["auto_promoted"] is True
    v1_id = res1["model"]["id"]

    res2 = train_landmark_model(
        settings=cfg,
        store=store,
        registry=registry,
        dataset_id="bench_ds",
        min_test_f1=0.60,
        auto_promote=True,
        seed=99,
    )
    v2_id = res2["model"]["id"]
    assert v2_id != v1_id
    assert registry.active_for_family("landmark_ml").id == v2_id

    rolled = registry.rollback("landmark_ml")
    assert rolled.id == v1_id

    # Manually inject an unvalidated landmark_ml model and verify promote rejects it
    bad_dir = isolated_models_dir / "landmark_ml" / "bad_v"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_pkl = bad_dir / "model.pkl"
    with open(bad_pkl, "wb") as f:
        pickle.dump({"pipeline": DummyClassifier(), "classes": ["a", "b"]}, f)
    registry.register_landmark_ml(
        model_id="bad-unvalidated-v0",
        version="0.0.1",
        dataset_version="bench_ds",
        classes=["a", "b"],
        metrics={"macro_f1": 0.1},
        training_config={"selected_algorithm": "dummy", "feature_dim": 79},
        artifact_rel_path="landmark_ml/bad_v/model.pkl",
        validated=False,
        auto_promote=False,
    )
    with pytest.raises(RegistryError):
        registry.promote("bad-unvalidated-v0")


def test_operator_boundary_and_zero_frame_persistence(tmp_path: Path, isolated_models_dir: Path, stub_service):
    # 1. Disabled by default: dataset routes return 403 dataset_capture_disabled
    disabled_cfg = Settings(
        model_dir=isolated_models_dir,
        data_dir=tmp_path / "data_disabled",
        enable_data_capture=False,
        static_dir=None,
        log_json=False,
        log_level="CRITICAL",
    )
    app_disabled = create_app(settings=disabled_cfg, service=stub_service)
    with TestClient(app_disabled) as client:
        r_ds = client.get("/api/v1/dataset")
        assert r_ds.status_code == 403
        assert r_ds.json()["error"]["code"] == "dataset_capture_disabled"

        # Prediction never persists frames to data_dir
        png = encode(make_image(160, 120))
        r_pred = client.post(
            "/api/v1/predict/frame",
            json={"image": "data:image/png;base64," + base64.b64encode(png).decode()},
        )
        assert r_pred.status_code == 200
        assert not (tmp_path / "data_disabled").exists()

    # 2. When enabled with operator_token, missing/wrong Bearer token is rejected (403 operator_auth_required)
    token_cfg = Settings(
        model_dir=isolated_models_dir,
        data_dir=tmp_path / "data_token",
        enable_data_capture=True,
        operator_token="secret-operator-token-42",
        static_dir=None,
        log_json=False,
        log_level="CRITICAL",
    )
    stub_service.dataset_store = DatasetStore(token_cfg, _StubHandDetector())
    stub_service.registry = ModelRegistry(isolated_models_dir).load()
    app_token = create_app(settings=token_cfg, service=stub_service)
    with TestClient(app_token) as client:
        r_no_auth = client.get("/api/v1/dataset")
        assert r_no_auth.status_code == 403
        assert r_no_auth.json()["error"]["code"] == "operator_auth_required"

        r_ok = client.get(
            "/api/v1/dataset",
            headers={"Authorization": "Bearer secret-operator-token-42"},
        )
        assert r_ok.status_code == 200

        r_promote_fail = client.post(
            "/api/v1/models/signary-cnn-v1/promote",
            headers={"Authorization": "Bearer secret-operator-token-42"},
        )
        assert r_promote_fail.status_code == 400
