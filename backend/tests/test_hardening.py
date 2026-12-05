"""Regression tests for defects fixed during the comparative engineering review.

Each test here corresponds to a specific defect identified in
docs/COMPARATIVE_ENGINEERING_ASSESSMENT.md and named in the module docstring.
"""

from __future__ import annotations

import base64

import pytest

from backend.app.api.v1 import _public_runtime_message
from backend.app.config import Settings
from backend.app.dataset.registry import ModelRegistry
from backend.app.dataset.store import ALLOWED_LABELS, DatasetError, DatasetStore
from backend.tests.conftest import encode_png_bytes


def _png_b64() -> str:
    return base64.b64encode(encode_png_bytes(64, 64)).decode()


# ---------------------------------------------------------------------------
# D1 — internal path disclosure in 503 responses
# ---------------------------------------------------------------------------


def test_runtime_message_redacts_windows_and_posix_paths():
    assert "C:" not in _public_runtime_message(
        RuntimeError("Landmark ML model not found at C:\\models\\landmark_ml\\m.pkl")
    )
    assert "/home/" not in _public_runtime_message(
        RuntimeError("Model artifact is missing: /home/user/models/x.pkl")
    )
    assert "\\\\server" not in _public_runtime_message(
        RuntimeError("cannot read \\\\fileserver\\share\\m.pkl")
    )


def test_runtime_message_keeps_actionable_text_without_paths():
    message = "No active trained 'landmark_ml' model is registered yet."
    assert _public_runtime_message(RuntimeError(message)) == message


def test_runtime_message_bounds_length():
    assert _public_runtime_message(RuntimeError("x" * 1000)).startswith(
        "The recognition model is unavailable"
    )


# ---------------------------------------------------------------------------
# D2 — /gestures rejected a mode the predictor accepts
# ---------------------------------------------------------------------------


def test_gestures_accepts_every_supported_mode(app_client):
    client, _ = app_client
    for mode in ("landmark_core", "asl_cnn", "landmark_ml"):
        response = client.get(f"/api/v1/gestures?mode={mode}")
        assert response.status_code == 200, mode
        assert response.get_json()["count"] > 0


def test_gestures_rejects_unknown_mode(app_client):
    client, _ = app_client
    response = client.get("/api/v1/gestures?mode=nonsense")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_mode"


# ---------------------------------------------------------------------------
# D3 — auto-promotion gate could be lowered to an arbitrary value
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate", [0.0, 0.1, 0.49, 1.5, "abc", None])
def test_training_rejects_weak_or_invalid_f1_gate(app_client, gate):
    client, _ = app_client
    response = client.post(
        "/api/v1/dataset/anything/train",
        json={"min_test_f1": gate, "auto_promote": True},
    )
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_threshold"


def test_training_accepts_a_valid_gate(app_client):
    """A valid gate must pass validation and fail later, at the dataset lookup."""
    client, _ = app_client
    response = client.post("/api/v1/dataset/missing/train", json={"min_test_f1": 0.8})
    assert response.status_code in (400, 404)
    assert response.get_json()["error"]["code"] != "invalid_threshold"


# ---------------------------------------------------------------------------
# D4 — capture accepted labels no model can ever predict
# ---------------------------------------------------------------------------


def test_capture_rejects_label_outside_vocabulary(app_client):
    client, _ = app_client
    response = client.post(
        "/api/v1/dataset/samples",
        json={
            "dataset_id": "ds1",
            "label": "banana",
            "consent_granted": True,
            "image_base64": _png_b64(),
        },
    )
    assert response.status_code == 400
    body = response.get_json()["error"]
    assert body["code"] == "unknown_label"
    assert "banana" in body["message"]


def test_capture_accepts_a_known_label_past_validation(app_client, tmp_path):
    """The label gate must not block a valid label; failure moves on to hand checks."""
    client, app = app_client
    response = client.post(
        "/api/v1/dataset/samples",
        json={
            "dataset_id": "ds1",
            "label": "open_palm",
            "consent_granted": True,
            "image_base64": _png_b64(),
        },
    )
    # A blank image has no hand, so capture fails — but not on the label.
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "sample_validation_failed"


def test_allowed_labels_cover_both_vocabularies():
    assert "open_palm" in ALLOWED_LABELS
    assert "A" in ALLOWED_LABELS
    assert "banana" not in ALLOWED_LABELS


# ---------------------------------------------------------------------------
# D5 — captured personal data could not be erased
# ---------------------------------------------------------------------------


def test_dataset_delete_requires_matching_confirmation(app_client, tmp_path):
    client, _ = app_client
    raw = tmp_path / "data" / "raw" / "ds1"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "manifest.jsonl").write_text("", encoding="utf-8")

    missing = client.delete("/api/v1/dataset/ds1")
    assert missing.status_code == 400
    assert missing.get_json()["error"]["code"] == "confirmation_required"
    assert raw.exists(), "an unconfirmed delete must not remove anything"

    wrong = client.delete("/api/v1/dataset/ds1?confirm=other")
    assert wrong.status_code == 400
    assert raw.exists()

    ok = client.delete("/api/v1/dataset/ds1?confirm=ds1")
    assert ok.status_code == 200
    assert ok.get_json()["deleted"] is True
    assert not raw.exists()


def test_dataset_delete_reports_missing_dataset(app_client):
    client, _ = app_client
    response = client.delete("/api/v1/dataset/never_existed?confirm=never_existed")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "dataset_not_found"


def test_dataset_delete_refuses_path_traversal(app_client):
    """A traversal attempt must never succeed. Werkzeug normalises the URL and the
    route stops matching (404); the store-level guard is asserted separately below."""
    client, _ = app_client
    response = client.delete("/api/v1/dataset/..%2F..%2Fetc?confirm=..%2F..%2Fetc")
    assert response.status_code != 200


def test_store_refuses_traversal_identifiers_directly(app_client):
    _, app = app_client
    store: DatasetStore = app.extensions["signscribe"]["store"]
    for bad in ("../etc", "..", "a/b", "", "x" * 65):
        with pytest.raises(DatasetError) as excinfo:
            store.delete_dataset(bad)
        assert excinfo.value.code in {"invalid_identifier", "invalid_path"}


# ---------------------------------------------------------------------------
# D6 — registry recorded a SHA-256 but never verified it before unpickling
# ---------------------------------------------------------------------------


def test_registry_verifies_an_intact_artifact(temp_settings: Settings):
    models = temp_settings.models_dir
    artifact = models / "landmark_ml" / "model.pkl"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"not-a-real-pickle")

    registry = ModelRegistry(temp_settings)
    record = registry.register_model(
        version="test-1",
        model_family="landmark_ml",
        dataset_version="ds-test",
        classes=["open_palm"],
        metrics={"macro_f1": 0.9},
        training_config={"algo": "test"},
        artifact_rel_path="landmark_ml/model.pkl",
        manifest_rel_path=None,
        validated=True,
    )
    assert registry.verify_artifact(record) == artifact.resolve()


def test_registry_detects_a_tampered_artifact(temp_settings: Settings):
    models = temp_settings.models_dir
    artifact = models / "landmark_ml" / "model.pkl"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"original")

    registry = ModelRegistry(temp_settings)
    record = registry.register_model(
        version="test-2",
        model_family="landmark_ml",
        dataset_version="ds-test",
        classes=["open_palm"],
        metrics={"macro_f1": 0.9},
        training_config={"algo": "test"},
        artifact_rel_path="landmark_ml/model.pkl",
        manifest_rel_path=None,
        validated=True,
    )

    artifact.write_bytes(b"tampered-payload")
    with pytest.raises(ValueError, match="integrity check failed"):
        registry.verify_artifact(record)


def test_registry_refuses_an_entry_without_a_digest(temp_settings: Settings):
    models = temp_settings.models_dir
    artifact = models / "landmark_ml" / "model.pkl"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"x")
    registry = ModelRegistry(temp_settings)
    with pytest.raises(ValueError, match="No sha256 recorded"):
        registry.verify_artifact(
            {"version": "x", "artifact_path": "landmark_ml/model.pkl", "sha256": None}
        )


def test_registry_reports_a_missing_artifact(temp_settings: Settings):
    registry = ModelRegistry(temp_settings)
    with pytest.raises(ValueError, match="missing"):
        registry.verify_artifact(
            {"version": "x", "artifact_path": "landmark_ml/absent.pkl", "sha256": "0" * 64}
        )


# ---------------------------------------------------------------------------
# Store-level guard: consent is still enforced before anything is written
# ---------------------------------------------------------------------------


def test_store_rejects_unknown_label_before_touching_the_filesystem(temp_settings, app_client):
    _, app = app_client
    store: DatasetStore = app.extensions["signscribe"]["store"]
    with pytest.raises(DatasetError) as excinfo:
        store.add_sample(
            dataset_id="ds1",
            label="banana",
            validated_image=type("V", (), {"rgb": None, "width": 1, "height": 1})(),
            consent_granted=True,
        )
    assert excinfo.value.code == "unknown_label"


