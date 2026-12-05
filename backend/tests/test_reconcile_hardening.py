"""Regression tests for the fixes ported onto the current FastAPI architecture.

Each class maps to one of the six concerns from the engineering review. Two of the
original six were already resolved on `main` and three were obsolete; only the
still-live defects are tested here. See docs/MAIN_RECONCILIATION_REPORT.md.

Fixes under test:
  D1  runtime errors disclosing filesystem paths
  D4  capture accepting labels no model can predict
  D5  no erasure path for consent-withdrawn captures
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import pytest
from fastapi.testclient import TestClient

from app.dataset.store import ALLOWED_LABELS, DatasetError, DatasetStore
from app.errors import safe_detail


# ---------------------------------------------------------------------------
# D1 — path disclosure
# ---------------------------------------------------------------------------


class TestSafeDetail:
    def test_redacts_windows_path(self):
        exc = ValueError(r"Artifact missing at C:\models\landmark_ml\model.pkl")
        assert "C:" not in safe_detail(exc)

    def test_redacts_posix_path(self):
        exc = ValueError("cannot open /home/user/models/model.pkl")
        assert "/home/" not in safe_detail(exc)

    def test_redacts_unc_path(self):
        exc = ValueError(r"cannot read \\fileserver\share\model.pkl")
        assert "fileserver" not in safe_detail(exc)

    def test_preserves_actionable_message(self):
        message = "Model 'landmark_ml-v2' is not validated and cannot be promoted."
        assert safe_detail(ValueError(message)) == message

    def test_bounds_length(self):
        assert safe_detail(ValueError("x" * 1000)) == "The request could not be completed."

    def test_handles_empty_message(self):
        assert safe_detail(ValueError("")) == "The request could not be completed."


@dataclass
class _Status:
    registry = "ok"
    classifier = "ok"
    detector = "ok"
    engines = 1

    @property
    def healthy(self) -> bool:
        return True


@dataclass
class _Registry:
    """Registry stub whose promote() raises a path-shaped error."""

    message: str = r"Artifact missing at C:\secret\models\x.pkl"

    def promote(self, model_id: str):
        from app.model_registry import RegistryError

        raise RegistryError(self.message)

    def rollback(self, family: str):
        from app.model_registry import RegistryError

        raise RegistryError(self.message)


@dataclass
class _Service:
    settings: object
    dataset_store: object
    registry: object
    status: _Status = field(default_factory=_Status)
    model: object = None

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def refresh_registry(self) -> None: ...
    def health(self) -> dict:
        return {
            "status": "ok",
            "version": self.settings.version,
            "uptimeSeconds": 1.0,
            "checks": {"registry": "ok", "classifier": "ok", "detector": "ok"},
            "model": {"id": "stub", "version": "0.0.0", "loaded": True},
            "engines": 1,
        }


@pytest.fixture
def dataset_app(settings):
    """App wired to a real DatasetStore and a registry that leaks a path."""
    from app.main import create_app

    live = dataclasses.replace(settings, enable_data_capture=True)
    store = DatasetStore(live, hand_detector=object())  # never reached by these tests
    service = _Service(settings=live, dataset_store=store, registry=_Registry())
    app = create_app(settings=live, service=service)
    with TestClient(app) as client:
        yield client, live, store


class TestPromotionErrorDisclosure:
    def test_promote_does_not_leak_path(self, dataset_app):
        client, _, _ = dataset_app
        response = client.post("/api/v1/models/whatever/promote")
        assert response.status_code == 400
        body = response.get_json() if hasattr(response, "get_json") else response.json()
        message = body["error"]["message"]
        assert "C:" not in message
        assert "secret" not in message
        assert message == "The request could not be completed."

    def test_rollback_does_not_leak_path(self, dataset_app):
        client, _, _ = dataset_app
        response = client.post("/api/v1/models/rollback", json={"model_family": "landmark_ml"})
        assert response.status_code == 400
        message = response.json()["error"]["message"]
        assert "C:" not in message


# ---------------------------------------------------------------------------
# D4 — label allowlist
# ---------------------------------------------------------------------------


class TestLabelAllowlist:
    def test_allowlist_spans_both_vocabularies(self):
        # 26 letters + space/del/nothing + 12 deterministic core gestures.
        assert len(ALLOWED_LABELS) == 41
        for label in ("A", "Z", "space", "nothing", "open_palm", "closed_fist"):
            assert label in ALLOWED_LABELS

    def test_capture_rejects_unsupported_label(self, dataset_app):
        client, _, store = dataset_app
        with pytest.raises(DatasetError) as excinfo:
            store.add_sample(
                dataset_id="ds1",
                label="banana",
                rgb=None,
                consent_granted=True,
                subject_id="s1",
                session_id="sess1",
            )
        assert excinfo.value.code == "unknown_label"

    def test_rejection_happens_before_any_file_is_written(self, dataset_app):
        _, live, store = dataset_app
        with pytest.raises(DatasetError):
            store.add_sample(
                dataset_id="ds1",
                label="banana",
                rgb=None,
                consent_granted=True,
                subject_id="s1",
                session_id="sess1",
            )
        assert not (live.data_dir / "raw" / "ds1" / "banana").exists()

    def test_capture_route_reports_unknown_label(self, dataset_app):
        """The gate must be reachable over HTTP, not only at the store layer."""
        import base64

        import numpy as np
        from PIL import Image
        import io

        buffer = io.BytesIO()
        Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8), mode="RGB").save(
            buffer, format="PNG"
        )
        encoded = base64.b64encode(buffer.getvalue()).decode()

        client, _, _ = dataset_app
        response = client.post(
            "/api/v1/dataset/samples",
            json={
                "dataset_id": "ds1",
                "label": "banana",
                "consent_granted": True,
                "image_base64": encoded,
            },
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "unknown_label"


# ---------------------------------------------------------------------------
# D5 — erasure
# ---------------------------------------------------------------------------


class TestDatasetErasure:
    def _seed(self, settings, dataset_id="ds1"):
        raw = settings.data_dir / "raw" / dataset_id
        (raw / "A").mkdir(parents=True, exist_ok=True)
        (raw / "manifest.jsonl").write_text("", encoding="utf-8")
        (raw / "A" / "a.png").write_bytes(b"x")
        return raw

    def test_delete_requires_matching_confirmation(self, dataset_app):
        client, live, _ = dataset_app
        raw = self._seed(live)
        response = client.delete("/api/v1/dataset/ds1")
        assert response.status_code == 400
        assert raw.exists(), "unconfirmed delete must not remove anything"

        wrong = client.delete("/api/v1/dataset/ds1?confirm=other")
        assert wrong.status_code == 400
        assert raw.exists()

    def test_delete_erases_dataset_and_reports_count(self, dataset_app):
        client, live, _ = dataset_app
        raw = self._seed(live)
        response = client.delete("/api/v1/dataset/ds1?confirm=ds1")
        assert response.status_code == 200
        body = response.json()
        assert body["deleted"] is True
        assert body["files_removed"] == 2
        assert not raw.exists()

    def test_delete_reports_missing_dataset(self, dataset_app):
        client, _, _ = dataset_app
        response = client.delete("/api/v1/dataset/absent?confirm=absent")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "dataset_not_found"

    def test_store_refuses_traversal_identifier(self, dataset_app):
        _, _, store = dataset_app
        for bad in ("../etc", "..", "a/b", "", "x" * 65):
            with pytest.raises(DatasetError) as excinfo:
                store.delete_dataset(bad)
            assert excinfo.value.code in {"invalid_identifier", "invalid_path"}

