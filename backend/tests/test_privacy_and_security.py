"""Privacy, consent, retention, deletion, operator boundary, and audit integrity tests (Mission 06)."""

from __future__ import annotations

import base64
import io
import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.privacy_audit import SecurityAuditLog
from app.services import RecognitionService
from test_training_and_dataset import _StubHandDetector
from test_vision import make_hand_landmarks


def _img_b64(seed_color: tuple[int, int, int] = (120, 140, 160)) -> str:
    arr = np.full((140, 140, 3), seed_color, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _isolated_settings(
    tmp_path: Path,
    *,
    enable_data_capture: bool = True,
    operator_token: str = "op-secret-mission06-9999",
    retention_days: int = 30,
) -> Settings:
    src_models = Path(__file__).resolve().parent.parent / "models"
    dst_models = tmp_path / "models"
    shutil.copytree(src_models, dst_models)
    return Settings(
        model_dir=dst_models,
        data_dir=tmp_path / "data",
        enable_data_capture=enable_data_capture,
        operator_token=operator_token,
        dataset_retention_days=retention_days,
        inference_workers=1,
    )


def _wire_stub_app(settings: Settings) -> tuple[TestClient, _StubHandDetector]:
    svc = RecognitionService(settings)
    stub = _StubHandDetector()
    app = create_app(settings=settings, service=svc)
    return TestClient(app), stub


def test_collection_and_privacy_routes_disabled_by_default(tmp_path: Path):
    cfg = _isolated_settings(tmp_path, enable_data_capture=False, operator_token="")
    app = create_app(cfg)
    with TestClient(app) as client:
        for method, path, body in (
            ("GET", "/api/v1/dataset", None),
            ("POST", "/api/v1/dataset/consent/withdraw", {"subject_id": "p01"}),
            ("POST", "/api/v1/dataset/retention/purge", {}),
            ("DELETE", "/api/v1/dataset/ds1/samples/s1", None),
            ("DELETE", "/api/v1/dataset/subjects/p01", None),
            ("GET", "/api/v1/audit/events", None),
            ("POST", "/api/v1/models/signary-cnn-v1/promote", None),
        ):
            r = client.request(method, path, json=body)
            assert r.status_code == 403, f"Expected 403 for {method} {path}, got {r.status_code}"
            assert r.json()["error"]["code"] == "dataset_capture_disabled"


def test_operator_credential_and_forwarded_proxy_boundary(tmp_path: Path):
    token = "super-secret-op-token-xyz"
    cfg = _isolated_settings(tmp_path, enable_data_capture=True, operator_token=token)
    app = create_app(cfg)
    with TestClient(app) as client:
        # Missing / invalid bearer rejected
        assert client.get("/api/v1/dataset").status_code == 403
        bad = client.delete(
            "/api/v1/dataset/subjects/p01",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert bad.status_code == 403
        assert bad.json()["error"]["code"] == "operator_auth_required"

        # Valid bearer granted
        ok = client.get("/api/v1/dataset", headers={"Authorization": f"Bearer {token}"})
        assert ok.status_code == 200

        # Audit log records failure + success without ever storing token
        audit_text = (cfg.data_dir / "audit" / "security_audit.jsonl").read_text(encoding="utf-8")
        assert token not in audit_text
        assert "wrong-token" not in audit_text
        assert "denied_invalid_token" in audit_text
        assert "granted_token" in audit_text

    # When operator_token is empty, spoofed X-Forwarded-For proxy headers must still fail closed
    cfg_no_tok = _isolated_settings(tmp_path / "notok", enable_data_capture=True, operator_token="")
    app_no_tok = create_app(cfg_no_tok)
    with TestClient(app_no_tok) as client_nt:
        spoofed = client_nt.get("/api/v1/dataset", headers={"X-Forwarded-For": "203.0.113.5"})
        assert spoofed.status_code == 403
        assert spoofed.json()["error"]["code"] == "operator_auth_required"


def test_consent_purpose_revocation_future_block_and_deletion(tmp_path: Path):
    token = "op-tok-1"
    cfg = _isolated_settings(tmp_path, enable_data_capture=True, operator_token=token)
    app = create_app(cfg)
    headers = {"Authorization": f"Bearer {token}"}
    b64_a = _img_b64((50, 90, 130))
    b64_b = _img_b64((80, 120, 160))

    with TestClient(app) as client:
        stub = _StubHandDetector()
        app.state.service.dataset_store.hand_detector = stub

        # 1. Missing consent blocked even for authenticated operator
        r_no_consent = client.post(
            "/api/v1/dataset/samples",
            headers=headers,
            json={
                "dataset_id": "pilot_v1",
                "label": "open_palm",
                "subject_id": "p01",
                "consent_granted": False,
                "image_base64": b64_a,
            },
        )
        assert r_no_consent.status_code == 403
        assert r_no_consent.json()["error"]["code"] == "consent_required"

        # 2. Invalid consent purpose rejected explicitly
        r_bad_purpose = client.post(
            "/api/v1/dataset/samples",
            headers=headers,
            json={
                "dataset_id": "pilot_v1",
                "label": "open_palm",
                "subject_id": "p01",
                "consent_granted": True,
                "consent_purpose": "advertising_profile",
                "image_base64": b64_a,
            },
        )
        assert r_bad_purpose.status_code == 400
        assert r_bad_purpose.json()["error"]["code"] == "invalid_consent_purpose"

        # 3. Valid consented capture saves sample + consent record
        stub.next_pts = make_hand_landmarks(
            {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}
        )
        r_ok1 = client.post(
            "/api/v1/dataset/samples",
            headers=headers,
            json={
                "dataset_id": "pilot_v1",
                "label": "open_palm",
                "subject_id": "p01",
                "consent_granted": True,
                "consent_purpose": "gesture_evaluation",
                "consent_version": "2.0",
                "image_base64": b64_a,
            },
        )
        assert r_ok1.status_code == 201
        saved = r_ok1.json()["saved"]
        assert saved["consent_purpose"] == "gesture_evaluation"
        assert saved["consent_id"].startswith("cns_")

        # Add a 2nd participant sample (p02) that must survive p01's withdrawal
        stub.next_pts = make_hand_landmarks(
            {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}
        )
        r_ok2 = client.post(
            "/api/v1/dataset/samples",
            headers=headers,
            json={
                "dataset_id": "pilot_v1",
                "label": "closed_fist",
                "subject_id": "p02",
                "consent_granted": True,
                "consent_purpose": "gesture_evaluation",
                "image_base64": b64_b,
            },
        )
        assert r_ok2.status_code == 201

        # 4. Withdraw consent for p01 with cascading deletion
        r_withdraw = client.post(
            "/api/v1/dataset/consent/withdraw",
            headers=headers,
            json={
                "subject_id": "p01",
                "reason": "participant_withdrew_in_study",
                "delete_existing_data": True,
            },
        )
        assert r_withdraw.status_code == 200
        wd = r_withdraw.json()
        assert wd["deletion"]["deleted_samples"] == 1
        assert wd["deletion"]["deleted_images"] == 1

        # Verify PNG & manifest row for p01 are truly gone while p02 remains
        remaining_records = app.state.service.dataset_store.load_feature_records("pilot_v1")
        assert len(remaining_records) == 1
        assert remaining_records[0]["subject_id"] == "p02"
        p01_files = list((cfg.data_dir / "raw" / "pilot_v1" / "open_palm").glob("*.png"))
        assert p01_files == []

        # 5. Subsequent collection attempt for withdrawn p01 MUST fail even with consent_granted=true
        stub.next_pts = make_hand_landmarks(
            {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": True}
        )
        r_blocked = client.post(
            "/api/v1/dataset/samples",
            headers=headers,
            json={
                "dataset_id": "pilot_v1",
                "label": "i_love_you",
                "subject_id": "p01",
                "consent_granted": True,
                "consent_purpose": "gesture_evaluation",
                "image_base64": _img_b64((90, 90, 90)),
            },
        )
        assert r_blocked.status_code == 403
        assert r_blocked.json()["error"]["code"] == "consent_withdrawn"

        # 6. Single-sample deletion for p02 succeeds cleanly and returns 404 on repeat
        p02_sample_id = r_ok2.json()["saved"]["sample_id"]
        r_del = client.delete(f"/api/v1/dataset/pilot_v1/samples/{p02_sample_id}", headers=headers)
        assert r_del.status_code == 200
        assert r_del.json()["deleted"]["deleted_samples"] == 1
        r_del_again = client.delete(f"/api/v1/dataset/pilot_v1/samples/{p02_sample_id}", headers=headers)
        assert r_del_again.status_code == 404


def test_retention_purge_deletes_expired_images_and_derived_landmarks_only(tmp_path: Path):
    token = "op-tok-ret"
    cfg = _isolated_settings(tmp_path, enable_data_capture=True, operator_token=token, retention_days=14)
    app = create_app(cfg)
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        store = app.state.service.dataset_store
        store.hand_detector = _StubHandDetector()

        store.hand_detector.next_pts = make_hand_landmarks(
            {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}
        )
        s_old = store.add_sample(
            dataset_id="ret_ds",
            label="open_palm",
            rgb=np.full((140, 140, 3), 100, dtype=np.uint8),
            consent_granted=True,
            subject_id="p_old",
        )
        store.hand_detector.next_pts = make_hand_landmarks(
            {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}
        )
        s_new = store.add_sample(
            dataset_id="ret_ds",
            label="closed_fist",
            rgb=np.full((140, 140, 3), 140, dtype=np.uint8),
            consent_granted=True,
            subject_id="p_new",
        )

        # Backdate s_old by 30 days in manifest.jsonl
        manifest_path = cfg.data_dir / "raw" / "ret_ds" / "manifest.jsonl"
        old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            if r["sample_id"] == s_old["sample_id"]:
                r["created_at"] = old_ts
        manifest_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        # Dry run leaves files intact
        r_dry = client.post("/api/v1/dataset/retention/purge", headers=headers, json={"retention_days": 14, "dry_run": True})
        assert r_dry.status_code == 200
        assert r_dry.json()["expired_samples"] == 1
        assert r_dry.json()["deleted_samples"] == 0
        assert len(store.load_feature_records("ret_ds")) == 2

        # Real purge removes old image + old manifest record while preserving s_new
        r_purge = client.post("/api/v1/dataset/retention/purge", headers=headers, json={"retention_days": 14, "dry_run": False})
        assert r_purge.status_code == 200
        assert r_purge.json()["deleted_samples"] == 1
        assert r_purge.json()["deleted_images"] == 1

        after = store.load_feature_records("ret_ds")
        assert len(after) == 1
        assert after[0]["sample_id"] == s_new["sample_id"]
        assert list((cfg.data_dir / "raw" / "ret_ds" / "open_palm").glob("*.png")) == []


def test_data_minimization_no_log_leakage_session_clear_and_audit_chain(tmp_path: Path, caplog):
    token = "secret-bearer-must-never-leak"
    cfg = _isolated_settings(tmp_path, enable_data_capture=True, operator_token=token)
    app = create_app(cfg)
    headers = {"Authorization": f"Bearer {token}"}
    b64 = _img_b64((111, 122, 133))

    with caplog.at_level(logging.INFO), TestClient(app) as client:
        # 1. Inference writes zero disk files under data_dir
        r_img = client.post("/api/v1/predict/frame", json={"image": b64})
        assert r_img.status_code == 200
        r_seq = client.post(
            "/api/v1/predict/sequence",
            json={"sessionId": "priv_sess", "frame": b64, "timestampMs": 100.0},
        )
        assert r_seq.status_code == 200
        assert not cfg.data_dir.exists()

        # 2. Explicit session buffer clear works cleanly
        r_clr = client.delete("/api/v1/predict/sequence/priv_sess")
        assert r_clr.status_code == 200
        assert r_clr.json()["cleared"] is True

        # 3. Trigger validation error & operator audit access
        client.post("/api/v1/predict/frame", json={"image": "too_short_payload_secret_marker"})
        r_audit = client.get("/api/v1/audit/events", headers=headers)
        assert r_audit.status_code == 200
        assert r_audit.json()["chainIntact"] is True
        assert r_audit.json()["totalEvents"] >= 1

    # Assert neither raw frame prefix nor operator token leaked into logs or audit file
    all_logs = "\n".join(rec.getMessage() + " " + str(rec.__dict__) for rec in caplog.records)
    assert b64[:30] not in all_logs
    assert token not in all_logs

    # Audit redaction strips forbidden keys and hash-chain detects tampering
    audit_log = SecurityAuditLog(cfg.data_dir)
    ev = audit_log.record(
        event_type="redaction_check",
        outcome="ok",
        details={"image_base64": b64, "feature_vector": [0.1] * 79, "token": token},
    )
    assert ev["details"]["image_base64"] == "[REDACTED]"
    assert ev["details"]["feature_vector"] == "[REDACTED]"
    assert ev["details"]["token"] == "[REDACTED]"

    ok_before, _count = audit_log.verify_chain()
    assert ok_before is True

    # Simulate tampering on disk and verify detection
    raw_lines = audit_log.log_path.read_text(encoding="utf-8").splitlines()
    tampered_row = json.loads(raw_lines[0])
    tampered_row["outcome"] = "tampered"
    raw_lines[0] = json.dumps(tampered_row)
    audit_log.log_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    ok_after, _ = audit_log.verify_chain()
    assert ok_after is False
