"""Tests for Mission 07 Human Dataset Infrastructure (isolated synthetic fixtures only)."""

from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.dataset.quality import QualityConfig, validate_temporal_sample, validate_vocabulary_reference
from app.dataset.splitting import InsufficientParticipantsError, split_participant_dataset
from app.main import create_app
from test_vision import make_hand_landmarks


def _isolated_settings(
    tmp_path: Path,
    *,
    enable_data_capture: bool = True,
    operator_token: str = "mission07-op-secret-token",
    retention_days: int = 30,
) -> Settings:
    src_models = Path(__file__).resolve().parent.parent / "models"
    dst_models = tmp_path / "models"
    if not dst_models.exists():
        shutil.copytree(src_models, dst_models)
    return Settings(
        model_dir=dst_models,
        data_dir=tmp_path / "data",
        enable_data_capture=enable_data_capture,
        operator_token=operator_token,
        dataset_retention_days=retention_days,
        static_dir=None,
        log_json=False,
        log_level="CRITICAL",
        inference_workers=1,
    )


def _synth_frames(
    *,
    num_frames: int = 10,
    start_ms: float = 100.0,
    step_ms: float = 40.0,
    two_hands: bool = False,
    missing_indices: set[int] | None = None,
    phase_shift: float = 0.0,
) -> list[dict]:
    """Generate deterministic synthetic 21-landmark hand sequences (non-biometric fixtures)."""
    frames: list[dict] = []
    missing = missing_indices or set()
    for i in range(num_frames):
        ts = start_ms + i * step_ms
        if i in missing:
            frames.append({"timestamp_ms": ts, "frame_width": 640, "frame_height": 480, "hands": []})
            continue

        pts_r = make_hand_landmarks(
            {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
            offset=(0.35 + 0.015 * i + phase_shift, 0.70 - 0.005 * i),
        )
        hands = [
            {
                "handedness": "Right",
                "score": 0.96,
                "landmarks": pts_r.tolist(),
            }
        ]
        if two_hands:
            pts_l = make_hand_landmarks(
                {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
                offset=(0.65 - 0.01 * i - phase_shift, 0.70),
                mirror_x=True,
            )
            hands.append(
                {
                    "handedness": "Left",
                    "score": 0.94,
                    "landmarks": pts_l.tolist(),
                }
            )
        frames.append({"timestamp_ms": ts, "frame_width": 640, "frame_height": 480, "hands": hands})
    return frames


def _setup_participant_and_session(
    client: TestClient,
    headers: dict[str, str],
    *,
    dataset_id: str,
    participant_id: str,
    purpose: str = "temporal_training",
    sign_language: str = "ASL",
    lighting: str = "indoor_daylight",
) -> str:
    r_p = client.post(
        "/api/v1/dataset/participants",
        headers=headers,
        json={"participant_id": participant_id, "preferred_hand": "right", "signer_proficiency": "fluent"},
    )
    assert r_p.status_code == 201, r_p.text

    r_c = client.post(
        "/api/v1/dataset/consent/grant",
        headers=headers,
        json={
            "subject_id": participant_id,
            "purpose": purpose,
            "consent_version": "1.2",
            "dataset_id": dataset_id,
            "consent_granted": True,
        },
    )
    assert r_c.status_code == 201, r_c.text

    r_s = client.post(
        "/api/v1/dataset/sessions",
        headers=headers,
        json={
            "dataset_id": dataset_id,
            "participant_id": participant_id,
            "vocabulary_id": "signary_19_ref",
            "sign_language": sign_language,
            "language_variety": "en-US" if sign_language == "ASL" else "en-IN",
            "consent_purpose": purpose,
            "recording_metadata": {"lighting": lighting, "background": "neutral", "distance_tag": "medium"},
        },
    )
    assert r_s.status_code == 201, r_s.text
    return r_s.json()["session"]["session_id"]


def test_mission07_routes_disabled_by_default_and_auth_enforced(tmp_path: Path):
    cfg_off = _isolated_settings(tmp_path / "off", enable_data_capture=False, operator_token="")
    with TestClient(create_app(cfg_off)) as client:
        for method, path, body in (
            ("POST", "/api/v1/dataset/participants", {"participant_id": "prt_01"}),
            ("POST", "/api/v1/dataset/consent/grant", {"subject_id": "prt_01", "purpose": "temporal_training"}),
            ("POST", "/api/v1/dataset/sessions", {"dataset_id": "ds1", "participant_id": "prt_01"}),
            ("POST", "/api/v1/dataset/temporal/samples", {"dataset_id": "ds1", "session_id": "s1", "participant_id": "prt_01", "sign_id": "help", "frames": []}),
            ("POST", "/api/v1/dataset/temporal/ds1/versions", {"version_id": "v1"}),
            ("GET", "/api/v1/dataset/temporal/ds1/evaluation-ready", None),
        ):
            r = client.request(method, path, json=body)
            assert r.status_code == 403
            assert r.json()["error"]["code"] == "dataset_capture_disabled"
        assert not (cfg_off.data_dir).exists()

    tok = "op-m07-auth"
    cfg_on = _isolated_settings(tmp_path / "on", enable_data_capture=True, operator_token=tok)
    with TestClient(create_app(cfg_on)) as client:
        assert client.post("/api/v1/dataset/participants", json={"participant_id": "prt_01"}).status_code == 403
        # Reject extra PII fields or non-pseudonymous participant names/emails
        bad_extra = client.post(
            "/api/v1/dataset/participants",
            headers={"Authorization": f"Bearer {tok}"},
            json={"participant_id": "prt_01", "full_name": "Real Name"},
        )
        assert bad_extra.status_code == 422

        bad_email = client.post(
            "/api/v1/dataset/participants",
            headers={"Authorization": f"Bearer {tok}"},
            json={"participant_id": "user@example.com"},
        )
        assert bad_email.status_code == 400


def test_participant_enrollment_purpose_isolation_and_withdrawal_blocking(tmp_path: Path):
    tok = "op-consent-m07"
    cfg = _isolated_settings(tmp_path, operator_token=tok)
    headers = {"Authorization": f"Bearer {tok}"}

    with TestClient(create_app(cfg)) as client:
        # 1. No automatic enrollment allowed
        r_no_enroll = client.post(
            "/api/v1/dataset/sessions",
            headers=headers,
            json={"dataset_id": "ds_human", "participant_id": "prt_unreg"},
        )
        assert r_no_enroll.status_code == 403
        assert r_no_enroll.json()["error"]["code"] == "participant_not_enrolled"

        # 2. Enroll participant, grant ONLY landmark_training -> temporal_training must be denied
        assert (
            client.post(
                "/api/v1/dataset/participants",
                headers=headers,
                json={"participant_id": "prt_01", "preferred_hand": "right"},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/v1/dataset/consent/grant",
                headers=headers,
                json={
                    "subject_id": "prt_01",
                    "purpose": "landmark_training",
                    "consent_version": "1.0",
                    "dataset_id": "ds_human",
                },
            ).status_code
            == 201
        )

        r_wrong_purpose = client.post(
            "/api/v1/dataset/sessions",
            headers=headers,
            json={
                "dataset_id": "ds_human",
                "participant_id": "prt_01",
                "consent_purpose": "temporal_training",
            },
        )
        assert r_wrong_purpose.status_code == 403
        assert r_wrong_purpose.json()["error"]["code"] == "consent_purpose_not_granted"

        # 3. Grant temporal_training + research_sharing and verify session + sample capture
        assert (
            client.post(
                "/api/v1/dataset/consent/grant",
                headers=headers,
                json={
                    "subject_id": "prt_01",
                    "purpose": "temporal_training",
                    "consent_version": "2.0",
                    "dataset_id": "ds_human",
                },
            ).status_code
            == 201
        )
        session_id = client.post(
            "/api/v1/dataset/sessions",
            headers=headers,
            json={
                "dataset_id": "ds_human",
                "participant_id": "prt_01",
                "vocabulary_id": "signary_19_ref",
                "sign_language": "ISL",
                "language_variety": "en-IN",
                "consent_purpose": "temporal_training",
            },
        ).json()["session"]["session_id"]

        frames = _synth_frames(num_frames=10, two_hands=True, missing_indices={4})
        r_sample = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_human",
                "session_id": session_id,
                "participant_id": "prt_01",
                "sign_id": "help",
                "vocabulary_id": "signary_19_ref",
                "sign_language": "ISL",
                "consent_purpose": "temporal_training",
                "frames": frames,
            },
        )
        assert r_sample.status_code == 201, r_sample.text
        sample_id = r_sample.json()["sample"]["sample_id"]
        seq_file = cfg.data_dir / "temporal" / "sequences" / "ds_human" / f"{sample_id}.json"
        assert seq_file.exists()

        # Verify multi-hand + empty frame preservation without silent truncation
        saved_seq = json.loads(seq_file.read_text(encoding="utf-8"))
        assert saved_seq["frame_count"] == 10
        assert len(saved_seq["frames"][0]["hands"]) == 2
        assert saved_seq["frames"][0]["hands"][0]["handedness"] == "Right"
        assert saved_seq["frames"][0]["hands"][1]["handedness"] == "Left"
        assert saved_seq["frames"][4]["hands"] == []

        # 4. Withdraw consent with deletion -> deletes sample + sequence AND blocks future sessions
        r_wd = client.post(
            "/api/v1/dataset/consent/withdraw",
            headers=headers,
            json={
                "subject_id": "prt_01",
                "dataset_id": "ds_human",
                "reason": "study_exit",
                "delete_existing_data": True,
                "delete_participant_profile": True,
            },
        )
        assert r_wd.status_code == 200
        assert r_wd.json()["temporal_deletion"]["deleted_samples"] == 1
        assert r_wd.json()["temporal_deletion"]["deleted_sequences"] == 1
        assert r_wd.json()["profile_deleted"] is True
        assert not seq_file.exists()


def test_quality_checks_vocabulary_and_annotation_lifecycle(tmp_path: Path):
    tok = "op-qual-m07"
    cfg = _isolated_settings(tmp_path, operator_token=tok)
    headers = {"Authorization": f"Bearer {tok}"}

    # Direct unit verification of non-finite / wrong dims / gap / duplicate rules
    bad_nan_frames = _synth_frames(num_frames=8)
    bad_nan_frames[2]["hands"][0]["landmarks"][0][0] = float("nan")
    q_nan = validate_temporal_sample(
        frames=bad_nan_frames,
        sample_id="s_nan",
        sequence_hash="h1",
        existing_sample_ids=set(),
        existing_sequence_hashes=set(),
        vocab_info=validate_vocabulary_reference(vocabulary_id="signary_19_ref", sign_id="hello", sign_language="ASL"),
        consent_ref={"consent_id": "cns_1"},
        session_record={"participant_id": "prt_01"},
        participant_id="prt_01",
    )
    assert q_nan.status == "rejected"
    assert any(i["code"] == "non_finite_coordinates" for i in q_nan.to_dict()["issues"])

    # Needs-review when two-hand sign lacks second hand on most frames
    one_hand_frames = _synth_frames(num_frames=10, two_hands=False)
    q_2h = validate_temporal_sample(
        frames=one_hand_frames,
        sample_id="s_2h",
        sequence_hash="h2",
        existing_sample_ids=set(),
        existing_sequence_hashes=set(),
        vocab_info=validate_vocabulary_reference(vocabulary_id="signary_19_ref", sign_id="help", sign_language="ASL"),
        consent_ref={"consent_id": "cns_1"},
        session_record={"participant_id": "prt_01"},
        participant_id="prt_01",
    )
    assert q_2h.status == "needs_review"
    assert q_2h.technically_valid is True
    assert q_2h.linguistically_verified is False

    with TestClient(create_app(cfg)) as client:
        sid = _setup_participant_and_session(
            client, headers, dataset_id="ds_q", participant_id="prt_01", sign_language="ASL"
        )

        # Reject empty sequence
        r_empty = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_q",
                "session_id": sid,
                "participant_id": "prt_01",
                "sign_id": "hello",
                "frames": [],
            },
        )
        assert r_empty.status_code == 422

        # Reject non-monotonic timestamps
        bad_ts = _synth_frames(num_frames=9)
        bad_ts[3]["timestamp_ms"] = bad_ts[2]["timestamp_ms"]
        r_mono = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_q",
                "session_id": sid,
                "participant_id": "prt_01",
                "sign_id": "hello",
                "frames": bad_ts,
            },
        )
        assert r_mono.status_code == 422

        # Reject invalid sign_language or candidate confusion
        good_frames = _synth_frames(num_frames=10, two_hands=False)
        r_lang = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_q",
                "session_id": sid,
                "participant_id": "prt_01",
                "sign_id": "hello",
                "sign_language": "ASL_AND_ISL",
                "frames": good_frames,
            },
        )
        assert r_lang.status_code == 422

        # Accept valid sample & enforce duplicate sequence hash block
        r_ok = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_q",
                "session_id": sid,
                "participant_id": "prt_01",
                "sign_id": "hello",
                "frames": good_frames,
            },
        )
        assert r_ok.status_code == 201
        sample = r_ok.json()["sample"]
        assert sample["provenance"]["vocabulary_validated"] is False
        assert sample["quality"]["linguistically_verified"] is False
        sample_id = sample["sample_id"]

        r_dup = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_q",
                "session_id": sid,
                "participant_id": "prt_01",
                "sign_id": "hello",
                "frames": good_frames,
            },
        )
        assert r_dup.status_code == 422
        assert r_dup.json()["error"]["code"] == "quality_rejected"

        # Annotation lifecycle enforcement
        url = f"/api/v1/dataset/temporal/ds_q/samples/{sample_id}/annotate"
        # Cannot skip unannotated -> accepted
        assert client.post(url, headers=headers, json={"target_status": "accepted", "annotator_id": "ann_1", "verifier_id": "ver_1"}).status_code == 409
        # Transition to pending_review
        assert client.post(url, headers=headers, json={"target_status": "pending_review"}).status_code == 200
        # Machine prediction cannot become annotated truth
        assert client.post(url, headers=headers, json={"target_status": "annotated", "source": "machine_prediction", "annotator_id": "ann_1"}).status_code == 403
        # Human annotation succeeds
        assert client.post(url, headers=headers, json={"target_status": "annotated", "source": "human", "annotator_id": "ann_1", "dominant_hand": "right"}).status_code == 200
        # Same person cannot verify their own annotation
        assert client.post(url, headers=headers, json={"target_status": "independently_verified", "verifier_id": "ann_1"}).status_code == 403
        # Distinct verifier verifies and accepts
        assert client.post(url, headers=headers, json={"target_status": "independently_verified", "verifier_id": "ver_2"}).status_code == 200
        r_acc = client.post(url, headers=headers, json={"target_status": "accepted", "verifier_id": "ver_2"})
        assert r_acc.status_code == 200
        assert r_acc.json()["sample"]["annotation"]["status"] == "accepted"
        assert r_acc.json()["sample"]["quality"]["linguistically_verified"] is True

        # Reject sample without reason must fail cleanly
        r_complete = client.post(
            f"/api/v1/dataset/sessions/{sid}/complete",
            headers=headers,
            json={"dataset_id": "ds_q", "status": "completed"},
        )
        assert r_complete.status_code == 200
        assert r_complete.json()["session"]["sample_count"] == 1
        assert r_complete.json()["session"]["quality_summary"]["accepted"] == 1


def test_participant_splitting_leakage_prevention_versioning_and_eval_readiness(tmp_path: Path):
    # 1. Refuse test split when participant count < 3 (never silently fall back to sample-level split)
    two_participant_samples = [
        {"sample_id": f"s_{i}", "participant_id": f"prt_{i % 2}", "sign_id": "hello", "sequence_sha256": f"h_{i}"}
        for i in range(12)
    ]
    with pytest.raises(InsufficientParticipantsError) as exc_info:
        split_participant_dataset(two_participant_samples, dataset_version="v_small")
    assert exc_info.value.diagnostics["test_split_created"] is False

    # 2. End-to-end 4 participants, multi-session, deterministic split, immutable version + withdrawal invalidation
    tok = "op-ver-m07"
    cfg = _isolated_settings(tmp_path, operator_token=tok, retention_days=7)
    headers = {"Authorization": f"Bearer {tok}"}

    with TestClient(create_app(cfg)) as client:
        signs = ["hello", "help"]
        sample_ids: list[str] = []
        for p_idx in range(4):
            pid = f"prt_0{p_idx}"
            sid = _setup_participant_and_session(
                client, headers, dataset_id="ds_ver", participant_id=pid, sign_language="ASL"
            )
            for s_idx, sign in enumerate(signs):
                frames = _synth_frames(
                    num_frames=10,
                    two_hands=(sign == "help"),
                    phase_shift=0.01 * (p_idx * 10 + s_idx + 1),
                )
                r_add = client.post(
                    "/api/v1/dataset/temporal/samples",
                    headers=headers,
                    json={
                        "dataset_id": "ds_ver",
                        "session_id": sid,
                        "participant_id": pid,
                        "sign_id": sign,
                        "frames": frames,
                    },
                )
                assert r_add.status_code == 201, r_add.text
                sample_id = r_add.json()["sample"]["sample_id"]
                sample_ids.append(sample_id)

                # Walk human annotation -> accepted
                ann_url = f"/api/v1/dataset/temporal/ds_ver/samples/{sample_id}/annotate"
                assert client.post(ann_url, headers=headers, json={"target_status": "pending_review"}).status_code == 200
                assert client.post(ann_url, headers=headers, json={"target_status": "annotated", "annotator_id": "ann_human"}).status_code == 200
                assert client.post(ann_url, headers=headers, json={"target_status": "independently_verified", "verifier_id": "ver_expert"}).status_code == 200
                assert client.post(ann_url, headers=headers, json={"target_status": "accepted", "verifier_id": "ver_expert"}).status_code == 200

        # Deterministic participant split check
        r_sp1 = client.post(
            "/api/v1/dataset/temporal/ds_ver/split",
            headers=headers,
            json={"dataset_version": "v1_0_0", "seed": 123},
        )
        r_sp2 = client.post(
            "/api/v1/dataset/temporal/ds_ver/split",
            headers=headers,
            json={"dataset_version": "v1_0_0", "seed": 123},
        )
        assert r_sp1.status_code == 200
        sp1 = r_sp1.json()["split"]
        assert sp1 == r_sp2.json()["split"]
        assert sp1["leakage_check"]["verified"] is True
        train_p = set(sp1["participants"]["train"])
        val_p = set(sp1["participants"]["val"])
        test_p = set(sp1["participants"]["test"])
        assert train_p and val_p and test_p
        assert not (train_p & val_p) and not (train_p & test_p) and not (val_p & test_p)

        # Mint immutable version v1_0_0
        r_ver = client.post(
            "/api/v1/dataset/temporal/ds_ver/versions",
            headers=headers,
            json={"version_id": "v1_0_0", "include_split": True, "split_seed": 123},
        )
        assert r_ver.status_code == 201
        ver = r_ver.json()["version"]
        assert ver["sample_count"] == 8
        assert "frames" not in json.dumps(ver)

        # Mutating / recreating existing version must fail 409
        r_ver_dup = client.post(
            "/api/v1/dataset/temporal/ds_ver/versions",
            headers=headers,
            json={"version_id": "v1_0_0"},
        )
        assert r_ver_dup.status_code == 409

        # Inspection & Evaluation readiness succeed before withdrawal
        r_vget = client.get("/api/v1/dataset/temporal/ds_ver/versions/v1_0_0", headers=headers)
        assert r_vget.status_code == 200
        assert r_vget.json()["validation"]["distribution_allowed"] is True

        r_eval = client.get("/api/v1/dataset/temporal/ds_ver/evaluation-ready?version_id=v1_0_0", headers=headers)
        assert r_eval.status_code == 200
        assert r_eval.json()["ready_for_evaluation"] is True
        assert r_eval.json()["verified_accepted_sample_count"] == 8

        # Withdraw consent for prt_03 -> v1_0_0 becomes INVALIDATED & eval blocks distribution
        assert (
            client.post(
                "/api/v1/dataset/consent/withdraw",
                headers=headers,
                json={"subject_id": "prt_03", "dataset_id": "ds_ver", "delete_existing_data": True},
            ).status_code
            == 200
        )
        r_v_invalid = client.get("/api/v1/dataset/temporal/ds_ver/versions/v1_0_0", headers=headers)
        assert r_v_invalid.status_code == 200
        assert r_v_invalid.json()["validation"]["distribution_allowed"] is False
        assert r_v_invalid.json()["validation"]["status"] == "invalidated"

        r_eval_blocked = client.get("/api/v1/dataset/temporal/ds_ver/evaluation-ready?version_id=v1_0_0", headers=headers)
        assert r_eval_blocked.status_code == 409
        assert r_eval_blocked.json()["error"]["code"] == "version_invalidated"

        # Mint child version v2_0_0 after withdrawal -> contains only remaining 6 valid consented samples
        r_v2 = client.post(
            "/api/v1/dataset/temporal/ds_ver/versions",
            headers=headers,
            json={"version_id": "v2_0_0", "parent_version_id": "v1_0_0", "include_split": True},
        )
        assert r_v2.status_code == 201
        assert r_v2.json()["version"]["sample_count"] == 6

        # Retention purge works cleanly on backdated temporal sample
        samples_jsonl = cfg.data_dir / "temporal" / "samples" / "ds_ver.jsonl"
        rows = [json.loads(line) for line in samples_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows[0]["created_at"] = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        expired_sid = rows[0]["sample_id"]
        samples_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        r_purge = client.post(
            "/api/v1/dataset/retention/purge",
            headers=headers,
            json={"retention_days": 7, "dataset_id": "ds_ver", "dry_run": False},
        )
        assert r_purge.status_code == 200
        assert r_purge.json()["temporal"]["deleted_samples"] == 1
        assert not (cfg.data_dir / "temporal" / "sequences" / "ds_ver" / f"{expired_sid}.json").exists()


def test_annotation_rejection_reason_dims_gap_and_cross_split_hash_leakage(tmp_path: Path):
    # 1. Cross-split identical sequence hash must raise ValueError even across distinct participants
    dup_hash_samples = [
        {"sample_id": "s1", "participant_id": "p1", "sign_id": "hello", "sequence_sha256": "shared_hash"},
        {"sample_id": "s2", "participant_id": "p2", "sign_id": "hello", "sequence_sha256": "shared_hash"},
        {"sample_id": "s3", "participant_id": "p3", "sign_id": "help", "sequence_sha256": "uniq_3"},
        {"sample_id": "s4", "participant_id": "p4", "sign_id": "help", "sequence_sha256": "uniq_4"},
    ]
    with pytest.raises(ValueError, match="hash leakage"):
        split_participant_dataset(dup_hash_samples, dataset_version="v_leak", seed=42)

    # 2. Invalid landmark dimensions & excessive gap caught explicitly by quality validation
    bad_gap_frames = _synth_frames(num_frames=8, step_ms=40.0)
    bad_gap_frames[5]["timestamp_ms"] = bad_gap_frames[4]["timestamp_ms"] + 1500.0
    for j in range(6, 8):
        bad_gap_frames[j]["timestamp_ms"] = bad_gap_frames[j - 1]["timestamp_ms"] + 40.0
    q_gap = validate_temporal_sample(
        frames=bad_gap_frames,
        sample_id="s_gap",
        sequence_hash="hg",
        existing_sample_ids=set(),
        existing_sequence_hashes=set(),
        vocab_info=validate_vocabulary_reference(vocabulary_id="signary_19_ref", sign_id="hello", sign_language="ASL"),
        consent_ref={"consent_id": "cns_1"},
        session_record={"participant_id": "prt_01"},
        participant_id="prt_01",
    )
    assert q_gap.status == "rejected"
    assert any(i["code"] == "excessive_frame_gap" for i in q_gap.to_dict()["issues"])

    bad_dim_frames = _synth_frames(num_frames=8)
    bad_dim_frames[0]["hands"][0]["landmarks"] = bad_dim_frames[0]["hands"][0]["landmarks"][:10]
    q_dim = validate_temporal_sample(
        frames=bad_dim_frames,
        sample_id="s_dim",
        sequence_hash="hd",
        existing_sample_ids=set(),
        existing_sequence_hashes=set(),
        vocab_info=validate_vocabulary_reference(vocabulary_id="signary_19_ref", sign_id="hello", sign_language="ASL"),
        consent_ref={"consent_id": "cns_1"},
        session_record={"participant_id": "prt_01"},
        participant_id="prt_01",
    )
    assert q_dim.status == "rejected"
    assert any(i["code"] == "invalid_landmark_dimensions" for i in q_dim.to_dict()["issues"])

    # 3. Rejected annotation state requires an explicit rejection_reason
    tok = "op-rej-m07"
    cfg = _isolated_settings(tmp_path, operator_token=tok)
    headers = {"Authorization": f"Bearer {tok}"}
    with TestClient(create_app(cfg)) as client:
        sid = _setup_participant_and_session(
            client, headers, dataset_id="ds_rej", participant_id="prt_01", sign_language="ISL"
        )
        r_add = client.post(
            "/api/v1/dataset/temporal/samples",
            headers=headers,
            json={
                "dataset_id": "ds_rej",
                "session_id": sid,
                "participant_id": "prt_01",
                "sign_id": "hello",
                "sign_language": "ISL",
                "frames": _synth_frames(num_frames=10),
            },
        )
        assert r_add.status_code == 201
        sample_id = r_add.json()["sample"]["sample_id"]
        ann_url = f"/api/v1/dataset/temporal/ds_rej/samples/{sample_id}/annotate"

        r_no_reason = client.post(ann_url, headers=headers, json={"target_status": "rejected", "rejection_reason": "  "})
        assert r_no_reason.status_code == 400
        assert r_no_reason.json()["error"]["code"] == "missing_rejection_reason"

        r_with_reason = client.post(
            ann_url,
            headers=headers,
            json={"target_status": "rejected", "rejection_reason": "Incorrect ISL sign articulation"},
        )
        assert r_with_reason.status_code == 200
        assert r_with_reason.json()["sample"]["annotation"]["status"] == "rejected"
        assert r_with_reason.json()["sample"]["annotation"]["rejection_reason"] == "Incorrect ISL sign articulation"
