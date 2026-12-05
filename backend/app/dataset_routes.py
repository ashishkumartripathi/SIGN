"""Operator-gated dataset collection, training, and model administration routes."""

from __future__ import annotations

import hmac
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .dataset.consent import ConsentError, ConsentLedger
from .dataset.evaluation_prep import build_evaluation_readiness_manifest
from .dataset.splitting import InsufficientParticipantsError, split_participant_dataset
from .dataset.store import DatasetError, validate_safe_identifier
from .dataset.temporal_store import HumanTemporalDatasetStore
from .dataset.versioning import DatasetVersionManager
from .errors import ApiError, ConflictError, Forbidden, InvalidRequest
from .model_registry import RegistryError
from .privacy_audit import SecurityAuditLog
from .vision.imageops import decode_base64_image, decode_rgb
from training.train_landmark import train_landmark_model

router = APIRouter()
logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _get_audit(request: Request) -> SecurityAuditLog:
    service = getattr(request.app.state, "service", None)
    audit = getattr(service, "audit_log", None)
    if audit is None:
        audit = SecurityAuditLog(request.app.state.settings.data_dir)
    return audit


def _get_temporal_store(request: Request) -> HumanTemporalDatasetStore:
    service = getattr(request.app.state, "service", None)
    store = getattr(service, "temporal_dataset_store", None)
    if store is None:
        store = getattr(request.app.state, "_fallback_temporal_store", None)
        if store is None:
            static_store = getattr(service, "dataset_store", None) if service else None
            ledger = static_store.consent if static_store is not None else ConsentLedger(request.app.state.settings.data_dir)
            store = HumanTemporalDatasetStore(request.app.state.settings, consent_ledger=ledger)
            request.app.state._fallback_temporal_store = store
    return store


def _get_version_manager(request: Request) -> DatasetVersionManager:
    service = getattr(request.app.state, "service", None)
    vm = getattr(service, "dataset_versions", None)
    if vm is None:
        t_store = _get_temporal_store(request)
        vm = DatasetVersionManager(request.app.state.settings.data_dir, t_store, t_store.consent)
    return vm


def require_operator_access(request: Request) -> None:
    """Enforce dataset capture enablement + loopback or operator token boundary."""
    settings = request.app.state.settings
    client_host = request.client.host if request.client else ""
    path = request.url.path

    if not settings.enable_data_capture:
        # Emit stdout-only warning without creating data_dir on disk when capture is disabled.
        logger.warning(
            "operator_access_denied_disabled",
            extra={"path": path, "method": request.method, "clientHost": client_host},
        )
        raise Forbidden(
            code="dataset_capture_disabled",
            message="Dataset collection and model administration endpoints are disabled (SIGNARY_ENABLE_DATA_CAPTURE=false).",
        )

    audit = _get_audit(request)

    configured_token = (settings.operator_token or "").strip()

    if configured_token:
        auth = request.headers.get("authorization", "")
        scheme, _, token = auth.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(), configured_token):
            audit.record(
                event_type="operator_auth",
                outcome="denied_invalid_token",
                actor="unauthenticated",
                client_host=client_host,
                details={"path": path, "method": request.method},
            )
            raise Forbidden(
                code="operator_auth_required",
                message="Valid operator bearer token is required for dataset and model administration.",
                internal=f"rejected host={client_host}",
            )
        audit.record(
            event_type="operator_auth",
            outcome="granted_token",
            actor="operator_token",
            client_host=client_host,
            details={"path": path, "method": request.method},
        )
        return

    # Prevent reverse-proxy loopback spoofing when SIGNARY_OPERATOR_TOKEN is unset
    if request.headers.get("x-forwarded-for") or request.headers.get("forwarded"):
        audit.record(
            event_type="operator_auth",
            outcome="denied_forwarded_without_token",
            actor="unauthenticated",
            client_host=client_host,
            details={"path": path, "method": request.method},
        )
        raise Forbidden(
            code="operator_auth_required",
            message="Proxied requests to dataset and model administration require SIGNARY_OPERATOR_TOKEN.",
            internal=f"rejected forwarded host={client_host}",
        )

    if client_host not in _LOOPBACK_HOSTS:
        audit.record(
            event_type="operator_auth",
            outcome="denied_remote_host",
            actor="unauthenticated",
            client_host=client_host,
            details={"path": path, "method": request.method},
        )
        raise Forbidden(
            code="operator_auth_required",
            message="Non-local access to dataset and model administration requires SIGNARY_OPERATOR_TOKEN.",
            internal=f"rejected remote host={client_host}",
        )

    audit.record(
        event_type="operator_auth",
        outcome="granted_loopback",
        actor="loopback_operator",
        client_host=client_host,
        details={"path": path, "method": request.method},
    )


class SampleCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(default="local_custom", min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    subject_id: str = Field(default="local_user", min_length=1, max_length=64)
    session_id: str = Field(default="session_1", min_length=1, max_length=64)
    consent_granted: bool = False
    consent_purpose: str = Field(default="landmark_training", min_length=1, max_length=64)
    consent_version: str = Field(default="1.0", min_length=1, max_length=64)
    allow_reconsent: bool = False
    allow_duplicates: bool = False
    lighting: str | None = Field(default=None, max_length=64)
    background: str | None = Field(default=None, max_length=64)
    distance_tag: str | None = Field(default=None, max_length=64)
    image_base64: str = Field(min_length=32)


class ConsentWithdrawRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject_id: str = Field(min_length=1, max_length=64)
    dataset_id: str | None = Field(default=None, max_length=64)
    purpose: str | None = Field(default=None, max_length=64)
    reason: str = Field(default="participant_request", min_length=1, max_length=128)
    delete_existing_data: bool = True
    delete_participant_profile: bool = False


class ParticipantEnrollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    participant_id: str = Field(min_length=1, max_length=64)
    preferred_hand: str = Field(default="unknown", max_length=16)
    signer_proficiency: str = Field(default="unknown", max_length=32)
    language_experience: str = Field(default="unknown", max_length=64)
    protocol_version: str = Field(default="1.0", max_length=32)


class ConsentGrantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject_id: str = Field(min_length=1, max_length=64)
    purpose: str = Field(min_length=1, max_length=64)
    consent_version: str = Field(default="1.0", min_length=1, max_length=64)
    dataset_id: str = Field(default="*", min_length=1, max_length=64)
    consent_granted: bool = True
    allow_reconsent: bool = False


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    participant_id: str = Field(min_length=1, max_length=64)
    vocabulary_id: str = Field(default="signary_19_ref", max_length=64)
    sign_language: str = Field(default="ASL", max_length=16)
    language_variety: str | None = Field(default=None, max_length=64)
    consent_purpose: str = Field(default="temporal_training", max_length=64)
    protocol_version: str = Field(default="1.0.0", max_length=32)
    recording_metadata: dict[str, Any] | None = None
    session_id: str | None = Field(default=None, max_length=64)


class SessionCompleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    status: str = Field(default="completed", max_length=16)


class TemporalSampleCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    participant_id: str = Field(min_length=1, max_length=64)
    sign_id: str = Field(min_length=1, max_length=64)
    vocabulary_id: str = Field(default="signary_19_ref", max_length=64)
    sign_language: str = Field(default="ASL", max_length=16)
    language_variety: str | None = Field(default=None, max_length=64)
    consent_purpose: str = Field(default="temporal_training", max_length=64)
    capture_protocol_version: str = Field(default="1.0.0", max_length=32)
    sample_id: str | None = Field(default=None, max_length=64)
    two_hands_required: bool | None = None
    allow_duplicate_sequence: bool = False
    recording_metadata: dict[str, Any] | None = None
    frames: list[dict[str, Any]] = Field(default_factory=list)


class SampleAnnotateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_status: str = Field(min_length=1, max_length=32)
    source: str = Field(default="human", max_length=32)
    annotator_id: str | None = Field(default=None, max_length=64)
    verifier_id: str | None = Field(default=None, max_length=64)
    target_sign_id: str | None = Field(default=None, max_length=64)
    sign_language: str | None = Field(default=None, max_length=16)
    language_variety: str | None = Field(default=None, max_length=64)
    dominant_hand: str | None = Field(default=None, max_length=16)
    handedness_mode: str | None = Field(default=None, max_length=16)
    movement_required: bool | None = None
    orientation_required: bool | None = None
    facial_body_context_required: bool | None = None
    start_frame: int | None = None
    end_frame: int | None = None
    rejection_reason: str | None = Field(default=None, max_length=256)
    annotation_protocol_version: str = Field(default="1.0.0", max_length=32)


class ParticipantSplitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str = Field(default="working", max_length=64)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    include_val: bool = True
    include_test: bool = True
    seed: int = 42
    require_accepted_annotation: bool = True
    allow_diagnostic_only: bool = False


class DatasetVersionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: str = Field(min_length=1, max_length=64)
    parent_version_id: str | None = Field(default=None, max_length=64)
    require_accepted_annotation: bool = True
    include_split: bool = False
    split_seed: int = 42
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, ge=0.0, lt=1.0)


class RetentionPurgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retention_days: int | None = Field(default=None, ge=1, le=3650)
    dataset_id: str | None = Field(default=None, max_length=64)
    dry_run: bool = False


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_test_f1: float = Field(default=0.70, ge=0.1, le=1.0)
    auto_promote: bool = False


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_family: str = Field(default="landmark_ml", min_length=1, max_length=64)


@router.get("/models", tags=["models"], summary="Inspect model registry and evaluation status")
def list_models(request: Request) -> dict[str, Any]:
    service = request.app.state.service
    return service.registry.as_public_manifest()


@router.get(
    "/dataset",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="List local datasets (operator-gated)",
)
def list_datasets(request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    datasets = store.list_datasets()
    _get_audit(request).record(
        event_type="dataset_accessed",
        outcome="listed",
        client_host=request.client.host if request.client else None,
        details={"dataset_count": len(datasets)},
    )
    return {"datasets": datasets}


@router.get(
    "/dataset/{dataset_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Get dataset summary (operator-gated)",
)
def get_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    try:
        summary = store.get_dataset_summary(dataset_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    _get_audit(request).record(
        event_type="dataset_accessed",
        outcome="summary_read",
        client_host=request.client.host if request.client else None,
        details={"dataset_id": dataset_id, "total_samples": summary.get("total_samples", 0)},
    )
    return summary


@router.post(
    "/dataset/samples",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Capture a consent-gated, hand-validated sample locally",
)
def add_dataset_sample(payload: SampleCaptureRequest, request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    store = request.app.state.service.dataset_store

    if not payload.consent_granted:
        _get_audit(request).record(
            event_type="dataset_capture",
            outcome="denied_missing_consent",
            client_host=request.client.host if request.client else None,
            details={"dataset_id": payload.dataset_id, "subject_id": payload.subject_id},
        )
        raise Forbidden(
            code="consent_required",
            message="Explicit user consent (consent_granted=true) is required before saving any sample locally.",
        )

    raw_bytes = decode_base64_image(payload.image_base64, max_chars=settings.max_base64_chars)
    rgb, _mime = decode_rgb(
        raw_bytes,
        max_pixels=settings.max_image_pixels,
        allowed_mime=settings.allowed_mime_types,
    )

    try:
        saved = store.add_sample(
            dataset_id=payload.dataset_id,
            label=payload.label,
            rgb=rgb,
            consent_granted=payload.consent_granted,
            subject_id=payload.subject_id,
            session_id=payload.session_id,
            allow_duplicates=payload.allow_duplicates,
            lighting=payload.lighting,
            background=payload.background,
            distance_tag=payload.distance_tag,
            consent_purpose=payload.consent_purpose,
            consent_version=payload.consent_version,
            allow_reconsent=payload.allow_reconsent,
        )
        _get_audit(request).record(
            event_type="dataset_capture",
            outcome="saved",
            client_host=request.client.host if request.client else None,
            details={
                "dataset_id": saved["dataset_id"],
                "sample_id": saved["sample_id"],
                "subject_id": payload.subject_id,
                "consent_id": saved.get("consent_id"),
                "consent_purpose": saved.get("consent_purpose"),
            },
        )
        return {"saved": saved}
    except (DatasetError, ConsentError) as exc:
        _get_audit(request).record(
            event_type="dataset_capture",
            outcome=f"rejected_{exc.code}",
            client_host=request.client.host if request.client else None,
            details={"dataset_id": payload.dataset_id, "subject_id": payload.subject_id, "code": exc.code},
        )
        if exc.status_code == 409:
            raise ConflictError(code=exc.code, message=exc.message) from exc
        raise ApiError(exc.status_code, exc.code, exc.message) from exc


@router.get(
    "/dataset/consent/{subject_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Inspect current consent status for a participant",
)
def get_subject_consent(
    subject_id: str,
    request: Request,
    dataset_id: str | None = Query(default=None),
) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    try:
        safe_subject = validate_safe_identifier(subject_id, "subject_id")
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id") if dataset_id else None
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    return store.consent.get_subject_status(safe_subject, dataset_id=safe_ds)


@router.post(
    "/dataset/consent/withdraw",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Withdraw consent for a participant and optionally delete stored samples",
)
def withdraw_consent(payload: ConsentWithdrawRequest, request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    t_store = _get_temporal_store(request)
    try:
        safe_subject = validate_safe_identifier(payload.subject_id, "subject_id")
        safe_ds = validate_safe_identifier(payload.dataset_id, "dataset_id") if payload.dataset_id else None
        event = store.consent.withdraw_consent(
            subject_id=safe_subject,
            dataset_id=safe_ds,
            purpose=payload.purpose,
            reason=payload.reason,
        )
        deletion = (
            store.delete_subject_data(safe_subject, dataset_id=safe_ds)
            if payload.delete_existing_data
            else None
        )
        temporal_deletion = (
            t_store.delete_participant_data(safe_subject, dataset_id=safe_ds)
            if payload.delete_existing_data
            else None
        )
        profile_deleted = (
            store.consent.delete_participant_record(safe_subject)
            if payload.delete_participant_profile
            else False
        )
    except (DatasetError, ConsentError) as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="consent_withdrawn",
        outcome="withdrawn",
        client_host=request.client.host if request.client else None,
        details={
            "subject_id": safe_subject,
            "dataset_id": safe_ds or "*",
            "purpose": payload.purpose or "*",
            "consent_id": event["consent_id"],
            "deleted_samples": (deletion["deleted_samples"] if deletion else 0)
            + (temporal_deletion["deleted_samples"] if temporal_deletion else 0),
        },
    )
    return {
        "withdrawal": event,
        "deletion": deletion,
        "temporal_deletion": temporal_deletion,
        "profile_deleted": profile_deleted,
    }


@router.delete(
    "/dataset/{dataset_id}/samples/{sample_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Delete a single dataset sample and its image + manifest landmarks",
)
def delete_dataset_sample(dataset_id: str, sample_id: str, request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    try:
        res = store.delete_sample(dataset_id, sample_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    _get_audit(request).record(
        event_type="dataset_sample_deleted",
        outcome="deleted",
        client_host=request.client.host if request.client else None,
        details=res,
    )
    return {"deleted": res}


@router.delete(
    "/dataset/subjects/{subject_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Delete all stored images, temporal sequences, and derived landmarks for one participant",
)
def delete_subject_samples(
    subject_id: str,
    request: Request,
    dataset_id: str | None = Query(default=None),
    delete_profile: bool = Query(default=False),
) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    t_store = _get_temporal_store(request)
    try:
        res = store.delete_subject_data(subject_id, dataset_id=dataset_id)
        t_res = t_store.delete_participant_data(subject_id, dataset_id=dataset_id)
        profile_deleted = store.consent.delete_participant_record(subject_id) if delete_profile else False
    except (DatasetError, ConsentError) as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    merged = {
        **res,
        "temporal_deleted": t_res,
        "profile_deleted": profile_deleted,
    }
    _get_audit(request).record(
        event_type="dataset_subject_deleted",
        outcome="deleted",
        client_host=request.client.host if request.client else None,
        details={
            "subject_id": subject_id,
            "static_deleted": res["deleted_samples"],
            "temporal_deleted": t_res["deleted_samples"],
            "profile_deleted": profile_deleted,
        },
    )
    return {"deleted": merged}


@router.post(
    "/dataset/retention/purge",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Enforce retention policy by deleting expired dataset samples",
)
def purge_retention(payload: RetentionPurgeRequest, request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    t_store = _get_temporal_store(request)
    try:
        res = store.purge_expired_samples(
            retention_days=payload.retention_days,
            dataset_id=payload.dataset_id,
            dry_run=payload.dry_run,
        )
        t_res = t_store.purge_expired_samples(
            retention_days=payload.retention_days,
            dataset_id=payload.dataset_id,
            dry_run=payload.dry_run,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    out = {**res, "temporal": t_res}
    _get_audit(request).record(
        event_type="dataset_retention_purged",
        outcome="dry_run" if payload.dry_run else "purged",
        client_host=request.client.host if request.client else None,
        details={
            "retention_days": res["retention_days"],
            "static_deleted": res["deleted_samples"],
            "temporal_deleted": t_res["deleted_samples"],
        },
    )
    return out


@router.get(
    "/audit/events",
    tags=["audit"],
    dependencies=[Depends(require_operator_access)],
    summary="Inspect sanitized security audit records and hash-chain integrity",
)
def list_audit_events(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    audit = _get_audit(request)
    valid, total = audit.verify_chain()
    return {
        "chainIntact": valid,
        "totalEvents": total,
        "events": audit.read_events(limit=limit),
    }


@router.post(
    "/dataset/{dataset_id}/train",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Train and evaluate a landmark ML model on a local dataset",
)
def train_dataset(dataset_id: str, payload: TrainRequest, request: Request) -> dict[str, Any]:
    service = request.app.state.service
    settings = request.app.state.settings
    try:
        service.dataset_store.get_dataset_summary(dataset_id)
        outcome = train_landmark_model(
            settings=settings,
            store=service.dataset_store,
            registry=service.registry,
            dataset_id=dataset_id,
            min_test_f1=payload.min_test_f1,
            auto_promote=payload.auto_promote,
        )
        if outcome.get("auto_promoted"):
            service.refresh_registry()
        _get_audit(request).record(
            event_type="model_trained",
            outcome="validated" if outcome.get("validated") else "rejected_gate",
            client_host=request.client.host if request.client else None,
            details={
                "dataset_id": dataset_id,
                "model_id": outcome["model"]["id"],
                "auto_promoted": outcome.get("auto_promoted"),
            },
        )
        return outcome
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    except (ValueError, RegistryError) as exc:
        raise InvalidRequest(str(exc)) from exc


@router.post(
    "/models/{model_id}/promote",
    tags=["models"],
    dependencies=[Depends(require_operator_access)],
    summary="Promote a validated model version (refuses unusable/failed models)",
)
def promote_model(model_id: str, request: Request) -> dict[str, Any]:
    service = request.app.state.service
    try:
        promoted = service.registry.promote(model_id)
        service.refresh_registry()
    except RegistryError as exc:
        raise InvalidRequest(str(exc)) from exc
    _get_audit(request).record(
        event_type="model_promoted",
        outcome="promoted",
        client_host=request.client.host if request.client else None,
        details={"model_id": promoted.id, "model_family": promoted.model_family},
    )
    return {"promoted": promoted.public_info()}


@router.post(
    "/models/rollback",
    tags=["models"],
    dependencies=[Depends(require_operator_access)],
    summary="Roll back a model family to its prior validated version",
)
def rollback_model(payload: RollbackRequest, request: Request) -> dict[str, Any]:
    service = request.app.state.service
    try:
        rolled = service.registry.rollback(payload.model_family)
        service.refresh_registry()
    except RegistryError as exc:
        raise InvalidRequest(str(exc)) from exc
    _get_audit(request).record(
        event_type="model_rolled_back",
        outcome="rolled_back",
        client_host=request.client.host if request.client else None,
        details={"model_family": payload.model_family, "active_model": rolled.id},
    )
    return {"active": rolled.public_info()}


# ---------------------------------------------------------------------------
# Mission 07 — Human Dataset Infrastructure (Operator-Gated)
# ---------------------------------------------------------------------------
@router.post(
    "/dataset/participants",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Enroll a pseudonymous participant without collecting identity documents",
)
def enroll_participant(payload: ParticipantEnrollRequest, request: Request) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        record = t_store.consent.enroll_participant(
            participant_id=payload.participant_id,
            preferred_hand=payload.preferred_hand,
            signer_proficiency=payload.signer_proficiency,
            language_experience=payload.language_experience,
            protocol_version=payload.protocol_version,
        )
    except ConsentError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="participant_enrolled",
        outcome="enrolled",
        client_host=request.client.host if request.client else None,
        details={"participant_id": record["participant_id"], "protocol_version": record["protocol_version"]},
    )
    return {"participant": record}


@router.get(
    "/dataset/participants/{participant_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Inspect pseudonymous participant profile and purpose consent status",
)
def get_participant(participant_id: str, request: Request, dataset_id: str | None = Query(default=None)) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        profile = t_store.consent.get_participant(participant_id)
    except ConsentError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    if profile is None:
        raise ApiError(404, "participant_not_found", f"Participant '{participant_id}' is not enrolled.")
    consent_status = t_store.consent.get_subject_status(participant_id, dataset_id=dataset_id)
    return {"participant": profile, "consent": consent_status}


@router.post(
    "/dataset/consent/grant",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Grant explicit purpose-specific versioned consent for an enrolled participant",
)
def grant_purpose_consent(payload: ConsentGrantRequest, request: Request) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        event = t_store.consent.grant_consent(
            subject_id=payload.subject_id,
            purpose=payload.purpose,
            consent_version=payload.consent_version,
            dataset_id=payload.dataset_id,
            consent_granted=payload.consent_granted,
            allow_reconsent=payload.allow_reconsent,
            require_enrolled=True,
        )
    except ConsentError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="consent_granted",
        outcome="granted",
        client_host=request.client.host if request.client else None,
        details={
            "subject_id": payload.subject_id,
            "purpose": event["purpose"],
            "consent_version": event["consent_version"],
            "consent_id": event["consent_id"],
        },
    )
    return {"consent": event}


@router.post(
    "/dataset/sessions",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Create a consent-verified temporal recording session",
)
def create_recording_session(payload: SessionCreateRequest, request: Request) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        session = t_store.create_session(
            dataset_id=payload.dataset_id,
            participant_id=payload.participant_id,
            vocabulary_id=payload.vocabulary_id,
            sign_language=payload.sign_language,
            language_variety=payload.language_variety,
            consent_purpose=payload.consent_purpose,
            protocol_version=payload.protocol_version,
            recording_metadata=payload.recording_metadata,
            session_id=payload.session_id,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="recording_session_created",
        outcome="created",
        client_host=request.client.host if request.client else None,
        details={
            "dataset_id": session["dataset_id"],
            "session_id": session["session_id"],
            "participant_id": session["participant_id"],
            "sign_language": session["sign_language"],
            "consent_id": session["consent_id"],
        },
    )
    return {"session": session}


@router.post(
    "/dataset/sessions/{session_id}/complete",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Complete or abort a recording session and lock its quality summary",
)
def complete_recording_session(session_id: str, payload: SessionCompleteRequest, request: Request) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        session = t_store.complete_session(
            dataset_id=payload.dataset_id,
            session_id=session_id,
            status=payload.status,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="recording_session_completed",
        outcome=session["status"],
        client_host=request.client.host if request.client else None,
        details={
            "dataset_id": session["dataset_id"],
            "session_id": session["session_id"],
            "sample_count": session["sample_count"],
        },
    )
    return {"session": session}


@router.get(
    "/dataset/sessions/{session_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Inspect a recording session",
)
def get_recording_session(
    session_id: str,
    request: Request,
    dataset_id: str = Query(min_length=1, max_length=64),
) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        session = t_store.get_session(dataset_id, session_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    if session is None:
        raise ApiError(404, "session_not_found", f"Session '{session_id}' not found in '{dataset_id}'.")
    return {"session": session}


@router.post(
    "/dataset/temporal/samples",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Record a consent-verified, quality-validated multi-hand temporal sample",
)
def add_temporal_sample(payload: TemporalSampleCreateRequest, request: Request) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        record = t_store.add_temporal_sample(
            dataset_id=payload.dataset_id,
            session_id=payload.session_id,
            participant_id=payload.participant_id,
            sign_id=payload.sign_id,
            frames=payload.frames,
            vocabulary_id=payload.vocabulary_id,
            sign_language=payload.sign_language,
            language_variety=payload.language_variety,
            consent_purpose=payload.consent_purpose,
            capture_protocol_version=payload.capture_protocol_version,
            sample_id=payload.sample_id,
            two_hands_required=payload.two_hands_required,
            allow_duplicate_sequence=payload.allow_duplicate_sequence,
            recording_metadata=payload.recording_metadata,
        )
    except DatasetError as exc:
        _get_audit(request).record(
            event_type="temporal_sample_capture",
            outcome=f"rejected_{exc.code}",
            client_host=request.client.host if request.client else None,
            details={"dataset_id": payload.dataset_id, "participant_id": payload.participant_id, "code": exc.code},
        )
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="temporal_sample_capture",
        outcome="saved",
        client_host=request.client.host if request.client else None,
        details={
            "dataset_id": record["dataset_id"],
            "sample_id": record["sample_id"],
            "participant_id": record["participant_id"],
            "consent_id": record["consent_id"],
            "quality_status": record["quality"]["status"],
        },
    )
    return {"sample": record}


@router.get(
    "/dataset/temporal/{dataset_id}/samples/{sample_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Inspect a temporal sample record",
)
def get_temporal_sample(
    dataset_id: str,
    sample_id: str,
    request: Request,
    include_frames: bool = Query(default=False),
) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        sample = t_store.get_sample(dataset_id, sample_id, include_frames=include_frames)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    return {"sample": sample}


@router.delete(
    "/dataset/temporal/{dataset_id}/samples/{sample_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Delete a temporal sample and its multi-hand landmark sequence payload",
)
def delete_temporal_sample(dataset_id: str, sample_id: str, request: Request) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        res = t_store.delete_sample(dataset_id, sample_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    _get_audit(request).record(
        event_type="temporal_sample_deleted",
        outcome="deleted",
        client_host=request.client.host if request.client else None,
        details=res,
    )
    return {"deleted": res}


@router.post(
    "/dataset/temporal/{dataset_id}/samples/{sample_id}/annotate",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Advance human annotation and independent ground-truth verification workflow",
)
def annotate_temporal_sample(
    dataset_id: str,
    sample_id: str,
    payload: SampleAnnotateRequest,
    request: Request,
) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        updated = t_store.annotate_sample(
            dataset_id=dataset_id,
            sample_id=sample_id,
            target_status=payload.target_status,
            source=payload.source,
            annotator_id=payload.annotator_id,
            verifier_id=payload.verifier_id,
            target_sign_id=payload.target_sign_id,
            sign_language=payload.sign_language,
            language_variety=payload.language_variety,
            dominant_hand=payload.dominant_hand,
            handedness_mode=payload.handedness_mode,
            movement_required=payload.movement_required,
            orientation_required=payload.orientation_required,
            facial_body_context_required=payload.facial_body_context_required,
            start_frame=payload.start_frame,
            end_frame=payload.end_frame,
            rejection_reason=payload.rejection_reason,
            annotation_protocol_version=payload.annotation_protocol_version,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="temporal_sample_annotated",
        outcome=updated["annotation"]["status"],
        client_host=request.client.host if request.client else None,
        details={
            "dataset_id": dataset_id,
            "sample_id": sample_id,
            "annotation_status": updated["annotation"]["status"],
        },
    )
    return {"sample": updated}


@router.post(
    "/dataset/temporal/{dataset_id}/split",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Generate reproducible participant-independent split & leakage audit report",
)
def split_temporal_dataset(
    dataset_id: str,
    payload: ParticipantSplitRequest,
    request: Request,
) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    try:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        all_samples = t_store.load_samples(safe_ds)
        filtered = [
            s
            for s in all_samples
            if s.get("quality", {}).get("status") != "rejected"
            and s.get("annotation", {}).get("status") != "rejected"
            and (not payload.require_accepted_annotation or s.get("annotation", {}).get("status") == "accepted")
        ]
        result = split_participant_dataset(
            filtered,
            dataset_version=payload.dataset_version,
            train_ratio=payload.train_ratio,
            val_ratio=payload.val_ratio,
            test_ratio=payload.test_ratio,
            seed=payload.seed,
            include_val=payload.include_val,
            include_test=payload.include_test,
            allow_diagnostic_only=payload.allow_diagnostic_only,
        )
    except InsufficientParticipantsError as exc:
        raise ApiError(422, "insufficient_participants", exc.diagnostics["reason"]) from exc
    except (DatasetError, ValueError) as exc:
        raise InvalidRequest(str(exc)) from exc

    sanitized = {k: v for k, v in result.items() if k != "splits"}
    _get_audit(request).record(
        event_type="temporal_dataset_split",
        outcome=sanitized["status"],
        client_host=request.client.host if request.client else None,
        details={"dataset_id": safe_ds, "test_split_created": sanitized["test_split_created"]},
    )
    return {"split": sanitized}


@router.post(
    "/dataset/temporal/{dataset_id}/versions",
    status_code=201,
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Create an immutable dataset version manifest with integrity hashes",
)
def create_temporal_dataset_version(
    dataset_id: str,
    payload: DatasetVersionCreateRequest,
    request: Request,
) -> dict[str, Any]:
    vm = _get_version_manager(request)
    try:
        manifest = vm.create_version(
            dataset_id=dataset_id,
            version_id=payload.version_id,
            parent_version_id=payload.parent_version_id,
            require_accepted_annotation=payload.require_accepted_annotation,
            include_split=payload.include_split,
            split_seed=payload.split_seed,
            train_ratio=payload.train_ratio,
            val_ratio=payload.val_ratio,
            test_ratio=payload.test_ratio,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="dataset_version_created",
        outcome="created",
        client_host=request.client.host if request.client else None,
        details={
            "dataset_id": dataset_id,
            "version_id": manifest["version_id"],
            "sample_count": manifest["sample_count"],
        },
    )
    return {"version": manifest}


@router.get(
    "/dataset/temporal/{dataset_id}/versions/{version_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Inspect immutable dataset version and verify consent/deletion validity",
)
def get_temporal_dataset_version(dataset_id: str, version_id: str, request: Request) -> dict[str, Any]:
    vm = _get_version_manager(request)
    try:
        return vm.get_version_and_validate(dataset_id, version_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc


@router.get(
    "/dataset/temporal/{dataset_id}/evaluation-ready",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Prepare Mission 08 evaluation readiness manifest without model training",
)
def get_evaluation_readiness(
    dataset_id: str,
    request: Request,
    version_id: str | None = Query(default=None),
) -> dict[str, Any]:
    t_store = _get_temporal_store(request)
    vm = _get_version_manager(request)
    try:
        return build_evaluation_readiness_manifest(
            temporal_store=t_store,
            version_manager=vm,
            dataset_id=dataset_id,
            version_id=version_id,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
