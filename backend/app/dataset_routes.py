"""Operator-gated dataset collection, training, and model administration routes."""

from __future__ import annotations

import hmac
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .dataset.consent import ConsentError
from .dataset.store import DatasetError, validate_safe_identifier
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
    reason: str = Field(default="participant_request", min_length=1, max_length=128)
    delete_existing_data: bool = True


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
    try:
        safe_subject = validate_safe_identifier(payload.subject_id, "subject_id")
        safe_ds = validate_safe_identifier(payload.dataset_id, "dataset_id") if payload.dataset_id else None
        event = store.consent.withdraw_consent(
            subject_id=safe_subject,
            dataset_id=safe_ds,
            reason=payload.reason,
        )
        deletion = (
            store.delete_subject_data(safe_subject, dataset_id=safe_ds)
            if payload.delete_existing_data
            else None
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc

    _get_audit(request).record(
        event_type="consent_withdrawn",
        outcome="withdrawn",
        client_host=request.client.host if request.client else None,
        details={
            "subject_id": safe_subject,
            "dataset_id": safe_ds or "*",
            "consent_id": event["consent_id"],
            "deleted_samples": deletion["deleted_samples"] if deletion else 0,
        },
    )
    return {"withdrawal": event, "deletion": deletion}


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
    summary="Delete all stored images and derived landmarks for one participant",
)
def delete_subject_samples(
    subject_id: str,
    request: Request,
    dataset_id: str | None = Query(default=None),
) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    try:
        res = store.delete_subject_data(subject_id, dataset_id=dataset_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    _get_audit(request).record(
        event_type="dataset_subject_deleted",
        outcome="deleted",
        client_host=request.client.host if request.client else None,
        details=res,
    )
    return {"deleted": res}


@router.post(
    "/dataset/retention/purge",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Enforce retention policy by deleting expired dataset samples",
)
def purge_retention(payload: RetentionPurgeRequest, request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    try:
        res = store.purge_expired_samples(
            retention_days=payload.retention_days,
            dataset_id=payload.dataset_id,
            dry_run=payload.dry_run,
        )
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    _get_audit(request).record(
        event_type="dataset_retention_purged",
        outcome="dry_run" if payload.dry_run else "purged",
        client_host=request.client.host if request.client else None,
        details=res,
    )
    return res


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
