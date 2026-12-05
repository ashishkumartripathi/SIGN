"""Operator-gated dataset collection, training, and model administration routes."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from .dataset.store import DatasetError
from .errors import ApiError, ConflictError, Forbidden, InvalidRequest, safe_detail
from .model_registry import RegistryError
from .vision.imageops import decode_base64_image, decode_rgb
from training.train_landmark import train_landmark_model

router = APIRouter()

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def require_operator_access(request: Request) -> None:
    """Enforce dataset capture enablement + loopback or operator token boundary."""
    settings = request.app.state.settings
    if not settings.enable_data_capture:
        raise Forbidden(
            code="dataset_capture_disabled",
            message="Dataset collection and model administration endpoints are disabled (SIGNARY_ENABLE_DATA_CAPTURE=false).",
        )

    client_host = request.client.host if request.client else ""
    configured_token = (settings.operator_token or "").strip()

    if configured_token:
        auth = request.headers.get("authorization", "")
        scheme, _, token = auth.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(), configured_token):
            raise Forbidden(
                code="operator_auth_required",
                message="Valid operator bearer token is required for dataset and model administration.",
                internal=f"rejected host={client_host}",
            )
        return

    if client_host not in _LOOPBACK_HOSTS:
        raise Forbidden(
            code="operator_auth_required",
            message="Non-local access to dataset and model administration requires SIGNARY_OPERATOR_TOKEN.",
            internal=f"rejected remote host={client_host}",
        )


class SampleCaptureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(default="local_custom", min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    subject_id: str = Field(default="local_user", min_length=1, max_length=64)
    session_id: str = Field(default="session_1", min_length=1, max_length=64)
    consent_granted: bool = False
    allow_duplicates: bool = False
    image_base64: str = Field(min_length=32)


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
    return {"datasets": store.list_datasets()}


@router.get(
    "/dataset/{dataset_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Get dataset summary (operator-gated)",
)
def get_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
    store = request.app.state.service.dataset_store
    try:
        return store.get_dataset_summary(dataset_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc


@router.delete(
    "/dataset/{dataset_id}",
    tags=["dataset"],
    dependencies=[Depends(require_operator_access)],
    summary="Erase a captured dataset (operator-gated, requires confirmation)",
)
def delete_dataset(dataset_id: str, request: Request, confirm: str | None = None) -> dict[str, Any]:
    """Permanently remove a dataset and every sample image it holds.

    Erasure requires ``?confirm=<dataset_id>`` so a stray DELETE cannot destroy
    captured data. This is the counterpart to the consent gate on capture: consent
    that cannot be withdrawn is not consent.
    """
    store = request.app.state.service.dataset_store
    if confirm != dataset_id:
        raise InvalidRequest(
            "Permanently deleting a dataset requires the query parameter "
            f"?confirm={dataset_id}.",
        )
    try:
        return store.delete_dataset(dataset_id)
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc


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
        )
        return {"saved": saved}
    except DatasetError as exc:
        if exc.status_code == 409:
            raise ConflictError(code=exc.code, message=exc.message) from exc
        raise ApiError(exc.status_code, exc.code, exc.message) from exc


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
        return outcome
    except DatasetError as exc:
        raise ApiError(exc.status_code, exc.code, exc.message) from exc
    except (ValueError, RegistryError) as exc:
        raise InvalidRequest(safe_detail(exc), internal=str(exc)) from exc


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
        return {"promoted": promoted.public_info()}
    except RegistryError as exc:
        # Registry messages can embed artifact paths; keep them in the log only.
        raise InvalidRequest(safe_detail(exc), internal=str(exc)) from exc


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
        return {"active": rolled.public_info()}
    except RegistryError as exc:
        # Registry messages can embed artifact paths; keep them in the log only.
        raise InvalidRequest(safe_detail(exc), internal=str(exc)) from exc
