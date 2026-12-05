"""Mission 08 evaluation readiness interface for verified human temporal sign datasets."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .consent import ConsentError
from .store import DatasetError, validate_safe_identifier
from .temporal_store import HumanTemporalDatasetStore
from .versioning import DatasetVersionManager


def build_evaluation_readiness_manifest(
    *,
    temporal_store: HumanTemporalDatasetStore,
    version_manager: DatasetVersionManager,
    dataset_id: str,
    version_id: str | None = None,
) -> dict[str, Any]:
    """Prepare structured evaluation inputs & condition slices for Mission 08 without training."""
    safe_ds = validate_safe_identifier(dataset_id, "dataset_id")

    version_check: dict[str, Any] | None = None
    allowed_ids: set[str] | None = None
    if version_id is not None:
        version_check = version_manager.get_version_and_validate(safe_ds, version_id)
        if not version_check["validation"]["distribution_allowed"]:
            raise DatasetError(
                "version_invalidated",
                f"Dataset version '{version_id}' is invalidated ({version_check['validation']['reasons']}) and cannot be used for evaluation.",
                409,
            )
        allowed_ids = set(version_check["manifest"]["included_sample_ids"])

    all_samples = temporal_store.load_samples(safe_ds)
    eval_items: list[dict[str, Any]] = []
    participants: set[str] = set()
    languages: Counter[str] = Counter()
    lighting_slices: Counter[str] = Counter()
    background_slices: Counter[str] = Counter()
    distance_slices: Counter[str] = Counter()
    handedness_modes: Counter[str] = Counter()

    for sample in all_samples:
        sid = sample["sample_id"]
        if allowed_ids is not None and sid not in allowed_ids:
            continue
        if sample.get("quality", {}).get("status") != "accepted":
            continue
        ann = sample.get("annotation", {})
        if ann.get("status") != "accepted":
            continue
        try:
            temporal_store.consent.verify_active_purpose_consent(
                subject_id=sample["participant_id"],
                purpose=sample["consent_purpose"],
                dataset_id=safe_ds,
                require_enrolled=True,
            )
        except ConsentError:
            continue

        pid = sample["participant_id"]
        participants.add(pid)
        sign_lang = str(ann.get("sign_language") or sample.get("sign_language") or "UNKNOWN")
        languages[sign_lang] += 1

        meta = sample.get("provenance", {}).get("recording_metadata", {})
        lighting = str(meta.get("lighting") or "unspecified")
        background = str(meta.get("background") or "unspecified")
        distance = str(meta.get("distance_tag") or "unspecified")
        h_mode = str(ann.get("handedness_mode") or "single_hand")

        lighting_slices[lighting] += 1
        background_slices[background] += 1
        distance_slices[distance] += 1
        handedness_modes[h_mode] += 1

        eval_items.append(
            {
                "sample_id": sid,
                "participant_id": pid,
                "session_id": sample["session_id"],
                "ground_truth_sign_id": ann["target_sign_id"],
                "sign_language": sign_lang,
                "language_variety": ann.get("language_variety"),
                "handedness_mode": h_mode,
                "frame_count": sample["sequence_timestamps"]["frame_count"],
                "duration_ms": sample["sequence_timestamps"]["duration_ms"],
                "sequence_sha256": sample["sequence_sha256"],
                "consent_id": sample["consent_id"],
                "slices": {
                    "lighting": lighting,
                    "background": background,
                    "distance_tag": distance,
                },
            }
        )

    return {
        "dataset_id": safe_ds,
        "version_id": version_id,
        "ready_for_evaluation": len(eval_items) > 0 and len(participants) >= 2,
        "verified_accepted_sample_count": len(eval_items),
        "participant_count": len(participants),
        "supported_metric_contract": [
            "per_class_precision",
            "per_class_recall",
            "macro_f1",
            "confusion_matrix",
            "rejection_rate",
            "false_recognition_rate",
            "temporal_stability",
            "latency_ms",
            "participant_wise_performance",
            "recording_condition_slices",
        ],
        "condition_slices": {
            "sign_languages": dict(sorted(languages.items())),
            "lighting": dict(sorted(lighting_slices.items())),
            "background": dict(sorted(background_slices.items())),
            "distance_tag": dict(sorted(distance_slices.items())),
            "handedness_modes": dict(sorted(handedness_modes.items())),
        },
        "items": eval_items,
        "notice": (
            "Evaluation readiness manifest prepared without model training or fabricated accuracy numbers. "
            "Synthetic test fixtures must never be reported as human signer evaluation results."
        ),
    }
