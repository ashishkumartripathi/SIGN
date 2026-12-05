"""Immutable dataset version manifests, integrity hashing, and consent-withdrawal invalidation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .consent import ConsentError, ConsentLedger
from .quality import ANNOTATION_PROTOCOL_VERSION, QUALITY_CHECK_VERSION
from .splitting import InsufficientParticipantsError, split_participant_dataset
from .store import DatasetError, validate_safe_identifier
from .temporal_store import DATASET_TOOL_VERSION, HumanTemporalDatasetStore

CONSENT_POLICY_VERSION = "2026-12-mission07-v1"
VOCABULARY_VERSION = "signary_19_ref_v1_unvalidated"


class DatasetVersionManager:
    """Creates immutable versioned dataset manifests and enforces distribution validity."""

    def __init__(
        self,
        data_dir: Path,
        temporal_store: HumanTemporalDatasetStore,
        consent_ledger: ConsentLedger | None = None,
    ) -> None:
        self.versions_root = (Path(data_dir) / "temporal" / "versions").resolve()
        self.temporal_store = temporal_store
        self.consent = consent_ledger or temporal_store.consent

    def _dataset_versions_dir(self, dataset_id: str) -> Path:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        target = (self.versions_root / safe_ds).resolve()
        if not target.is_relative_to(self.versions_root):
            raise DatasetError("invalid_path", "Unsafe version path rejected.", 400)
        return target

    def _version_path(self, dataset_id: str, version_id: str) -> Path:
        safe_ver = validate_safe_identifier(version_id, "version_id")
        ds_dir = self._dataset_versions_dir(dataset_id)
        target = (ds_dir / f"{safe_ver}.json").resolve()
        if not target.is_relative_to(ds_dir):
            raise DatasetError("invalid_path", "Unsafe version manifest path rejected.", 400)
        return target

    @staticmethod
    def _sha256_canonical(payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def list_versions(self, dataset_id: str) -> list[dict[str, Any]]:
        ds_dir = self._dataset_versions_dir(dataset_id)
        if not ds_dir.exists():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(ds_dir.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append(
                {
                    "version_id": data["version_id"],
                    "dataset_id": data["dataset_id"],
                    "parent_version_id": data.get("parent_version_id"),
                    "sample_count": data.get("sample_count", 0),
                    "created_at": data.get("created_at"),
                    "content_sha256": data.get("content_sha256"),
                }
            )
        return items

    def create_version(
        self,
        *,
        dataset_id: str,
        version_id: str,
        parent_version_id: str | None = None,
        require_accepted_annotation: bool = True,
        vocabulary_version: str = VOCABULARY_VERSION,
        annotation_protocol_version: str = ANNOTATION_PROTOCOL_VERSION,
        consent_policy_version: str = CONSENT_POLICY_VERSION,
        quality_check_version: str = QUALITY_CHECK_VERSION,
        include_split: bool = False,
        split_seed: int = 42,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> dict[str, Any]:
        """Mint a new immutable dataset version manifest (never mutates existing versions)."""
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_ver = validate_safe_identifier(version_id, "version_id")
        ver_path = self._version_path(safe_ds, safe_ver)

        if ver_path.exists():
            raise DatasetError(
                "version_already_exists",
                f"Dataset version '{safe_ver}' already exists and is immutable; create a new version ID instead.",
                409,
            )

        if parent_version_id is not None:
            safe_parent = validate_safe_identifier(parent_version_id, "parent_version_id")
            if not self._version_path(safe_ds, safe_parent).exists():
                raise DatasetError(
                    "parent_version_not_found",
                    f"Parent version '{safe_parent}' does not exist in dataset '{safe_ds}'.",
                    404,
                )
        else:
            safe_parent = None

        all_samples = self.temporal_store.load_samples(safe_ds)
        eligible: list[dict[str, Any]] = []
        for s in all_samples:
            q_status = s.get("quality", {}).get("status")
            ann_status = s.get("annotation", {}).get("status")
            if q_status == "rejected" or ann_status == "rejected":
                continue
            if require_accepted_annotation and ann_status != "accepted":
                continue
            # Ensure active non-withdrawn consent at version minting time
            try:
                self.consent.verify_active_purpose_consent(
                    subject_id=s["participant_id"],
                    purpose=s["consent_purpose"],
                    dataset_id=safe_ds,
                    require_enrolled=True,
                )
            except ConsentError:
                continue
            eligible.append(s)

        if not eligible:
            raise DatasetError(
                "no_eligible_samples",
                "Cannot create dataset version: zero eligible consented samples matched filter.",
                422,
            )

        eligible_sorted = sorted(eligible, key=lambda r: r["sample_id"])
        sample_ids = [r["sample_id"] for r in eligible_sorted]

        # Build zero-PII provenance digest input
        digest_rows = [
            {
                "sample_id": r["sample_id"],
                "sequence_sha256": r["sequence_sha256"],
                "consent_id": r["consent_id"],
                "consent_purpose": r["consent_purpose"],
                "consent_version": r["consent_version"],
                "annotation_status": r["annotation"]["status"],
            }
            for r in eligible_sorted
        ]
        content_sha256 = self._sha256_canonical(digest_rows)

        consent_provenance = {
            r["sample_id"]: {
                "consent_id": r["consent_id"],
                "consent_purpose": r["consent_purpose"],
                "consent_version": r["consent_version"],
            }
            for r in eligible_sorted
        }

        split_manifest: dict[str, Any] | None = None
        if include_split:
            try:
                raw_split = split_participant_dataset(
                    eligible_sorted,
                    dataset_version=safe_ver,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    seed=split_seed,
                    include_val=True,
                    include_test=True,
                    allow_diagnostic_only=True,
                )
                split_manifest = {
                    k: v
                    for k, v in raw_split.items()
                    if k != "splits"  # Store IDs & distributions, never raw sample payloads
                }
            except InsufficientParticipantsError as exc:
                split_manifest = exc.diagnostics

        core_manifest = {
            "version_id": safe_ver,
            "dataset_id": safe_ds,
            "parent_version_id": safe_parent,
            "included_sample_ids": sample_ids,
            "sample_count": len(sample_ids),
            "vocabulary_version": vocabulary_version,
            "annotation_protocol_version": annotation_protocol_version,
            "consent_policy_version": consent_policy_version,
            "quality_check_version": quality_check_version,
            "split_config": split_manifest,
            "consent_provenance": consent_provenance,
            "content_sha256": content_sha256,
            "tool_version": DATASET_TOOL_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "privacy_note": (
                "Manifest contains pseudonymous sample & consent references only (no raw images, names, or landmark coordinates). "
                "Withdrawing participant consent or deleting included samples invalidates distribution of this version."
            ),
        }
        core_manifest["manifest_sha256"] = self._sha256_canonical(core_manifest)

        ver_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ver_path, "x", encoding="utf-8") as f:
            f.write(json.dumps(core_manifest, indent=2))
        return core_manifest

    def get_version_and_validate(self, dataset_id: str, version_id: str) -> dict[str, Any]:
        """Load version manifest and verify integrity + absence of deleted/withdrawn samples."""
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_ver = validate_safe_identifier(version_id, "version_id")
        ver_path = self._version_path(safe_ds, safe_ver)
        if not ver_path.exists():
            raise DatasetError("version_not_found", f"Dataset version '{safe_ver}' not found in '{safe_ds}'.", 404)

        manifest = json.loads(ver_path.read_text(encoding="utf-8"))
        recorded_manifest_hash = manifest.get("manifest_sha256")
        check_copy = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        computed_manifest_hash = self._sha256_canonical(check_copy)
        integrity_ok = bool(recorded_manifest_hash and recorded_manifest_hash == computed_manifest_hash)

        active_samples = {r["sample_id"]: r for r in self.temporal_store.load_samples(safe_ds)}
        included_ids: list[str] = list(manifest.get("included_sample_ids") or [])
        missing_sample_ids: list[str] = []
        withdrawn_sample_ids: list[str] = []
        hash_mismatch_ids: list[str] = []

        digest_rows_now: list[dict[str, Any]] = []
        for sid in included_ids:
            sample = active_samples.get(sid)
            if sample is None:
                missing_sample_ids.append(sid)
                continue
            try:
                self.consent.verify_active_purpose_consent(
                    subject_id=sample["participant_id"],
                    purpose=sample["consent_purpose"],
                    dataset_id=safe_ds,
                    require_enrolled=True,
                )
            except ConsentError:
                withdrawn_sample_ids.append(sid)
                continue

            digest_rows_now.append(
                {
                    "sample_id": sample["sample_id"],
                    "sequence_sha256": sample["sequence_sha256"],
                    "consent_id": sample["consent_id"],
                    "consent_purpose": sample["consent_purpose"],
                    "consent_version": sample["consent_version"],
                    "annotation_status": sample["annotation"]["status"],
                }
            )

        content_matches = False
        if not missing_sample_ids and not withdrawn_sample_ids:
            content_matches = self._sha256_canonical(digest_rows_now) == manifest.get("content_sha256")
            if not content_matches:
                hash_mismatch_ids = included_ids

        distribution_allowed = (
            integrity_ok
            and not missing_sample_ids
            and not withdrawn_sample_ids
            and not hash_mismatch_ids
            and content_matches
        )

        reasons: list[str] = []
        if not integrity_ok:
            reasons.append("manifest_integrity_mismatch")
        if missing_sample_ids:
            reasons.append(f"deleted_samples:{len(missing_sample_ids)}")
        if withdrawn_sample_ids:
            reasons.append(f"withdrawn_consent_samples:{len(withdrawn_sample_ids)}")
        if hash_mismatch_ids:
            reasons.append("sample_content_hash_mismatch")

        return {
            "manifest": manifest,
            "validation": {
                "distribution_allowed": distribution_allowed,
                "status": "valid" if distribution_allowed else "invalidated",
                "integrity_ok": integrity_ok,
                "content_matches": content_matches,
                "missing_sample_ids": missing_sample_ids,
                "withdrawn_sample_ids": withdrawn_sample_ids,
                "reasons": reasons,
                "limitation_note": (
                    "Invalidating a version blocks further distribution of this manifest but does not automatically erase offline backups or weights inside previously trained models."
                ),
            },
        }
