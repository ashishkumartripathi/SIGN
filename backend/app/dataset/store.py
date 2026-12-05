"""Consent-gated local dataset collection, sample validation, and duplicate detection."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import Settings
from ..vision.hand_detector import HandDetector
from ..vision.landmark_features import LandmarkValidationError, extract_landmark_features
from .consent import ConsentError, ConsentLedger

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class DatasetError(ValueError):
    """Raised when dataset validation, consent, or path safety checks fail."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_safe_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not SAFE_ID_RE.match(value):
        raise DatasetError(
            "invalid_identifier",
            f"'{field_name}' must match [a-zA-Z0-9_-] (1..64 chars).",
            400,
        )
    return value


class DatasetStore:
    """Manages local consent-gated sample capture, validation, and manifest storage."""

    def __init__(self, settings: Settings, hand_detector: HandDetector) -> None:
        self.settings = settings
        self.raw_root = (settings.data_dir / "raw").resolve()
        self.hand_detector = hand_detector
        self.consent = ConsentLedger(settings.data_dir)
        self._lock = threading.Lock()

    def _dataset_dir(self, dataset_id: str) -> Path:
        safe_id = validate_safe_identifier(dataset_id, "dataset_id")
        target = (self.raw_root / safe_id).resolve()
        if not target.is_relative_to(self.raw_root):
            raise DatasetError("invalid_path", "Path traversal rejected.", 400)
        return target

    def _manifest_path(self, dataset_id: str) -> Path:
        return self._dataset_dir(dataset_id) / "manifest.jsonl"

    def list_datasets(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not self.raw_root.exists():
            return results
        for child in sorted(self.raw_root.iterdir()):
            if child.is_dir() and SAFE_ID_RE.match(child.name):
                results.append(self.get_dataset_summary(child.name))
        return results

    def get_dataset_summary(self, dataset_id: str) -> dict[str, Any]:
        ds_dir = self._dataset_dir(dataset_id)
        manifest = self._manifest_path(dataset_id)
        class_counts: dict[str, int] = {}
        subjects: set[str] = set()
        samples: list[dict[str, Any]] = []

        if manifest.exists():
            with open(manifest, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    lbl = rec["label"]
                    class_counts[lbl] = class_counts.get(lbl, 0) + 1
                    subjects.add(rec.get("subject_id", "default"))
                    samples.append(rec)

        return {
            "dataset_id": dataset_id,
            "path_exists": ds_dir.exists(),
            "total_samples": len(samples),
            "class_counts": dict(sorted(class_counts.items())),
            "subject_count": len(subjects),
            "recent_samples": [
                {
                    "sample_id": s["sample_id"],
                    "label": s["label"],
                    "subject_id": s.get("subject_id", "default"),
                    "handedness": s.get("handedness"),
                    "created_at": s["created_at"],
                }
                for s in samples[-12:][::-1]
            ],
        }

    def add_sample(
        self,
        *,
        dataset_id: str,
        label: str,
        rgb: np.ndarray,
        consent_granted: bool,
        subject_id: str = "local_user",
        session_id: str = "session_1",
        allow_duplicates: bool = False,
        lighting: str | None = None,
        background: str | None = None,
        distance_tag: str | None = None,
        consent_purpose: str = "landmark_training",
        consent_version: str = "1.0",
        allow_reconsent: bool = False,
    ) -> dict[str, Any]:
        """Validate hand presence, consent, duplicates, and persist a local sample."""
        if not consent_granted:
            raise DatasetError(
                "consent_required",
                "Explicit user consent is required before saving any sample locally.",
                403,
            )

        safe_dataset = validate_safe_identifier(dataset_id, "dataset_id")
        safe_label = validate_safe_identifier(label, "label")
        safe_subject = validate_safe_identifier(subject_id, "subject_id")
        safe_session = validate_safe_identifier(session_id, "session_id")
        safe_lighting = validate_safe_identifier(lighting, "lighting") if lighting else None
        safe_background = validate_safe_identifier(background, "background") if background else None
        safe_distance = validate_safe_identifier(distance_tag, "distance_tag") if distance_tag else None

        # Pre-check consent withdrawal before decoding/persisting any frame
        status_now = self.consent.get_subject_status(safe_subject, dataset_id=safe_dataset)
        if status_now["withdrawn"] and not allow_reconsent:
            raise DatasetError(
                "consent_withdrawn",
                f"Consent for participant '{safe_subject}' was withdrawn; sample capture is blocked.",
                403,
            )

        obs = self.hand_detector.detect(rgb)
        if not obs.present or obs.landmarks is None:
            raise DatasetError(
                "sample_validation_failed",
                "Sample rejected: no valid hand detected.",
                422,
            )
        if obs.too_small:
            raise DatasetError(
                "sample_too_small",
                "Sample rejected: hand is too small in the frame.",
                422,
            )

        height, width = rgb.shape[:2]
        aspect_ratio = width / max(1, height)
        try:
            feats = extract_landmark_features(
                obs.landmarks,
                handedness=obs.handedness or "Right",
                aspect_ratio=aspect_ratio,
            )
        except LandmarkValidationError as exc:
            raise DatasetError("sample_validation_failed", str(exc), 422) from exc

        if feats.edge_clipped:
            raise DatasetError(
                "sample_edge_clipped",
                "Sample rejected: hand landmarks are clipped against the frame border. Center your hand and retry.",
                422,
            )

        self.raw_root.mkdir(parents=True, exist_ok=True)
        ds_dir = self._dataset_dir(safe_dataset)
        label_dir = ds_dir / safe_label
        label_dir.mkdir(parents=True, exist_ok=True)

        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        png_bytes = buf.getvalue()
        image_sha256 = hashlib.sha256(png_bytes).hexdigest()

        feature_vec = feats.feature_vector.tolist()
        canonical_flat = feats.canonical_coords.reshape(-1)

        manifest_path = self._manifest_path(safe_dataset)
        if not allow_duplicates and manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("image_sha256") == image_sha256:
                        raise DatasetError(
                            "duplicate_image",
                            "Exact duplicate image already exists in this dataset.",
                            409,
                        )
                    if rec.get("label") == safe_label and "feature_vector" in rec:
                        prev_canon = np.asarray(rec["feature_vector"][:63], dtype=np.float32)
                        pose_dist = float(
                            np.linalg.norm(canonical_flat - prev_canon) / np.sqrt(63.0)
                        )
                        if pose_dist < 0.025:
                            raise DatasetError(
                                "near_duplicate_pose",
                                "Near-identical hand pose already captured for this label. Vary angle or distance slightly.",
                                409,
                            )

        sample_id = f"{safe_label}_{uuid.uuid4().hex[:12]}"
        img_rel = Path(safe_label) / f"{sample_id}.png"
        img_abs = (ds_dir / img_rel).resolve()
        if not img_abs.is_relative_to(ds_dir):
            raise DatasetError("invalid_path", "Path safety check failed.", 400)

        try:
            consent_ev = self.consent.verify_and_record_capture_consent(
                subject_id=safe_subject,
                dataset_id=safe_dataset,
                consent_granted=consent_granted,
                purpose=consent_purpose,
                consent_version=consent_version,
                allow_reconsent=allow_reconsent,
            )
        except ConsentError as exc:
            raise DatasetError(exc.code, exc.message, exc.status_code) from exc

        with open(img_abs, "wb") as f:
            f.write(png_bytes)

        record = {
            "sample_id": sample_id,
            "dataset_id": safe_dataset,
            "label": safe_label,
            "subject_id": safe_subject,
            "session_id": safe_session,
            "handedness": feats.handedness,
            "consent_granted": True,
            "consent_id": consent_ev["consent_id"],
            "consent_purpose": consent_ev["purpose"],
            "consent_version": consent_ev["consent_version"],
            "image_path": str(img_rel).replace("\\", "/"),
            "image_sha256": image_sha256,
            "width": int(width),
            "height": int(height),
            "aspect_ratio": round(aspect_ratio, 6),
            "lighting": safe_lighting,
            "background": safe_background,
            "distance_tag": safe_distance,
            "feature_vector": [round(float(v), 6) for v in feature_vec],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock, open(manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        return {
            "sample_id": sample_id,
            "dataset_id": safe_dataset,
            "label": safe_label,
            "handedness": feats.handedness,
            "consent_id": consent_ev["consent_id"],
            "consent_purpose": consent_ev["purpose"],
            "image_sha256": image_sha256,
            "created_at": record["created_at"],
        }

    def _rewrite_manifest_atomic(self, manifest_path: Path, records: list[dict[str, Any]]) -> None:
        tmp_path = manifest_path.with_suffix(".jsonl.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp_path, manifest_path)

    def _remove_image_if_safe(self, ds_dir: Path, rel_path: str | None) -> bool:
        if not rel_path:
            return False
        candidate = (ds_dir / rel_path).resolve()
        if not candidate.is_relative_to(ds_dir):
            raise DatasetError("invalid_path", "Unsafe image path rejected during deletion.", 400)
        if candidate.is_file():
            candidate.unlink()
            return True
        return False

    def delete_sample(self, dataset_id: str, sample_id: str) -> dict[str, Any]:
        """Atomically remove one sample's manifest record (landmarks/hashes) and image file."""
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sample = validate_safe_identifier(sample_id, "sample_id")
        ds_dir = self._dataset_dir(safe_ds)
        manifest_path = self._manifest_path(safe_ds)

        if not manifest_path.exists():
            raise DatasetError("dataset_not_found", f"Dataset '{safe_ds}' not found.", 404)

        with self._lock:
            records = self.load_feature_records(safe_ds)
            kept: list[dict[str, Any]] = []
            removed: list[dict[str, Any]] = []
            for rec in records:
                if rec.get("sample_id") == safe_sample:
                    removed.append(rec)
                else:
                    kept.append(rec)
            if not removed:
                raise DatasetError("sample_not_found", f"Sample '{safe_sample}' not found in '{safe_ds}'.", 404)

            images_deleted = 0
            for rec in removed:
                if self._remove_image_if_safe(ds_dir, rec.get("image_path")):
                    images_deleted += 1
            self._rewrite_manifest_atomic(manifest_path, kept)

        return {
            "dataset_id": safe_ds,
            "sample_id": safe_sample,
            "deleted_samples": len(removed),
            "deleted_images": images_deleted,
            "remaining_samples": len(kept),
        }

    def delete_subject_data(
        self,
        subject_id: str,
        *,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete all raw images and derived landmark records for ``subject_id``."""
        safe_subject = validate_safe_identifier(subject_id, "subject_id")
        if dataset_id is not None:
            targets = [validate_safe_identifier(dataset_id, "dataset_id")]
        elif self.raw_root.exists():
            targets = [p.name for p in sorted(self.raw_root.iterdir()) if p.is_dir() and SAFE_ID_RE.match(p.name)]
        else:
            targets = []

        total_samples = 0
        total_images = 0
        updated_datasets: list[str] = []

        with self._lock:
            for ds_id in targets:
                ds_dir = self._dataset_dir(ds_id)
                manifest_path = self._manifest_path(ds_id)
                if not manifest_path.exists():
                    continue
                records = self.load_feature_records(ds_id)
                kept = [r for r in records if r.get("subject_id") != safe_subject]
                removed = [r for r in records if r.get("subject_id") == safe_subject]
                if not removed:
                    continue
                for rec in removed:
                    if self._remove_image_if_safe(ds_dir, rec.get("image_path")):
                        total_images += 1
                self._rewrite_manifest_atomic(manifest_path, kept)
                total_samples += len(removed)
                updated_datasets.append(ds_id)

        return {
            "subject_id": safe_subject,
            "deleted_samples": total_samples,
            "deleted_images": total_images,
            "datasets_updated": updated_datasets,
        }

    def purge_expired_samples(
        self,
        *,
        retention_days: int | None = None,
        dataset_id: str | None = None,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Remove samples (raw images + derived manifest records) older than retention window."""
        days = self.settings.dataset_retention_days if retention_days is None else retention_days
        if days < 1:
            raise DatasetError("invalid_retention_days", "retention_days must be >= 1.", 400)
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)

        if dataset_id is not None:
            targets = [validate_safe_identifier(dataset_id, "dataset_id")]
        elif self.raw_root.exists():
            targets = [p.name for p in sorted(self.raw_root.iterdir()) if p.is_dir() and SAFE_ID_RE.match(p.name)]
        else:
            targets = []

        expired_samples = 0
        deleted_images = 0
        affected_datasets: list[str] = []

        with self._lock:
            for ds_id in targets:
                ds_dir = self._dataset_dir(ds_id)
                manifest_path = self._manifest_path(ds_id)
                if not manifest_path.exists():
                    continue
                records = self.load_feature_records(ds_id)
                kept: list[dict[str, Any]] = []
                expired: list[dict[str, Any]] = []
                for rec in records:
                    ts_raw = rec.get("created_at")
                    try:
                        created = datetime.fromisoformat(str(ts_raw))
                        if created.tzinfo is None:
                            created = created.replace(tzinfo=timezone.utc)
                    except Exception:
                        kept.append(rec)
                        continue
                    if created < cutoff:
                        expired.append(rec)
                    else:
                        kept.append(rec)
                if not expired:
                    continue
                expired_samples += len(expired)
                affected_datasets.append(ds_id)
                if not dry_run:
                    for rec in expired:
                        if self._remove_image_if_safe(ds_dir, rec.get("image_path")):
                            deleted_images += 1
                    self._rewrite_manifest_atomic(manifest_path, kept)

        return {
            "retention_days": days,
            "cutoff_iso": cutoff.isoformat(),
            "dry_run": dry_run,
            "expired_samples": expired_samples,
            "deleted_samples": 0 if dry_run else expired_samples,
            "deleted_images": 0 if dry_run else deleted_images,
            "datasets_affected": affected_datasets,
        }

    def load_feature_records(self, dataset_id: str) -> list[dict[str, Any]]:
        manifest_path = self._manifest_path(dataset_id)
        if not manifest_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
