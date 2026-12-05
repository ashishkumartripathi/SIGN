"""Consent-gated local dataset collection, sample validation, and duplicate detection."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import Settings
from ..vision.hand_detector import HandDetector
from ..vision.landmark_features import LandmarkValidationError, extract_landmark_features
from ..vocabulary import CORE_LANDMARK_MAP, VOCABULARY

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

#: Labels a captured sample may carry. Capture previously accepted anything matching
#: SAFE_ID_RE, so a sample could be filed under "banana" and produce a dataset whose
#: model can never be selected at inference. The allowlist is derived from the shipped
#: vocabularies so it cannot drift from what the app can actually predict.
ALLOWED_LABELS: frozenset[str] = frozenset(
    {gesture.label for gesture in VOCABULARY.values()} | set(CORE_LANDMARK_MAP)
)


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
    ) -> dict[str, Any]:
        """Validate hand presence, check duplicates, and persist a local sample."""
        if not consent_granted:
            raise DatasetError(
                "consent_required",
                "Explicit user consent is required before saving any sample locally.",
                403,
            )

        safe_dataset = validate_safe_identifier(dataset_id, "dataset_id")
        safe_label = validate_safe_identifier(label, "label")
        if safe_label not in ALLOWED_LABELS:
            raise DatasetError(
                "unknown_label",
                f"'{safe_label}' is not a recognisable gesture. Allowed labels: "
                f"{sorted(ALLOWED_LABELS)}",
            )
        safe_subject = validate_safe_identifier(subject_id, "subject_id")
        safe_session = validate_safe_identifier(session_id, "session_id")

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

        try:
            feats = extract_landmark_features(
                obs.landmarks, handedness=obs.handedness or "Right"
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

        height, width = rgb.shape[:2]
        sample_id = f"{safe_label}_{uuid.uuid4().hex[:12]}"
        img_rel = Path(safe_label) / f"{sample_id}.png"
        img_abs = (ds_dir / img_rel).resolve()
        if not img_abs.is_relative_to(ds_dir):
            raise DatasetError("invalid_path", "Path safety check failed.", 400)

        with open(img_abs, "wb") as f:
            f.write(png_bytes)

        record = {
            "sample_id": sample_id,
            "dataset_id": safe_dataset,
            "label": safe_label,
            "subject_id": safe_subject,
            "session_id": safe_session,
            "handedness": feats.handedness,
            "image_path": str(img_rel).replace("\\", "/"),
            "image_sha256": image_sha256,
            "width": int(width),
            "height": int(height),
            "feature_vector": [round(float(v), 6) for v in feature_vec],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        with open(manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        return {
            "sample_id": sample_id,
            "dataset_id": safe_dataset,
            "label": safe_label,
            "handedness": feats.handedness,
            "image_sha256": image_sha256,
            "created_at": record["created_at"],
        }

    def delete_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Erase a locally captured dataset and every stored sample image.

        Capture is consent-gated, so there must be a matching way to withdraw that
        consent. Samples are photographs of a person's hand — personal data — and
        without this the store can only ever grow.
        """
        target = self._dataset_dir(dataset_id)
        if target == self.raw_root or not target.is_relative_to(self.raw_root):
            raise DatasetError("invalid_path", "Refusing to delete outside the dataset root.")
        if not target.is_dir():
            raise DatasetError("dataset_not_found", f"No dataset '{dataset_id}' exists.", 404)

        files_removed = sum(1 for path in target.rglob("*") if path.is_file())
        shutil.rmtree(target)
        return {"dataset_id": dataset_id, "deleted": True, "files_removed": files_removed}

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
