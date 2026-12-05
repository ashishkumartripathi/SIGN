"""Versioned model registry with SHA-256 provenance, validation gates, promotion, and rollback."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Settings


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a model artifact."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ModelRegistry:
    """Manages versioned model artifacts, metadata, promotion gates, and rollbacks."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry_path = settings.registry_path
        self.models_dir = settings.models_dir
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        if self.registry_path.exists():
            return

        models: list[dict[str, Any]] = []
        legacy_h5 = self.settings.legacy_cnn_dir / "sign_language_model.h5"
        legacy_labels = self.settings.legacy_cnn_dir / "labels.json"
        if legacy_h5.exists() and legacy_labels.exists():
            with open(legacy_labels, "r", encoding="utf-8") as f:
                raw_labels = json.load(f)
            classes = sorted({("A" if v == "A_aug" else v) for v in raw_labels.values() if v != "nothing"})
            models.append(
                {
                    "version": "legacy-asl-cnn-v1.0.0-audited",
                    "model_family": "asl_cnn",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "dataset_version": "upstream-asl-alphabet-unknown-provenance",
                    "classes": classes,
                    "metrics": {
                        "note": "Upstream weights reused from 314Harsh/Sign-Language-Translator; uncalibrated raw dataset metrics were not published upstream.",
                        "validated_on_local_holdout": False,
                    },
                    "training_config": {
                        "architecture": "Sequential Conv2D(32)->Conv2D(64)->Conv2D(128)->Dense(128)->Dense(30)",
                        "input_size": [64, 64, 3],
                        "runtime_wrappers": [
                            "MediaPipe HandLandmarker ROI crop",
                            "A_aug folded into A",
                            "confidence + top-2 margin rejection",
                        ],
                    },
                    "artifact_path": "legacy_asl_cnn/sign_language_model.h5",
                    "manifest_path": "legacy_asl_cnn/labels.json",
                    "sha256": compute_sha256(legacy_h5),
                    "validated": True,
                    "status": "active",
                }
            )

        data = {
            "active": {
                "landmark_core": "landmark-core-v1.0.0",
                "landmark_ml": None,
                "asl_cnn": "legacy-asl-cnn-v1.0.0-audited" if models else None,
            },
            "history": [],
            "models": models,
        }
        self._write(data)

    def _read(self) -> dict[str, Any]:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write(self, data: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def list_models(self) -> dict[str, Any]:
        return self._read()

    def get_active_model(self, model_family: str) -> dict[str, Any] | None:
        data = self._read()
        active_ver = data.get("active", {}).get(model_family)
        if not active_ver:
            return None
        for entry in data.get("models", []):
            if entry["version"] == active_ver:
                return entry
        return None

    def verify_artifact(self, entry: dict[str, Any]) -> Path:
        """Check a registered artifact against its recorded SHA-256 before use.

        The digest was previously only written at registration and never read back,
        so the provenance record could not detect a replaced or modified file. That
        matters most for ``landmark_ml``, which is unpickled: a substituted pickle
        executes arbitrary code during deserialisation.

        Returns the resolved artifact path. Raises ``ValueError`` on any mismatch.
        """
        rel = entry.get("artifact_path")
        if not rel:
            raise ValueError("Registry entry has no artifact_path.")
        path = (self.models_dir / rel).resolve()
        if not path.is_file():
            raise ValueError(f"Registered artifact is missing: {rel}")
        expected = entry.get("sha256")
        if not expected:
            raise ValueError(f"No sha256 recorded for '{entry.get('version')}'; refusing to load.")
        actual = compute_sha256(path)
        if actual != expected:
            raise ValueError(
                f"Artifact integrity check failed for '{entry.get('version')}': "
                f"expected {expected[:12]}..., found {actual[:12]}..."
            )
        return path

    def register_model(
        self,
        version: str,
        model_family: str,
        dataset_version: str,
        classes: list[str],
        metrics: dict[str, Any],
        training_config: dict[str, Any],
        artifact_rel_path: str,
        manifest_rel_path: str | None,
        validated: bool,
        auto_promote: bool = False,
    ) -> dict[str, Any]:
        """Register a trained model version; never promotes an unvalidated model."""
        artifact_abs = self.models_dir / artifact_rel_path
        if not artifact_abs.exists():
            raise FileNotFoundError(f"Model artifact does not exist: {artifact_abs}")

        data = self._read()
        if any(m["version"] == version for m in data["models"]):
            raise ValueError(f"Model version '{version}' already exists in registry.")

        record = {
            "version": version,
            "model_family": model_family,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_version": dataset_version,
            "classes": classes,
            "metrics": metrics,
            "training_config": training_config,
            "artifact_path": artifact_rel_path,
            "manifest_path": manifest_rel_path,
            "sha256": compute_sha256(artifact_abs),
            "validated": bool(validated),
            "status": "staged" if validated else "rejected",
        }
        data["models"].append(record)
        self._write(data)

        if auto_promote:
            if not validated:
                raise ValueError("Refusing to promote a model that failed validation gates.")
            return self.promote(version)
        return record

    def promote(self, version: str) -> dict[str, Any]:
        """Promote a validated model version to active for its family."""
        data = self._read()
        target = next((m for m in data["models"] if m["version"] == version), None)
        if target is None:
            raise KeyError(f"Model version '{version}' not found.")
        if not target.get("validated"):
            raise ValueError(
                f"Model '{version}' failed validation and cannot be deployed."
            )

        family = target["model_family"]
        prev_active = data["active"].get(family)
        if prev_active and prev_active != version:
            data["history"].append(
                {
                    "model_family": family,
                    "from_version": prev_active,
                    "to_version": version,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "action": "promote",
                }
            )
            for m in data["models"]:
                if m["version"] == prev_active:
                    m["status"] = "archived"

        data["active"][family] = version
        target["status"] = "active"
        self._write(data)
        return target

    def rollback(self, model_family: str) -> dict[str, Any]:
        """Roll back to the most recent previously active validated version."""
        data = self._read()
        current_ver = data["active"].get(model_family)
        candidates = [
            m
            for m in data["models"]
            if m["model_family"] == model_family
            and m.get("validated")
            and m["version"] != current_ver
        ]
        if not candidates:
            raise ValueError(f"No prior validated version available to roll back '{model_family}'.")

        candidates.sort(key=lambda m: m["created_at"], reverse=True)
        target = candidates[0]

        if current_ver:
            for m in data["models"]:
                if m["version"] == current_ver:
                    m["status"] = "archived"

        data["history"].append(
            {
                "model_family": model_family,
                "from_version": current_ver,
                "to_version": target["version"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action": "rollback",
            }
        )
        data["active"][model_family] = target["version"]
        target["status"] = "active"
        self._write(data)
        return target
