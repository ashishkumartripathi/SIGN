"""Model registry: which artefact is live, provenance, SHA-256 verification, and promotion gates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .vocabulary import CORE_LANDMARK_MAP, VocabularyError, build_mapping


class RegistryError(RuntimeError):
    """Raised when the registry is malformed, tampered with, or promotion violates validation gates."""


@dataclass(slots=True)
class ModelEntry:
    id: str
    version: str
    model_family: str
    engine_type: str
    display_name: str
    architecture: str
    input_size: int
    status: str
    usable: bool
    validated: bool
    trained: bool
    calibrated: bool
    created_at: str
    labels: tuple[str, ...]
    mapping: dict[str, str]
    keras_path: Path | None = None
    tflite_path: Path | None = None
    artifact_path: Path | None = None
    sha256: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    decision_policy: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def public_info(self) -> dict[str, Any]:
        """Operator-facing description; no filesystem paths leak."""
        return {
            "id": self.id,
            "version": self.version,
            "modelFamily": self.model_family,
            "engineType": self.engine_type,
            "displayName": self.display_name,
            "architecture": self.architecture,
            "inputSize": self.input_size,
            "status": self.status,
            "usable": self.usable,
            "validated": self.validated,
            "trained": self.trained,
            "calibrated": self.calibrated,
            "createdAt": self.created_at,
            "classCount": len(self.labels),
            "rawClasses": list(self.labels),
            "sha256": dict(self.sha256),
            "provenance": dict(self.provenance),
            "metrics": dict(self.metrics),
            "decisionPolicy": dict(self.decision_policy),
            "notes": self.notes,
        }


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_labels(path: Path) -> tuple[str, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        ordered = [label for _, label in sorted(data.items(), key=lambda kv: int(kv[0]))]
    elif isinstance(data, list):
        ordered = list(data)
    else:  # pragma: no cover - defensive
        raise RegistryError("labels file must be a JSON object or array")
    if not ordered:
        raise RegistryError("labels file is empty")
    return tuple(str(x) for x in ordered)


class ModelRegistry:
    def __init__(self, model_dir: Path, *, verify_hashes: bool = True) -> None:
        self.model_dir = model_dir
        self.verify_hashes = verify_hashes
        self._entries: dict[str, ModelEntry] = {}
        self._active: str | None = None
        self._active_by_engine: dict[str, str | None] = {}
        self._history: list[dict[str, Any]] = []
        self._raw_manifest: dict[str, Any] = {}
        self.loaded_from: Path | None = None

    def load(self) -> "ModelRegistry":
        manifest_path = self.model_dir / "registry.json"
        if not manifest_path.exists():
            raise RegistryError(f"no model registry at {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError(f"registry.json is not valid JSON: {exc}") from exc

        self.loaded_from = manifest_path
        self._raw_manifest = manifest
        entries = manifest.get("models") or []
        if not entries:
            raise RegistryError("registry.json declares no models")

        self._entries.clear()
        for raw in entries:
            entry = self._build_entry(raw)
            self._entries[entry.id] = entry

        active = manifest.get("active") or ""
        if active not in self._entries:
            raise RegistryError(f"registry active model {active!r} is not declared")
        self._active = active
        self._active_by_engine = dict(manifest.get("activeByEngine") or {})
        self._history = list(manifest.get("history") or [])
        return self

    def _build_entry(self, raw: dict[str, Any]) -> ModelEntry:
        try:
            model_id = raw["id"]
        except KeyError as exc:
            raise RegistryError(f"registry entry missing key {exc}") from exc

        engine_type = str(raw.get("engineType", "cnn_image_classifier"))
        model_family = str(
            raw.get(
                "modelFamily",
                "landmark_core" if engine_type == "deterministic_geometric_rules" else "asl_cnn",
            )
        )
        recorded = {k: v.lower() for k, v in (raw.get("sha256") or {}).items()}
        keras_path: Path | None = None
        tflite_path: Path | None = None
        artifact_path: Path | None = None

        if engine_type == "deterministic_geometric_rules":
            labels = tuple(str(x) for x in (raw.get("rawClasses") or ()))
            if not labels:
                raise RegistryError(f"{model_id}: declares no classes")
            mapping = {
                lbl: (CORE_LANDMARK_MAP[lbl].id if lbl in CORE_LANDMARK_MAP else lbl)
                for lbl in labels
            }
        elif model_family == "landmark_temporal":
            rel_art = raw.get("artifactPath")
            if rel_art:
                artifact_path = self.model_dir / rel_art
                if not artifact_path.exists():
                    raise RegistryError(f"artefact for {model_id} not found: {artifact_path.name}")
                if self.verify_hashes and recorded.get("pickle"):
                    actual = compute_sha256(artifact_path)
                    if actual != recorded["pickle"]:
                        raise RegistryError(
                            f"{model_id}: pickle artefact hash mismatch "
                            f"(recorded {recorded['pickle'][:12]}…, found {actual[:12]}…)"
                        )
            labels = tuple(str(x) for x in (raw.get("rawClasses") or ()))
            mapping = {lbl: lbl for lbl in labels}
        elif model_family == "landmark_ml":
            rel_art = raw.get("artifactPath")
            if not rel_art:
                raise RegistryError(f"{model_id}: landmark_ml entry missing artifactPath")
            artifact_path = self.model_dir / rel_art
            if not artifact_path.exists():
                raise RegistryError(f"artefact for {model_id} not found: {artifact_path.name}")
            if self.verify_hashes and recorded.get("pickle"):
                actual = compute_sha256(artifact_path)
                if actual != recorded["pickle"]:
                    raise RegistryError(
                        f"{model_id}: pickle artefact hash mismatch "
                        f"(recorded {recorded['pickle'][:12]}…, found {actual[:12]}…)"
                    )
            labels = tuple(str(x) for x in (raw.get("rawClasses") or ()))
            mapping = {lbl: lbl for lbl in labels}
        else:
            try:
                artifact_dir = self.model_dir / raw["artifactDir"]
                keras_rel = raw["artifacts"]["keras"]
                labels_rel = raw["artifacts"]["labels"]
            except KeyError as exc:
                raise RegistryError(f"registry entry missing key {exc}") from exc

            keras_path = artifact_dir / keras_rel
            labels_path = artifact_dir / labels_rel
            if not keras_path.exists():
                raise RegistryError(f"artefact for {model_id} not found: {keras_path.name}")
            if not labels_path.exists():
                raise RegistryError(f"labels for {model_id} not found: {labels_path.name}")

            labels = _read_labels(labels_path)
            expected = tuple(raw.get("rawClasses") or labels)
            if tuple(labels) != expected:
                raise RegistryError(
                    f"{model_id}: labels file disagrees with registry declaration"
                )
            try:
                mapping = build_mapping(labels)
            except VocabularyError as exc:
                raise RegistryError(f"{model_id}: {exc}") from exc

            if self.verify_hashes and recorded.get("keras"):
                actual = compute_sha256(keras_path)
                if actual != recorded["keras"]:
                    raise RegistryError(
                        f"{model_id}: keras artefact hash mismatch "
                        f"(recorded {recorded['keras'][:12]}…, found {actual[:12]}…)"
                    )

            tflite_rel = (raw.get("artifacts") or {}).get("tflite")
            candidate_tflite = (
                (artifact_dir / tflite_rel) if tflite_rel else (artifact_dir / "model.tflite")
            )
            tflite_path = candidate_tflite if candidate_tflite.exists() else None

        status = str(raw.get("status", "active"))
        usable = bool(raw.get("usable", status == "active"))
        validated = bool(raw.get("validated", status == "active"))

        return ModelEntry(
            id=model_id,
            version=str(raw.get("version", "0.0.0")),
            model_family=model_family,
            engine_type=engine_type,
            display_name=str(raw.get("displayName", model_id)),
            architecture=str(raw.get("architecture", "unspecified")),
            input_size=int(raw.get("inputSize", 64)),
            status=status,
            usable=usable,
            validated=validated,
            trained=bool(raw.get("trained", model_family != "landmark_core")),
            calibrated=bool(raw.get("calibrated", False)),
            created_at=str(raw.get("createdAt", "")),
            labels=labels,
            mapping=mapping,
            keras_path=keras_path,
            tflite_path=tflite_path,
            artifact_path=artifact_path,
            sha256=recorded,
            provenance=raw.get("provenance") or {},
            metrics=raw.get("metrics") or {},
            decision_policy=raw.get("decisionPolicy") or {},
            notes=str(raw.get("notes", "")),
        )

    def _save_manifest(self) -> None:
        if not self.loaded_from:
            self.loaded_from = self.model_dir / "registry.json"
        self.loaded_from.parent.mkdir(parents=True, exist_ok=True)
        self.loaded_from.write_text(json.dumps(self._raw_manifest, indent=2), encoding="utf-8")

    # -- access & administration -------------------------------------------
    @property
    def active_id(self) -> str:
        if not self._active:
            raise RegistryError("registry has not been loaded")
        return self._active

    def active(self) -> ModelEntry:
        return self._entries[self.active_id]

    def active_for_family(self, family: str) -> ModelEntry | None:
        model_id = self._active_by_engine.get(family)
        if not model_id:
            return None
        return self._entries.get(model_id)

    def get(self, model_id: str) -> ModelEntry:
        try:
            return self._entries[model_id]
        except KeyError as exc:
            raise RegistryError(f"unknown model id {model_id!r}") from exc

    def all(self) -> list[ModelEntry]:
        return list(self._entries.values())

    def as_public_manifest(self) -> dict[str, Any]:
        return {
            "schemaVersion": self._raw_manifest.get("schemaVersion", 2),
            "active": self._active,
            "activeByEngine": dict(self._active_by_engine),
            "history": list(self._history),
            "models": [entry.public_info() for entry in self._entries.values()],
        }

    def register_landmark_ml(
        self,
        *,
        model_id: str,
        version: str,
        dataset_version: str,
        classes: list[str],
        metrics: dict[str, Any],
        training_config: dict[str, Any],
        artifact_rel_path: str,
        validated: bool,
        auto_promote: bool = False,
    ) -> ModelEntry:
        artifact_abs = self.model_dir / artifact_rel_path
        if not artifact_abs.exists():
            raise RegistryError(f"Model artifact missing: {artifact_abs.name}")
        if model_id in self._entries:
            raise RegistryError(f"Model id {model_id!r} already exists.")

        sha = compute_sha256(artifact_abs)
        raw_entry = {
            "id": model_id,
            "version": version,
            "modelFamily": "landmark_ml",
            "engineType": "sklearn_landmark_classifier",
            "displayName": f"Signary Landmark ML ({model_id})",
            "architecture": str(training_config.get("selected_algorithm", "sklearn_pipeline")),
            "inputSize": int(training_config.get("feature_dim", 79)),
            "status": "staged" if validated else "failed_evaluation",
            "usable": bool(validated),
            "validated": bool(validated),
            "trained": True,
            "calibrated": False,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "artifactPath": artifact_rel_path,
            "rawClasses": classes,
            "sha256": {"pickle": sha},
            "provenance": {
                "origin": "Locally trained via Signary dataset pipeline",
                "datasetVersion": dataset_version,
            },
            "metrics": metrics,
            "decisionPolicy": training_config,
            "notes": "Trained on local consent-gated dataset.",
        }
        self._raw_manifest.setdefault("models", []).append(raw_entry)
        entry = self._build_entry(raw_entry)
        self._entries[model_id] = entry
        self._save_manifest()

        if auto_promote:
            return self.promote(model_id)
        return entry

    def promote(self, model_id: str) -> ModelEntry:
        """Promote a validated, usable model to active for its family. Never promotes failed models."""
        entry = self.get(model_id)
        if not entry.usable or not entry.validated or entry.status == "failed_evaluation":
            raise RegistryError(
                f"Refusing to promote model {model_id!r}: marked unusable or failed validation."
            )

        family = entry.model_family
        prev_id = self._active_by_engine.get(family)
        for raw in self._raw_manifest.get("models", []):
            if raw["id"] == prev_id and prev_id != model_id:
                raw["status"] = "archived"
            if raw["id"] == model_id:
                raw["status"] = "active"

        self._active_by_engine[family] = model_id
        self._raw_manifest.setdefault("activeByEngine", {})[family] = model_id
        self._raw_manifest.setdefault("history", []).append(
            {
                "modelFamily": family,
                "fromModel": prev_id,
                "toModel": model_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action": "promote",
            }
        )
        self._save_manifest()
        self.load()
        return self.get(model_id)

    def rollback(self, model_family: str = "landmark_ml") -> ModelEntry:
        """Roll back the given model family to its most recent prior validated, usable version."""
        current_id = self._active_by_engine.get(model_family)
        candidates = [
            e
            for e in self._entries.values()
            if e.model_family == model_family
            and e.usable
            and e.validated
            and e.id != current_id
        ]
        if not candidates:
            raise RegistryError(
                f"No prior validated version available to roll back family {model_family!r}."
            )
        candidates.sort(key=lambda e: e.created_at, reverse=True)
        target = candidates[0]

        for raw in self._raw_manifest.get("models", []):
            if raw["id"] == current_id:
                raw["status"] = "archived"
            if raw["id"] == target.id:
                raw["status"] = "active"

        self._active_by_engine[model_family] = target.id
        self._raw_manifest.setdefault("activeByEngine", {})[model_family] = target.id
        self._raw_manifest.setdefault("history", []).append(
            {
                "modelFamily": model_family,
                "fromModel": current_id,
                "toModel": target.id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action": "rollback",
            }
        )
        self._save_manifest()
        self.load()
        return self.get(target.id)
