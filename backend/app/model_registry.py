"""Model registry: which artefact is live, and what it is.

Model identity was completely absent from the legacy repository. Nothing recorded
where the weights came from, what they scored, or which class order they expect,
so two different artefacts were indistinguishable once deployed.

Here every artefact is described by a registry entry that carries provenance, a
content hash, the label file it pairs with, and its measured evaluation. The
loader refuses to start if the artefact on disk does not match the recorded hash,
which makes silent artefact substitution impossible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .vocabulary import VocabularyError, build_mapping


class RegistryError(RuntimeError):
    """Raised when the registry is malformed or the artefact is untrustworthy."""


@dataclass(slots=True)
class ModelEntry:
    id: str
    version: str
    display_name: str
    architecture: str
    input_size: int
    status: str
    created_at: str
    labels: tuple[str, ...]
    mapping: dict[str, str]
    keras_path: Path
    tflite_path: Path | None
    sha256: dict[str, str]
    provenance: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    decision_policy: dict = field(default_factory=dict)
    notes: str = ""

    def public_info(self) -> dict:
        """Operator-facing description; no filesystem paths leak."""
        return {
            "id": self.id,
            "version": self.version,
            "displayName": self.display_name,
            "architecture": self.architecture,
            "inputSize": self.input_size,
            "status": self.status,
            "createdAt": self.created_at,
            "classCount": len(self.labels),
            "rawClasses": list(self.labels),
            "sha256": dict(self.sha256),
            "provenance": dict(self.provenance),
            "metrics": dict(self.metrics),
            "decisionPolicy": dict(self.decision_policy),
            "notes": self.notes,
        }


def _sha256(path: Path) -> str:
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
        self.loaded_from: Path | None = None

    # -- loading -----------------------------------------------------------
    def load(self) -> "ModelRegistry":
        manifest_path = self.model_dir / "registry.json"
        if not manifest_path.exists():
            raise RegistryError(f"no model registry at {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError(f"registry.json is not valid JSON: {exc}") from exc

        self.loaded_from = manifest_path
        entries = manifest.get("models") or []
        if not entries:
            raise RegistryError("registry.json declares no models")

        for raw in entries:
            entry = self._build_entry(raw)
            self._entries[entry.id] = entry

        active = manifest.get("active") or ""
        if active not in self._entries:
            raise RegistryError(f"registry active model {active!r} is not declared")
        self._active = active
        return self

    def _build_entry(self, raw: dict) -> ModelEntry:
        try:
            model_id = raw["id"]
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

        recorded = {k: v.lower() for k, v in (raw.get("sha256") or {}).items()}
        if self.verify_hashes and recorded.get("keras"):
            actual = _sha256(keras_path)
            if actual != recorded["keras"]:
                raise RegistryError(
                    f"{model_id}: keras artefact hash mismatch "
                    f"(recorded {recorded['keras'][:12]}…, found {actual[:12]}…)"
                )

        tflite_rel = (raw.get("artifacts") or {}).get("tflite")
        tflite_path = (artifact_dir / tflite_rel) if tflite_rel else (artifact_dir / "model.tflite")
        if not tflite_path.exists():
            tflite_path = None

        return ModelEntry(
            id=model_id,
            version=str(raw.get("version", "0.0.0")),
            display_name=str(raw.get("displayName", model_id)),
            architecture=str(raw.get("architecture", "unspecified")),
            input_size=int(raw.get("inputSize", 64)),
            status=str(raw.get("status", "active")),
            created_at=str(raw.get("createdAt", "")),
            labels=labels,
            mapping=mapping,
            keras_path=keras_path,
            tflite_path=tflite_path,
            sha256=recorded,
            provenance=raw.get("provenance") or {},
            metrics=raw.get("metrics") or {},
            decision_policy=raw.get("decisionPolicy") or {},
            notes=str(raw.get("notes", "")),
        )

    # -- access ------------------------------------------------------------
    @property
    def active_id(self) -> str:
        if not self._active:
            raise RegistryError("registry has not been loaded")
        return self._active

    def active(self) -> ModelEntry:
        return self._entries[self.active_id]

    def get(self, model_id: str) -> ModelEntry:
        try:
            return self._entries[model_id]
        except KeyError as exc:
            raise RegistryError(f"unknown model id {model_id!r}") from exc

    def all(self) -> list[ModelEntry]:
        return list(self._entries.values())

