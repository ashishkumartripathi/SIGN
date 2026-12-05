"""Shared test fixtures.

Tests never load the real detector: MediaPipe graphs are slow to construct and
would make the suite depend on the host's CPU. Detection is therefore faked at the
seam, while classification, decision logic, ingestion and HTTP behaviour are all
exercised for real. A separate ``integration`` marker covers the genuine artefact.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.config import Settings


def make_image(width: int = 160, height: int = 120, color: tuple[int, int, int] = (200, 190, 180)) -> np.ndarray:
    """A deterministically patterned image, so crops are distinguishable."""
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[:, :] = color
    array[height // 4 : height // 2, width // 4 : width // 2] = (40, 60, 50)
    return array


def encode(array: np.ndarray, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        model_dir=Path(__file__).resolve().parent.parent / "models",
        static_dir=None,
        docs_dir=tmp_path / "docs",
        data_dir=tmp_path / "data",
        log_json=False,
        log_level="CRITICAL",
        max_upload_bytes=64 * 1024,
        max_frame_bytes=32 * 1024,
        max_base64_chars=96 * 1024,
        max_image_pixels=1_000_000,
        cors_origins=(),
        inference_workers=1,
    )


@dataclass
class StubService:
    """Minimal stand-in for RecognitionService at the HTTP boundary."""

    settings: Settings
    calls: list[dict] = field(default_factory=list)
    startup_error: str | None = None
    raise_on_predict: Exception | None = None

    class _Status:
        registry = "ok"
        classifier = "ok"
        detector = "ok"
        engines = 1

        @property
        def healthy(self) -> bool:
            return True

    status: _Status = field(default_factory=_Status)

    def start(self) -> None:
        self.calls.append({"event": "start"})

    def stop(self) -> None:
        self.calls.append({"event": "stop"})

    def health(self) -> dict:
        return {
            "status": "ok",
            "version": self.settings.version,
            "uptimeSeconds": 1.0,
            "checks": {"registry": "ok", "classifier": "ok", "detector": "ok"},
            "model": {"id": "stub-model", "version": "0.0.1", "loaded": True},
            "engines": 1,
        }

    class _Model:
        id = "stub-model"
        version = "0.0.1"

        def public_info(self) -> dict:
            return {"id": self.id, "version": self.version, "rawClasses": []}

    model: _Model = field(default_factory=_Model)

    def predict_bytes(self, data: bytes, *, source: str = "image", include_preview: bool = False, **_kwargs) -> dict:
        self.calls.append({"event": "predict_bytes", "bytes": len(data), "source": source})
        if self.raise_on_predict is not None:
            raise self.raise_on_predict
        if len(data) > (self.settings.max_frame_bytes if source == "frame" else self.settings.max_upload_bytes):
            from app.errors import PayloadTooLarge

            raise PayloadTooLarge(self.settings.max_upload_bytes)
        if not data:
            from app.errors import ImageDecodeError

            raise ImageDecodeError("Empty image payload.")
        return {
            "status": "recognized",
            "gesture": {"id": "letter_a", "label": "A", "display": "A", "kind": "letter", "meaning": "Letter A"},
            "confidence": 0.93,
            "margin": 0.81,
            "rejection": {"reason": None, "confidenceAccepted": True},
            "alternatives": [],
            "hand": {"detected": True, "count": 1, "handedness": "Right", "score": 0.99, "bbox": None, "tooSmall": False},
            "frame": {"width": 160, "height": 120},
            "timing": {"detect": 8.0, "classify": 5.0, "total": 13.0},
            "source": source,
            "model": {"id": "stub-model", "version": "0.0.1"},
        }

    def predict_base64(self, payload: str, *, source: str = "frame", **kwargs) -> dict:
        self.calls.append({"event": "predict_base64", "chars": len(payload), "source": source})
        if self.raise_on_predict is not None:
            raise self.raise_on_predict
        return self.predict_bytes(b"\x00" * 16, source=source, **kwargs)


@pytest.fixture
def stub_service(settings: Settings) -> StubService:
    return StubService(settings=settings)


@pytest.fixture
def client(settings: Settings, stub_service: StubService):
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app(settings=settings, service=stub_service)
    with TestClient(app) as test_client:
        yield test_client
