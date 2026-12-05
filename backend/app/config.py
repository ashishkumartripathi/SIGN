"""Runtime configuration for the SignScribe backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    models_dir: Path = field(init=False)
    data_dir: Path = field(init=False)
    mediapipe_task_path: Path = field(init=False)
    legacy_cnn_dir: Path = field(init=False)
    landmark_ml_dir: Path = field(init=False)
    registry_path: Path = field(init=False)

    host: str = field(default_factory=lambda: os.getenv("SIGNSCRIBE_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("SIGNSCRIBE_PORT", "5000")))
    debug: bool = field(
        default_factory=lambda: os.getenv("SIGNSCRIBE_DEBUG", "false").lower() == "true"
    )
    cors_origins: list[str] = field(
        default_factory=lambda: _split_csv(
            os.getenv(
                "SIGNSCRIBE_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5000,http://127.0.0.1:5000",
            )
        )
    )

    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("SIGNSCRIBE_MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
    )
    min_image_dim: int = 32
    max_image_dim: int = 4096

    default_mode: str = field(
        default_factory=lambda: os.getenv("SIGNSCRIBE_DEFAULT_MODE", "landmark_core")
    )
    landmark_min_confidence: float = float(
        os.getenv("SIGNSCRIBE_LANDMARK_MIN_CONFIDENCE", "0.62")
    )
    landmark_min_margin: float = float(
        os.getenv("SIGNSCRIBE_LANDMARK_MIN_MARGIN", "0.14")
    )
    cnn_min_confidence: float = float(
        os.getenv("SIGNSCRIBE_CNN_MIN_CONFIDENCE", "0.60")
    )
    cnn_min_margin: float = float(
        os.getenv("SIGNSCRIBE_CNN_MIN_MARGIN", "0.18")
    )

    def __post_init__(self) -> None:
        models_root = Path(os.getenv("SIGNSCRIBE_MODELS_DIR", str(self.base_dir / "models")))
        data_root = Path(os.getenv("SIGNSCRIBE_DATA_DIR", str(self.base_dir / "data")))
        object.__setattr__(self, "models_dir", models_root)
        object.__setattr__(self, "data_dir", data_root)
        object.__setattr__(
            self,
            "mediapipe_task_path",
            models_root / "mediapipe" / "hand_landmarker.task",
        )
        object.__setattr__(self, "legacy_cnn_dir", models_root / "legacy_asl_cnn")
        object.__setattr__(self, "landmark_ml_dir", models_root / "landmark_ml")
        object.__setattr__(self, "registry_path", models_root / "registry.json")


def get_settings() -> Settings:
    """Return a fresh Settings instance from the current environment."""
    return Settings()
