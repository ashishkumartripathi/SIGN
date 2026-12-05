"""Runtime configuration, resolved from environment variables only.

No secret or path is ever hard-coded into application logic. Every knob the
operator can turn is listed here and documented in docs/DEPLOYMENT.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_str(key: str, default: str) -> str:
    raw = os.environ.get(key)
    return raw if raw not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:  # pragma: no cover - operator error path
        raise ValueError(f"Environment variable {key} must be an integer, got {raw!r}") from exc


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:  # pragma: no cover - operator error path
        raise ValueError(f"Environment variable {key} must be a number, got {raw!r}") from exc


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(key)
    if raw is None or raw == "":
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


BACKEND_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable settings snapshot, built once per process."""

    app_name: str = "Signary API"
    api_prefix: str = "/api/v1"
    version: str = "1.0.0"
    debug: bool = False

    # --- model ---
    model_dir: Path = BACKEND_ROOT / "models"
    #: Explicit model id; empty means "whatever registry.json marks as active".
    model_id: str = ""
    #: Default recognition engine: "landmark_core" | "landmark_ml" | "asl_cnn"
    default_engine: str = "landmark_core"
    #: Run the CNN through the TFLite interpreter when available.
    prefer_tflite: bool = True
    #: "auto" | "keras" | "tflite" | "numpy". Auto tries tflite, numpy, then keras.
    inference_backend: str = "auto"

    # --- recognition policy ---
    #: Absolute top-1 probability below which the result is reported as uncertain.
    confidence_threshold: float = 0.55
    #: Required gap between top-1 and top-2 probability.
    margin_threshold: float = 0.20
    #: MediaPipe detection confidence.
    hand_detection_confidence: float = 0.55
    #: MediaPipe tracking confidence.
    hand_tracking_confidence: float = 0.5
    #: Bundled MediaPipe Tasks landmarker bundle (required by mediapipe >= 1.0).
    hand_model_path: Path = BACKEND_ROOT / "models" / "mediapipe" / "hand_landmarker.task"
    #: Maximum hands to search for; the highest-scoring one is used.
    max_hands: int = 2
    #: Square-crop padding around the detected hand, as a fraction of bbox size.
    crop_padding: float = 0.28
    #: If the hand bbox is smaller than this fraction of the frame, treat as too far.
    min_hand_fraction: float = 0.04

    # --- input limits ---
    max_upload_bytes: int = 8 * 1024 * 1024
    max_image_pixels: int = 24_000_000
    max_frame_bytes: int = 3 * 1024 * 1024
    max_base64_chars: int = 12 * 1024 * 1024
    allowed_mime_types: tuple[str, ...] = (
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/bmp",
    )

    # --- transport ---
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    #: Directory of a built SPA to serve at "/". Empty disables static hosting.
    static_dir: Path | None = None
    #: Markdown documentation served read-only at /docs/<file>.md.
    docs_dir: Path = BACKEND_ROOT.parent / "docs"

    # --- concurrency ---
    inference_workers: int = 2
    inference_queue_timeout: float = 5.0

    # --- dataset / training / operator boundary (local only, see docs/SECURITY_AND_PRIVACY.md) ---
    data_dir: Path = BACKEND_ROOT / "data"
    enable_data_capture: bool = False
    operator_token: str = ""
    dataset_retention_days: int = 30

    # --- logging ---
    log_level: str = "INFO"
    log_json: bool = True
    extra: dict = field(default_factory=dict)


def load_settings() -> Settings:
    """Build settings from the current environment."""
    # Default to the build output next to this package, so `uvicorn app.main:app`
    # serves the product at "/" with no configuration. Set the variable to ""
    # explicitly to disable static hosting and run API-only.
    static_raw = _env_str("SIGNARY_STATIC_DIR", str(BACKEND_ROOT / "frontend_dist"))
    static_dir: Path | None = None
    if static_raw:
        candidate = Path(static_raw).expanduser()
        if not candidate.is_absolute():
            candidate = (BACKEND_ROOT / candidate).resolve()
        static_dir = candidate

    return Settings(
        version=_env_str("SIGNARY_VERSION", "1.0.0"),
        debug=_env_bool("SIGNARY_DEBUG", False),
        model_dir=Path(_env_str("SIGNARY_MODEL_DIR", str(BACKEND_ROOT / "models"))),
        model_id=_env_str("SIGNARY_MODEL_ID", ""),
        default_engine=_env_str("SIGNARY_DEFAULT_ENGINE", "landmark_core"),
        prefer_tflite=_env_bool("SIGNARY_PREFER_TFLITE", True),
        inference_backend=_env_str("SIGNARY_INFERENCE_BACKEND", "auto"),
        confidence_threshold=_env_float("SIGNARY_CONFIDENCE_THRESHOLD", 0.55),
        margin_threshold=_env_float("SIGNARY_MARGIN_THRESHOLD", 0.20),
        hand_detection_confidence=_env_float("SIGNARY_HAND_DETECTION_CONFIDENCE", 0.55),
        hand_tracking_confidence=_env_float("SIGNARY_HAND_TRACKING_CONFIDENCE", 0.5),
        hand_model_path=Path(
            _env_str(
                "SIGNARY_HAND_MODEL_PATH",
                str(BACKEND_ROOT / "models" / "mediapipe" / "hand_landmarker.task"),
            )
        ),
        max_hands=_env_int("SIGNARY_MAX_HANDS", 2),
        crop_padding=_env_float("SIGNARY_CROP_PADDING", 0.28),
        min_hand_fraction=_env_float("SIGNARY_MIN_HAND_FRACTION", 0.04),
        max_upload_bytes=_env_int("SIGNARY_MAX_UPLOAD_BYTES", 8 * 1024 * 1024),
        max_image_pixels=_env_int("SIGNARY_MAX_IMAGE_PIXELS", 24_000_000),
        max_frame_bytes=_env_int("SIGNARY_MAX_FRAME_BYTES", 3 * 1024 * 1024),
        max_base64_chars=_env_int("SIGNARY_MAX_BASE64_CHARS", 12 * 1024 * 1024),
        cors_origins=_env_list(
            "SIGNARY_CORS_ORIGINS",
            ("http://localhost:5173", "http://127.0.0.1:5173"),
        ),
        static_dir=static_dir,
        inference_workers=max(1, _env_int("SIGNARY_INFERENCE_WORKERS", 2)),
        inference_queue_timeout=_env_float("SIGNARY_INFERENCE_QUEUE_TIMEOUT", 5.0),
        data_dir=Path(_env_str("SIGNARY_DATA_DIR", str(BACKEND_ROOT / "data"))),
        enable_data_capture=_env_bool("SIGNARY_ENABLE_DATA_CAPTURE", False),
        operator_token=_env_str("SIGNARY_OPERATOR_TOKEN", ""),
        dataset_retention_days=max(1, _env_int("SIGNARY_DATASET_RETENTION_DAYS", 30)),
        log_level=_env_str("SIGNARY_LOG_LEVEL", "INFO").upper(),
        log_json=_env_bool("SIGNARY_LOG_JSON", True),
    )
