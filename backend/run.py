"""Entrypoint for running the SignScribe backend server."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is importable when executed as `python backend/run.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app import create_app
from backend.app.config import get_settings

settings = get_settings()
app = create_app(settings)

if __name__ == "__main__":
    # Warm up MediaPipe HandLandmarker at startup so the first HTTP request is fast.
    _ = app.extensions["signscribe"]["engine"].hand_detector.is_ready
    app.run(host=settings.host, port=settings.port, debug=settings.debug)
