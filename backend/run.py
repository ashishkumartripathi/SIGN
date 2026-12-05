"""Uvicorn launcher for the Signary FastAPI application (port 8000)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def main() -> None:
    host = os.environ.get("SIGNARY_HOST", "127.0.0.1")
    port = int(os.environ.get("SIGNARY_PORT", "8000"))
    debug = os.environ.get("SIGNARY_DEBUG", "false").strip().lower() in {"1", "true", "yes"}
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=debug,
        log_level=os.environ.get("SIGNARY_LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
