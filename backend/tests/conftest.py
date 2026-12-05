"""Shared fixtures and anatomical 21-landmark builders for SignScribe tests."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pytest
from PIL import Image

from backend.app import create_app
from backend.app.config import Settings


def make_hand_landmarks(
    extended: dict[str, bool],
    thumb_up: bool = False,
    thumb_down: bool = False,
    pinch_thumb_index: bool = False,
    spread: float = 0.08,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.5, 0.72),
    mirror_x: bool = False,
) -> np.ndarray:
    """Construct anatomically plausible 21 (x, y, z) landmarks in [0, 1] image coordinates."""
    # Base local coordinates around wrist=(0, 0), palm pointing upward (-Y in image coords)
    pts = np.zeros((21, 3), dtype=np.float32)

    # Finger MCP bases
    mcp_x = {"index": -0.055, "middle": -0.015, "ring": 0.025, "pinky": 0.065}
    mcp_y = {"index": -0.17, "middle": -0.18, "ring": -0.17, "pinky": -0.155}
    lengths = {"index": 0.055, "middle": 0.062, "ring": 0.057, "pinky": 0.046}
    indices = {
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }

    for idx_pos, name in enumerate(["index", "middle", "ring", "pinky"]):
        mcp, pip, dip, tip = indices[name]
        bx, by = mcp_x[name], mcp_y[name]
        seg = lengths[name]
        pts[mcp] = [bx, by, 0.0]
        fan = (idx_pos - 1.5) * spread
        if extended.get(name, False):
            pts[pip] = [bx + fan * 0.35, by - seg, 0.0]
            pts[dip] = [bx + fan * 0.70, by - seg * 1.85, 0.0]
            pts[tip] = [bx + fan * 1.05, by - seg * 2.65, 0.0]
        else:
            # Curled back toward palm
            pts[pip] = [bx, by - seg * 0.55, -0.02]
            pts[dip] = [bx, by + seg * 0.15, -0.04]
            pts[tip] = [bx, by + seg * 0.65, -0.03]

    # Thumb landmarks (1, 2, 3, 4)
    pts[1] = [-0.045, -0.045, 0.0]
    pts[2] = [-0.08, -0.095, 0.0]
    if pinch_thumb_index:
        # Override index into gentle curve meeting thumb tip
        pts[6] = [-0.065, -0.21, -0.01]
        pts[7] = [-0.075, -0.18, -0.02]
        pts[8] = [-0.085, -0.15, -0.02]
        pts[3] = [-0.09, -0.125, -0.01]
        pts[4] = [-0.086, -0.148, -0.02]
    elif thumb_up:
        pts[2] = [-0.06, -0.13, 0.0]
        pts[3] = [-0.06, -0.21, 0.0]
        pts[4] = [-0.06, -0.29, 0.0]
    elif thumb_down:
        pts[1] = [-0.04, 0.04, 0.0]
        pts[2] = [-0.06, 0.11, 0.0]
        pts[3] = [-0.06, 0.19, 0.0]
        pts[4] = [-0.06, 0.27, 0.0]
    elif extended.get("thumb", False):
        pts[3] = [-0.135, -0.13, 0.0]
        pts[4] = [-0.185, -0.165, 0.0]
    else:
        # Tucked across palm
        pts[3] = [-0.03, -0.11, -0.02]
        pts[4] = [0.02, -0.12, -0.03]

    if mirror_x:
        pts[:, 0] = -pts[:, 0]

    # Apply rotation & scale, then translate to image offset
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot_xy = np.stack(
        [pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c],
        axis=1,
    )
    pts[:, :2] = rot_xy * scale
    pts[:, 2] *= scale
    pts[:, 0] += offset[0]
    pts[:, 1] += offset[1]
    return pts


def encode_png_bytes(width: int = 128, height: int = 128, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def temp_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    models_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    models_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SIGNSCRIBE_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("SIGNSCRIBE_DATA_DIR", str(data_dir))
    return Settings(max_upload_bytes=1024 * 1024)


@pytest.fixture()
def app_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo_backend = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("SIGNSCRIBE_MODELS_DIR", str(repo_backend / "models"))
    monkeypatch.setenv("SIGNSCRIBE_DATA_DIR", str(tmp_path / "data"))
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, app
