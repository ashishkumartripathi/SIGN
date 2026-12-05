"""API integration tests covering health, vocabulary, prediction, validation, and error safety."""

from __future__ import annotations

import base64
import io

from backend.tests.conftest import encode_png_bytes


def test_health_gestures_and_model_info(app_client):
    client, _ = app_client

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    health_data = r_health.get_json()
    assert health_data["status"] == "ok"
    assert health_data["hand_detector_ready"] is True

    r_gest = client.get("/api/v1/gestures?mode=landmark_core")
    assert r_gest.status_code == 200
    gest_data = r_gest.get_json()
    assert gest_data["count"] == 12

    r_info = client.get("/api/v1/model/info")
    assert r_info.status_code == 200
    assert r_info.get_json()["product"] == "SignScribe"


def test_predict_image_and_frame_no_hand_blank_image(app_client):
    client, _ = app_client
    png = encode_png_bytes(160, 160, (220, 225, 230))

    r_img = client.post(
        "/api/v1/predict/image",
        data={"image": (io.BytesIO(png), "blank.png"), "mode": "landmark_core"},
        content_type="multipart/form-data",
    )
    assert r_img.status_code == 200
    data = r_img.get_json()
    assert data["status"] == "no_hand"
    assert data["hand_detected"] is False
    assert data["gesture_id"] is None

    b64 = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    r_frame = client.post(
        "/api/v1/predict/frame",
        json={"image_base64": b64, "mode": "landmark_core"},
    )
    assert r_frame.status_code == 200
    assert r_frame.get_json()["status"] == "no_hand"


def test_predict_validation_errors(app_client):
    client, _ = app_client

    # Missing file
    r1 = client.post("/api/v1/predict/image", data={}, content_type="multipart/form-data")
    assert r1.status_code == 400
    assert r1.get_json()["error"]["code"] == "missing_image"

    # Invalid image bytes
    r2 = client.post(
        "/api/v1/predict/image",
        data={"image": (io.BytesIO(b"corrupted"), "bad.png")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400
    assert r2.get_json()["error"]["code"] == "invalid_image"

    # Invalid mode
    png = encode_png_bytes(128, 128)
    r3 = client.post(
        "/api/v1/predict/frame",
        json={"image_base64": base64.b64encode(png).decode("ascii"), "mode": "bad_mode"},
    )
    assert r3.status_code == 400
    assert r3.get_json()["error"]["code"] == "invalid_mode"

    # Non-existent API route returns clean JSON 404
    r4 = client.get("/api/v1/does_not_exist")
    assert r4.status_code == 404
    assert r4.get_json()["error"]["code"] == "not_found"
