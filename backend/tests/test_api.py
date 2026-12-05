from __future__ import annotations

import base64

from conftest import encode, make_image

PNG = encode(make_image(160, 120))
PNG_B64 = base64.b64encode(PNG).decode()


def test_health_reports_ready(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["checks"] == {"registry": "ok", "classifier": "ok", "detector": "ok"}
    assert body["model"]["loaded"] is True


def test_vocabulary_endpoint_documents_scope(client):
    response = client.get("/api/v1/gestures")
    assert response.status_code == 200
    body = response.json()
    assert body["counts"] == {"letters": 26, "controls": 3, "total": 29}
    # The scope statement is a product requirement, not decoration.
    assert body["scope"]["isFullLanguageTranslation"] is False
    assert body["scope"]["supportsMotion"] is False
    assert body["motionLetters"] == ["j", "z"]
    assert len(body["gestures"]) == 29


def test_model_info_exposes_policy_and_provenance(client):
    response = client.get("/api/v1/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["decisionPolicy"]["confidenceThreshold"] > 0
    assert body["decisionPolicy"]["marginThreshold"] > 0
    assert "runtime" in body


def test_predict_image_multipart(client, stub_service):
    response = client.post(
        "/api/v1/predict/image",
        files={"file": ("hand.png", PNG, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "recognized"
    assert body["gesture"]["label"] == "A"
    assert body["source"] == "image"
    assert stub_service.calls[-1]["bytes"] == len(PNG)


def test_predict_image_accepts_json_base64(client):
    response = client.post("/api/v1/predict/image", json={"imageBase64": PNG_B64})
    assert response.status_code == 200
    assert response.json()["status"] == "recognized"


def test_predict_frame_accepts_data_uri(client):
    response = client.post(
        "/api/v1/predict/frame",
        json={"image": "data:image/png;base64," + PNG_B64},
    )
    assert response.status_code == 200
    assert response.json()["source"] == "frame"


def test_missing_file_field_is_a_400(client):
    response = client.post("/api/v1/predict/image", files={"wrong": ("x.png", PNG, "image/png")})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_unsupported_content_type_is_a_400(client):
    response = client.post(
        "/api/v1/predict/image",
        content=b"hello",
        headers={"Content-Type": "text/plain"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_oversized_multipart_upload_is_a_413(client):
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * (70 * 1024)
    response = client.post(
        "/api/v1/predict/image",
        files={"file": ("big.png", oversized, "image/png")},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_declared_oversized_content_length_is_rejected_early(client):
    response = client.post(
        "/api/v1/predict/image",
        content=b"x",
        headers={"Content-Type": "multipart/form-data; boundary=x", "Content-Length": str(99 * 1024 * 1024)},
    )
    assert response.status_code == 413


def test_frame_validation_rejects_short_payload(client):
    response = client.post("/api/v1/predict/frame", json={"image": "short"})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["details"]


def test_frame_validation_rejects_unknown_fields(client):
    response = client.post(
        "/api/v1/predict/frame",
        json={"image": PNG_B64, "unexpected": True},
    )
    assert response.status_code == 422


def test_frame_threshold_override_is_bounded(client):
    response = client.post(
        "/api/v1/predict/frame",
        json={"image": PNG_B64, "confidenceThreshold": 0.0},
    )
    assert response.status_code == 422


def test_request_id_is_echoed_and_present_on_errors(client):
    supplied = "abc123def456"
    ok = client.get("/api/v1/health", headers={"X-Request-Id": supplied})
    assert ok.headers["X-Request-Id"] == supplied

    error = client.get("/api/v1/nope", headers={"X-Request-Id": supplied})
    assert error.status_code == 404
    assert error.json()["error"]["requestId"] == supplied
    assert error.json()["error"]["code"] == "not_found"


def test_unsafe_request_id_is_replaced(client):
    response = client.get("/api/v1/health", headers={"X-Request-Id": "bad id with spaces"})
    assert response.headers["X-Request-Id"] != "bad id with spaces"
    assert len(response.headers["X-Request-Id"]) >= 8


def test_method_not_allowed_is_mapped(client):
    response = client.put("/api/v1/health")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


def test_api_index_lists_endpoints(client):
    body = client.get("/api").json()
    assert body["prefix"] == "/api/v1"
    assert any(ep.endswith("/predict/frame") for ep in body["endpoints"])


def test_response_time_header_present(client):
    response = client.get("/api/v1/health")
    assert float(response.headers["X-Response-Time-Ms"]) >= 0


def test_internal_error_is_not_leaked(client, stub_service):
    from app.errors import InferenceFailed

    stub_service.raise_on_predict = InferenceFailed(internal="secret/inner/path.py line 42")
    response = client.post("/api/v1/predict/image", files={"file": ("hand.png", PNG, "image/png")})
    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "inference_failed"
    assert "secret" not in str(body)


def test_landmark_core_vocabulary_and_engine_info(client):
    res_core = client.get("/api/v1/gestures?engine=landmark_core")
    assert res_core.status_code == 200
    body = res_core.json()
    assert body["engine"] == "landmark_core"
    assert body["engineType"] == "deterministic_geometric_rules"
    assert body["scope"]["trained"] is False
    assert body["counts"]["total"] == 12

    res_info = client.get("/api/v1/model/info")
    assert res_info.status_code == 200
    info = res_info.json()
    assert info["defaultEngine"] == "landmark_core"
    assert info["engines"]["landmark_core"]["trained"] is False
    assert info["engines"]["asl_cnn"]["usable"] is False

