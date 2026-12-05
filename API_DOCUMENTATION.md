# API Documentation — SignScribe v1

**Base URL**: `/api/v1`  
**Content Types**: `application/json`, `multipart/form-data`  
**Upload Limit**: 5 MB (`SIGNSCRIBE_MAX_UPLOAD_BYTES`)

---

## 1. Endpoints Overview

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service readiness, MediaPipe HandLandmarker status, available modes |
| `GET` | `/api/v1/gestures` | Documented gesture vocabulary (`?mode=landmark_core` or `asl_cnn`) |
| `GET` | `/api/v1/model/info` | Active model versions, confidence/margin thresholds, health snapshot |
| `POST` | `/api/v1/predict/image` | Single image upload inference (`multipart/form-data`, field `image`) |
| `POST` | `/api/v1/predict/frame` | Base64 webcam frame inference (`application/json`, field `image_base64`) |
| `GET` | `/api/v1/dataset` | List local datasets and sample counts |
| `GET` | `/api/v1/dataset/<dataset_id>` | Detailed summary for a local dataset |
| `POST` | `/api/v1/dataset/samples` | Consent-gated sample capture with hand & duplicate validation |
| `POST` | `/api/v1/dataset/<dataset_id>/train` | Run group-aware split, train landmark ML candidates, and evaluate |
| `GET` | `/api/v1/models` | List versioned model registry entries and promotion history |
| `POST` | `/api/v1/models/<version>/promote` | Promote a validated model version to active |
| `POST` | `/api/v1/models/rollback` | Roll back active model family to prior validated version |

---

## 2. Prediction Request & Response Schemas

### `POST /api/v1/predict/image`
- **Form Fields**:
  - `image` (required): JPEG, PNG, WEBP, or BMP image (`32x32` to `4096x4096`, `<= 5 MB`)
  - `mode` (optional): `landmark_core` (default), `landmark_ml`, or `asl_cnn`

### `POST /api/v1/predict/frame`
```json
{
  "image_base64": "data:image/jpeg;base64,/9j/4AAQ...",
  "mode": "landmark_core"
}
```

### Standard Prediction Response (`200 OK`)
```json
{
  "status": "recognized",
  "mode": "landmark_core",
  "hand_detected": true,
  "hand_count": 1,
  "handedness": "Right",
  "edge_clipped": false,
  "gesture_id": "open_palm",
  "display_name": "Open Palm",
  "meaning": "HELLO",
  "text_token": "HELLO",
  "action": "append_word",
  "confidence": 0.9142,
  "margin": 0.8511,
  "rejection_reason": null,
  "top_candidates": [
    {
      "gesture_id": "open_palm",
      "display_name": "Open Palm",
      "meaning": "HELLO",
      "score": 0.94,
      "probability": 0.9142
    }
  ],
  "landmarks": [{ "x": 0.51, "y": 0.72, "z": -0.01 }],
  "connections": [[0, 1], [1, 2]],
  "bbox": { "x_min": 0.34, "y_min": 0.22, "x_max": 0.67, "y_max": 0.74 },
  "finger_states": {
    "thumb": "extended",
    "index": "extended",
    "middle": "extended",
    "ring": "extended",
    "pinky": "extended"
  },
  "model_version": "landmark-core-v1.0.0",
  "latency_ms": 18.4
}
```

### Rejection Statuses (`200 OK`)
- `status: "no_hand"`: 0 valid hands detected; `landmarks` is `[]`, `gesture_id` is `null`.
- `status: "uncertain"`: hand detected, but confidence or top-2 margin fell below rejection thresholds.
- `status: "unsupported"`: pose does not match a supported vocabulary class or CNN returned `"nothing"`.

---

## 3. Error Format

All client/validation/server errors return structured JSON without stack traces or internal paths:

```json
{
  "error": {
    "code": "invalid_image",
    "message": "Uploaded content could not be verified as a valid image."
  }
}
```

Common error codes: `missing_image` (`400`), `invalid_image` (`400`), `invalid_base64` (`400`), `image_too_small` (`400`), `payload_too_large` (`413`), `unsupported_format` (`415`), `consent_required` (`403`), `duplicate_image` (`409`), `near_duplicate_pose` (`409`), `sample_validation_failed` (`422`), `model_unavailable` (`503`).
