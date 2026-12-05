# Signary — API Documentation

- **Framework**: FastAPI (`app.main:app`) served by Uvicorn (default `http://127.0.0.1:8000`)
- **API Prefix**: `/api/v1`
- **Interactive Schema**: `/api/docs` (Swagger UI) and `/api/openapi.json`
- **Source of Truth**: [`backend/app/routes.py`](../backend/app/routes.py), [`backend/app/dataset_routes.py`](../backend/app/dataset_routes.py), [`backend/app/schemas.py`](../backend/app/schemas.py)

---

## 1. Error Envelope

All domain errors (`InvalidRequest` 400, `Forbidden` 403, `NotFound` 404, `ConflictError` 409, `PayloadTooLarge` 413, `ServiceUnavailable` 503) return JSON matching `ErrorEnvelope`:

```json
{
  "error": {
    "code": "dataset_capture_disabled",
    "message": "Human-readable explanation without internal paths or stack traces.",
    "requestId": "uuid-or-null"
  }
}
```

FastAPI schema validation errors on malformed request bodies/types return HTTP `422`.

---

## 2. Public Metadata & Health Endpoints

### `GET /api/v1/health`
Returns liveness/readiness checks and active engine summary:
- `status`: `"ok" | "degraded" | "starting"`
- `version`: configured `SIGNARY_VERSION` (default `"1.0.0"`)
- `uptimeSeconds`: float
- `checks`: component readiness map (`registry`, `classifier`, `detector`, `defaultEngine`, etc.)
- `model`: public info for the active default model (`signary-landmark-core-v1`)
- `engines`: integer count of loaded/available engines (currently `2` when `landmark_core` detector and diagnostic `asl_cnn` weights load)

### `GET /api/v1/gestures`
Optional query parameter: `?engine=landmark_core` or `?engine=asl_cnn`.
- With `?engine=landmark_core`: returns `schemaVersion: 2`, `engine: "landmark_core"`, `engineType: "deterministic_geometric_rules"`, `scope` (`isFullLanguageTranslation: false`, `trained: false`, `calibrated: false`), `counts` (`words: 11`, `controls: 1`, `total: 12`), and `gestures` (the 12 `CORE_LANDMARK_VOCABULARY` definitions).
- Without `?engine` (or `?engine=asl_cnn`): returns `activeEngine` (`"landmark_core"`), scope disclosure noting `signary-cnn-v1` failed evaluation (`3.85%`), `counts`, `coreCount: 12`, `motionLetters` (`["J", "Z"]`), `gestures` (29 CNN labels), and `coreGestures` (12 active landmark gestures).

### `GET /api/v1/model/info`
Returns:
- `model`: active model metadata
- `defaultEngine`: configured default engine (`"landmark_core"`)
- `engines`: status of `landmark_core`, `landmark_ml`, and `asl_cnn` (`usable: false`, `status: "failed_evaluation"` for `signary-cnn-v1`)
- `decisionPolicy`: `confidenceThreshold`, `marginThreshold`, `handDetectionConfidence`, `cropPadding`, `minHandFraction`
- `runtime`: live initialization states (`engines`, `registry`, `classifier`, `detector`, `startupError`)

### `GET /api/v1/models`
Returns `ModelRegistry.as_public_manifest()` with `schemaVersion`, `active`, `activeByEngine`, `history`, and every model entry in [`backend/models/registry.json`](../backend/models/registry.json).

---

## 3. Inference Endpoints (Zero Disk Retention)

Image/frame prediction routes process inputs strictly in memory and do not persist frames, crops, or landmarks to disk.

### `POST /api/v1/predict/frame`
Optional query override: `?engine=landmark_core|landmark_ml|asl_cnn`.

Request body (`FrameRequest`, `extra="forbid"`):
```json
{
  "image": "data:image/jpeg;base64,...",
  "capturedAt": 1733380000000,
  "includePreview": false,
  "confidenceThreshold": 0.55,
  "marginThreshold": 0.20,
  "engine": "landmark_core"
}
```
- `image` (required): Base64 JPEG/PNG string (`min_length=32`, max `SIGNARY_MAX_BASE64_CHARS` = `12582912`, decoded bytes bounded by `SIGNARY_MAX_FRAME_BYTES` = `3145728` and `SIGNARY_MAX_IMAGE_PIXELS` = `24000000`).
- `confidenceThreshold` (optional): `[0.2, 0.99]`.
- `marginThreshold` (optional): `[0.0, 0.99]`.

### `POST /api/v1/predict/image`
Optional query override: `?engine=landmark_core|landmark_ml|asl_cnn`.

Supports two `Content-Type` modes:
1. `multipart/form-data`: file field `file` (or `image`), optional form fields `includePreview` (`true`/`1`/`yes`) and `engine`. Max bytes `SIGNARY_MAX_UPLOAD_BYTES` (`8388608`).
2. `application/json` (`ImageUrlRequest`, `extra="forbid"`): `{"imageBase64": "...", "includePreview": false, "engine": "..."}`.

### Inference Response (`PredictResponse`)
```json
{
  "status": "recognized | uncertain | unknown | rest | no_hand",
  "gesture": {
    "id": "open_palm",
    "label": "open_palm",
    "display": "HELLO",
    "kind": "word",
    "meaning": "Four fingers + thumb spread on open palm"
  },
  "confidence": 0.91,
  "margin": 0.65,
  "rejection": { "reason": null, "confidenceAccepted": true },
  "alternatives": [],
  "hand": {
    "detected": true,
    "count": 1,
    "handedness": "Right",
    "score": 0.98,
    "bbox": { "x": 0.2, "y": 0.2, "w": 0.4, "h": 0.4 },
    "tooSmall": false,
    "landmarks": [[0.4, 0.8]]
  },
  "frame": { "width": 640, "height": 480 },
  "timing": { "detect": 420.1, "classify": 2.4, "total": 422.5 },
  "source": "frame | image",
  "model": {
    "id": "signary-landmark-core-v1",
    "version": "1.0.0",
    "engine": "landmark_core",
    "engineType": "deterministic_geometric_rules",
    "usable": true,
    "trained": false,
    "calibrated": false,
    "status": "active"
  },
  "modelWarning": "Optional warning emitted when querying asl_cnn (failed_evaluation)."
}
```

---

## 4. Operator-Gated Dataset & Model Administration Endpoints

Implemented in [`backend/app/dataset_routes.py`](../backend/app/dataset_routes.py) and guarded by `require_operator_access`:
1. If `SIGNARY_ENABLE_DATA_CAPTURE=false` (default): all `/api/v1/dataset*` and mutating `/api/v1/models/*` routes return **`403`** (`code: "dataset_capture_disabled"`).
2. If `SIGNARY_ENABLE_DATA_CAPTURE=true` and `SIGNARY_OPERATOR_TOKEN` is set: requires header `Authorization: Bearer <token>` (constant-time `hmac.compare_digest` verification), else **`403`** (`code: "operator_auth_required"`).
3. If `SIGNARY_ENABLE_DATA_CAPTURE=true` and `SIGNARY_OPERATOR_TOKEN` is empty: permits loopback client addresses only (`127.0.0.1`, `::1`, `localhost`, `testclient`); non-local clients receive **`403`** (`code: "operator_auth_required"`).

| Method | Path | Purpose & Key Errors |
| --- | --- | --- |
| `GET` | `/api/v1/dataset` | List local datasets under `SIGNARY_DATA_DIR`. |
| `GET` | `/api/v1/dataset/{dataset_id}` | Dataset counts by label/subject/session (`404` if absent). |
| `POST` | `/api/v1/dataset/samples` | Capture hand sample (`201`). Requires `consent_granted: true` (else `403 consent_required`). Accepts optional metadata tags (`lighting`, `background`, `distance_tag`). Validates MediaPipe hand detection and rejects exact SHA-256 / near-identical pose duplicates (`409 duplicate_image` / `near_duplicate_pose`) unless `allow_duplicates: true`. |
| `POST` | `/api/v1/dataset/{dataset_id}/train` | Extract features, run group-aware train/val/test split, evaluate `extra_trees`, `random_forest`, and `rbf_svm`, save candidate artifact (`201`), optionally register/promote if `test_macro_f1 >= min_test_f1`. |
| `POST` | `/api/v1/models/{model_id}/promote` | Promote a model ID. Rejects unusable/unvalidated/`failed_evaluation` models with HTTP `400`. |
| `POST` | `/api/v1/models/rollback` | Roll back `model_family` (default `"landmark_ml"`) to prior validated history entry (`400` if no rollback history). |
