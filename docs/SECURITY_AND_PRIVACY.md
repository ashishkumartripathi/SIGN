# Signary — Security & Privacy Architecture

Last reconciled: **2026-12-05** against [`backend/app/main.py`](../backend/app/main.py), [`backend/app/routes.py`](../backend/app/routes.py), [`backend/app/dataset_routes.py`](../backend/app/dataset_routes.py), and [`backend/app/dataset/store.py`](../backend/app/dataset/store.py).

---

## 1. Frame Privacy vs. Operator Dataset Capture (Actual Implementation)

Previous documentation claimed Signary contained no dataset-collection endpoint. That is no longer accurate after merging the dataset capture and training workflow:

1. **Zero Retention on Live Inference (`/api/v1/predict/frame`, `/api/v1/predict/image`)**:
   - Uploaded images and webcam frames are decoded in RAM (`io.BytesIO` -> NumPy array), classified, and discarded immediately upon response completion.
   - Inference routes never write images, crops, landmarks, or transcript text to `SIGNARY_DATA_DIR` or any database.
   - Logging emits structured operational metadata only (`request_id`, latency, status), never raw pixel payloads or base64 strings.

2. **Operator-Gated Local Dataset Capture (`/api/v1/dataset/*`)**:
   - The routes under `/api/v1/dataset/*`, `POST /api/v1/models/{model_id}/promote`, and `POST /api/v1/models/rollback` **are mounted** in [`backend/app/main.py`](../backend/app/main.py).
   - **Disabled by default**: `SIGNARY_ENABLE_DATA_CAPTURE` defaults to `false` in [`backend/app/config.py`](../backend/app/config.py). Every protected endpoint rejects requests with **HTTP `403` (`dataset_capture_disabled`)** unless explicitly enabled by the operator.
   - **Operator boundary (`require_operator_access`)**: When `SIGNARY_ENABLE_DATA_CAPTURE=true`:
     - If `SIGNARY_OPERATOR_TOKEN` is configured, callers must supply `Authorization: Bearer <token>`, compared via constant-time `hmac.compare_digest`.
     - If `SIGNARY_OPERATOR_TOKEN` is empty, only loopback client hosts (`127.0.0.1`, `::1`, `localhost`, `testclient`) are permitted.
   - **Explicit consent enforcement**: `POST /api/v1/dataset/samples` checks `consent_granted === true` server-side before decoding or persisting any bytes; omitting consent returns **HTTP `403` (`consent_required`)**.

---

## 2. Input Validation & Resource Bounds

- **Upload size limits**:
  - `POST /api/v1/predict/image` (multipart): checked via `Content-Length` pre-guard and buffered read limit (`SIGNARY_MAX_UPLOAD_BYTES`, default `8,388,608` bytes / 8 MiB).
  - `POST /api/v1/predict/frame` & JSON base64 payloads: capped by `SIGNARY_MAX_BASE64_CHARS` (`12,582,912`) and `SIGNARY_MAX_FRAME_BYTES` (`3,145,728` bytes / 3 MiB).
- **Decompression-bomb protection**: `decode_rgb` verifies MIME/header validity (`image/jpeg`, `image/png`, `image/webp`) and rejects images exceeding `SIGNARY_MAX_IMAGE_PIXELS` (`24,000,000` pixels).
- **Strict request schemas**: Pydantic models (`FrameRequest`, `ImageUrlRequest`, `SampleCaptureRequest`, `TrainRequest`, `RollbackRequest`) use `ConfigDict(extra="forbid")`, rejecting unknown fields and bounding `confidenceThreshold` (`[0.2, 0.99]`) and `marginThreshold` (`[0.0, 0.99]`) so clients cannot disable rejection.
- **Path-traversal defense**: `DatasetStore` validates `dataset_id`, `label`, `subject_id`, and `session_id` against strict safe-slug allowlists (`[A-Za-z0-9_-]`) and verifies resolved target paths stay within `SIGNARY_DATA_DIR`.

---

## 3. Model Integrity & Promotion Guardrails

- **SHA-256 verification**: Inherited binary weights (`signary-cnn-v1/model.h5` and `labels.json`) are hash-checked against [`backend/models/registry.json`](../backend/models/registry.json) at load time (`backend/app/model_registry.py`); tampered or mismatched files fail integrity validation.
- **Evaluation gating**: `signary-cnn-v1` is recorded as `status: "failed_evaluation"`, `usable: false`, `validated: false`. `ModelRegistry.promote()` refuses to activate or promote any unusable or unvalidated model entry.

---

## 4. HTTP Security Headers & CORS

[`backend/app/main.py`](../backend/app/main.py) attaches the following middleware safeguards:
- Default CORS allow-list restricted to local Vite dev origins (`http://localhost:5173`, `http://127.0.0.1:5173`) over `GET` and `POST`.
- Response headers set on every HTTP response:
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: no-referrer`
  - `Content-Security-Policy` restricting script/connect origins and blocking frame ancestors (`frame-ancestors 'none'`)
  - `X-Request-ID` correlation identifier

---

## 5. Known Residual Security Considerations

1. **Reverse-proxy loopback spoofing if misconfigured**: If an operator sets `SIGNARY_ENABLE_DATA_CAPTURE=true` behind a reverse proxy running on `127.0.0.1` **without** setting `SIGNARY_OPERATOR_TOKEN`, forwarded external requests appear from `127.0.0.1` and would bypass loopback host checking. Production deployments enabling dataset routes **must** configure a high-entropy `SIGNARY_OPERATOR_TOKEN` (or leave `SIGNARY_ENABLE_DATA_CAPTURE=false`).
2. **Process-local rate limiting**: Inference routes bound worker concurrency via a bounded thread pool (`SIGNARY_INFERENCE_WORKERS=2`, `SIGNARY_INFERENCE_QUEUE_TIMEOUT=5.0`), but there is no distributed/IP rate limiter at the application layer; reverse-proxy rate limiting is recommended for internet-facing deployments.
3. **Unauthenticated read of `/api/v1/models`**: Model registry public metadata (`GET /api/v1/models`) is readable intentionally for transparency (`failed_evaluation` status visibility), while mutating `/promote` and `/rollback` require operator authorization.
