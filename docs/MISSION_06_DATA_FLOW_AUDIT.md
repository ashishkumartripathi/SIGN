# Signary Mission 06 — End-to-End Privacy & Data Flow Audit

**Branch:** `feature/mission-06-privacy-foundation`  
**Audit Method:** Direct code inspection of backend (`backend/app/**`, `backend/training/**`), frontend (`frontend/src/**`), and configuration (`backend/app/config.py`, `backend/app/logging_setup.py`, `backend/app/main.py`).  
**Baseline Rule:** Live inference endpoints operate strictly in memory unless explicit operator data capture (`SIGNARY_ENABLE_DATA_CAPTURE=true`) and participant consent are active.

---

## 1. End-to-End 12-Stage Data Flow Trace

| Stage | Pipeline Step | Primary Code Location | Data Handled | Residence & Lifetime |
|---|---|---|---|---|
| **1** | Browser Camera Capture | [useCamera.ts](../frontend/src/lib/useCamera.ts) | `MediaStream` video (`facingMode: 'user'`, `1280x720`, `audio: false`) + canvas JPEG frame snapshot | Browser RAM only; tracks stopped on `stop()` and React unmount; requires HTTPS or `localhost` (`window.isSecureContext`). |
| **2** | Frame / Image Transmission | [api.ts](../frontend/src/lib/api.ts), [routes.py](../backend/app/routes.py) | JSON `base64` (`POST /api/v1/predict/frame`, `/predict/sequence`) or multipart image (`POST /api/v1/predict/image`) | HTTP request body up to `max_base64_chars` / `max_upload_bytes` in transit only. |
| **3** | Frame Decoding & Validation | `backend/app/vision/imageops.py`, [routes.py](../backend/app/routes.py) | Raw compressed image bytes -> EXIF-transposed RGB `np.ndarray` (`max_image_pixels=24_000_000`) | Python process RAM; discarded at request completion. |
| **4** | Hand Detection (MediaPipe) | `backend/app/vision/hand_detector.py`, [services.py](../backend/app/services.py) | RGB array -> up to 2 `HandObservation` objects (`landmarks` `(21, 3)`, `handedness`, `bbox`, `score`) | Process RAM in `RunningMode.IMAGE` / thread-local detector instances. |
| **5** | Landmark Normalization & Feature Extraction | `backend/app/landmark_core/features.py`, [services.py](../backend/app/services.py) | Normalized 21-point coordinates, canonical flat pose (`63` floats), extended `79`-float feature vector | Request RAM during inference; persisted ONLY if captured via `DatasetStore.add_sample()`. |
| **6** | Temporal Sequence Buffering | `backend/app/temporal/buffer.py`, [services.py](../backend/app/services.py), [routes.py](../backend/app/routes.py) | Sliding window of per-frame multi-hand landmarks keyed by `sessionId` (`max_sessions=64`, `max_age_ms=2500.0`, `max_gap_ms=900.0`) | Process RAM only; bounded FIFO eviction, TTL expiration, `resetBuffer`, and explicit `DELETE /api/v1/predict/sequence/{session_id}`. |
| **7** | Recognition Output & Frontend Transcript | [services.py](../backend/app/services.py), [transcript.ts](../frontend/src/lib/transcript.ts) | Gesture label, confidence, margin, alternatives, optional `debugPreview` crop (`includePreview=true`), browser text buffer (`maxLength=400`) | HTTP JSON response + browser React state (`localStorage` is NOT used for transcript or `operatorToken`). |
| **8** | Dataset & Privacy Operator Endpoints | [dataset_routes.py](../backend/app/dataset_routes.py), [DatasetStudio.tsx](../frontend/src/pages/DatasetStudio.tsx) | `SampleCaptureRequest`, `ConsentWithdrawRequest`, `RetentionPurgeRequest`, `subject_id`, `dataset_id`, `label` | Requires `SIGNARY_ENABLE_DATA_CAPTURE=true` + Bearer `SIGNARY_OPERATOR_TOKEN` (or unproxied loopback when token unset). |
| **9** | Dataset & Consent Persistence | [store.py](../backend/app/dataset/store.py), [consent.py](../backend/app/dataset/consent.py) | Raw PNGs (`data/raw/<dataset_id>/<label>/<sample_id>.png`), `manifest.jsonl` (`feature_vector`, `image_sha256`, `subject_id`, `consent_id`), `consent_records.jsonl` | Persistent filesystem under `SIGNARY_DATA_DIR`; deleted atomically via sample/subject/retention endpoints. |
| **10** | Training & Model Registry Artifacts | [train_landmark.py](../backend/training/train_landmark.py), `backend/app/model_registry.py` | Reads `feature_vector` + `label`; writes `model.pkl` (`pipeline`, `classes`, `algorithm`, `version`) and `manifest.json` (`id`, `dataset_id`, `metrics`, `validated`) | Disk under `SIGNARY_MODEL_DIR/landmark_ml/<model_id>/`. Raw PNGs, raw `feature_vector`s, and `subject_id`s are NOT written into `model.pkl` or `manifest.json`. |
| **11** | Operator Boundary & Security Audit | [dataset_routes.py](../backend/app/dataset_routes.py), [privacy_audit.py](../backend/app/privacy_audit.py) | `SecurityAuditLog` hash-chained JSONL under `SIGNARY_DATA_DIR/audit/security_audit.jsonl` + Bearer token check via `hmac.compare_digest` | Audit records written lazily ONLY when `SIGNARY_ENABLE_DATA_CAPTURE=true`; credentials/images/landmarks redacted via `FORBIDDEN_AUDIT_KEYS`. |
| **12** | Logging, Error Handling & Telemetry | [logging_setup.py](../backend/app/logging_setup.py), [main.py](../backend/app/main.py) | JSON stdout logs (`ts`, `level`, `logger`, `message`, `requestId`, `method`, `path`, `status`, `durationMs`) | `stdout` only unless externally collected; `RequestValidationError` logs ONLY `field` and `msg`, omitting raw `input`. |

---

## 2. Per-Category Data Inventory & Audit Questions

### Category A — Camera Frames & Uploaded Images (`/predict/frame`, `/predict/image`, `/predict/sequence`)
- **What enters:** Base64-encoded PNG/JPEG/WEBP frames or multipart image uploads.
- **Where stored:** **Nowhere on disk.** Decoded in memory, passed to `HandDetector`, garbage-collected when the request returns. Verified by `test_zero_frame_or_landmark_leak_during_inference_and_logging`.
- **Logs / Error Reports / Serialization:** Never logged. `handle_validation_error` in [main.py](../backend/app/main.py) explicitly logs `[ {"field": ..., "msg": ...} ]` without echoing `input`.
- **Exposed back to client:** `debugPreview` (cropped hand PNG base64) is returned **only** if the caller passes `includePreview=true`.
- **Retention & Deletion:** Zero retention; lives only for request duration (`total` ms).
- **Sensitivity:** High — video frames of faces, bystanders, or home environments are personal image data; even cropped hands reveal skin characteristics, jewelry, scars, or hand geometry.

### Category B — MediaPipe 21-Point Landmarks & Multi-Hand Observations
- **What enters / derives:** `(21, 3)` 3D normalized landmarks + handedness + confidence computed in RAM from decoded frames.
- **Where stored:** During live inference (`/predict/*`), held in RAM only (not written to disk). During explicit dataset capture (`POST /api/v1/dataset/samples`), the canonicalized 63-float pose and extended `79`-float `feature_vector` are saved into `SIGNARY_DATA_DIR/raw/<dataset_id>/manifest.jsonl`.
- **Identifiability Finding (CRITICAL):** 21-point hand landmarks and derived bone-length ratios are **NOT anonymous**. Across repeated sessions, hand proportions and pose geometry constitute **biometric-adjacent, linkable pseudonymous data** when paired with `subject_id`, `session_id`, `image_sha256`, or capture timestamps.
- **Deletion:** `delete_sample()` and `delete_subject_data()` rewrite `manifest.jsonl` atomically via `os.replace` AND unlink the matching PNG files so derived landmark vectors never survive after raw image deletion.

### Category C — Temporal Landmark Sequences (`POST /api/v1/predict/sequence`)
- **What enters / derives:** Stateless `frames[]` arrays OR incremental single-frame updates keyed by `sessionId` (`^[a-zA-Z0-9_-]{1,64}$`).
- **Where stored:** In-process RAM inside `SessionBufferStore` only (`SIGNARY_DATA_DIR` is untouched).
- **Bounds & Clearing:** Evicts oldest sessions past `max_sessions=64`, prunes stale samples after `max_age_ms=2500.0`, resets across frame gaps `>900.0 ms`, clears on `resetBuffer=true`, and now supports explicit deletion via `DELETE /api/v1/predict/sequence/{session_id}`.

### Category D — Recognition Results & Frontend Transcripts
- **What derives:** Predicted gesture label, alternatives, and committed text characters/words constructed by [transcript.ts](../frontend/src/lib/transcript.ts).
- **Where stored:** React component state in browser memory (max `400` chars). Neither `localStorage` nor `sessionStorage` stores transcript text or operator tokens.

### Category E — Captured Dataset Samples (`SIGNARY_DATA_DIR/raw/<dataset_id>/`)
- **What stored:** `<label>/<sample_id>.png` + `manifest.jsonl` metadata (`sample_id`, `label`, `subject_id`, `session_id`, `consent_id`, `consent_purpose`, `consent_version`, `image_sha256`, `feature_vector`, `created_at`).
- **Collection Guard:** Disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false` -> `403 dataset_capture_disabled`). Even when enabled, requires explicit `consent_granted=true`, non-withdrawn status in `ConsentLedger`, and valid operator authorization.
- **Retention & Deletion:** Governed by `SIGNARY_DATASET_RETENTION_DAYS` (default `30`), manual operator purge (`POST /api/v1/dataset/retention/purge`), per-sample deletion (`DELETE /api/v1/dataset/{dataset_id}/samples/{sample_id}`), and per-subject deletion (`DELETE /api/v1/dataset/subjects/{subject_id}`).

### Category F — Training, Evaluation & Model Registry Artifacts (`SIGNARY_MODEL_DIR`)
- **What stored:** `model.pkl` (scikit-learn classifier + class names) and `manifest.json` (aggregate metrics, `dataset_id`, `validated` flag). Prebuilt `signary-cnn-v1` weights carry SHA-256 verification (`status: failed_evaluation`, unusable by default).
- **Leakage Assessment:** Verified in [train_landmark.py](../backend/training/train_landmark.py): neither `model.pkl` nor `manifest.json` embeds raw PNGs, individual `feature_vector` rows, or `subject_id` identifiers. (`dataset_version` records `<dataset_id>:<sample_count>` only.) Note: small sample sizes remain subject to theoretical model inversion/membership inference risk if exported outside trusted operator bounds.

### Category G — Consent & Security Audit Records (`SIGNARY_DATA_DIR/consent/`, `SIGNARY_DATA_DIR/audit/`)
- **Consent Ledger:** `consent_records.jsonl` stores `consent_id`, `action` (`grant`|`withdraw`), `subject_id`, `dataset_id`, `purpose`, `consent_version`, `reconsented`, `recorded_at`, `reason`. Contains **no** images or landmarks.
- **Security Audit Log:** `security_audit.jsonl` stores SHA-256 hash-chained events (`event_id`, `ts`, `request_id`, `event_type`, `outcome`, `actor`, `client_host`, `details`, `prev_hash`, `entry_hash`). Automatically redacts any key in `FORBIDDEN_AUDIT_KEYS` (`image`, `image_base64`, `feature_vector`, `landmarks`, `token`, `authorization`, `password`, `secret`, etc.), truncates strings `>256` chars, and redacts sequences `>16` items. Written **only** when `SIGNARY_ENABLE_DATA_CAPTURE=true` so disabled mode creates zero files on disk.
