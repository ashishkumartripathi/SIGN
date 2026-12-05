# Testing & Verification Report — SignScribe

**Test Date**: 2026-12-05  
**Environment**: Windows, Python 3.13.9 (`.venv`), Node.js v24.11.1, TypeScript 5.7, Vite 6.4.6

---

## 1. Automated Backend Suite (`pytest`)

Command executed after final code edit (`backend/app/vision/cnn_classifier.py`):
```powershell
.\.venv\Scripts\python.exe -m pytest -v backend/tests
```
**Result**: **25 passed, 0 failed, 0 warnings** (`36.27s`).

### Coverage Breakdown
- **Vision & Preprocessing (`backend/tests/test_vision.py`)**:
  - Valid PNG decoding and RGB shape verification.
  - Rejection of oversized payloads (`payload_too_large`), corrupted bytes (`invalid_image`), malformed base64 (`invalid_base64`), undersized images (`image_too_small`), and unsupported formats (`GIF` -> `unsupported_format`).
  - Rejection of NaN/collapsed 21-landmark arrays (`LandmarkValidationError`).
  - Recognition across all **12 documented `landmark_core` static gestures** (`open_palm`, `closed_fist`, `thumbs_up`, `thumbs_down`, `ok_sign`, `peace_sign`, `pointing_index`, `three_fingers`, `four_fingers`, `i_love_you`, `call_me`, `l_sign`).
  - Scale (`0.65x`), rotation (`28°`), and Left-hand mirroring invariance test (`peace_sign`).
  - Explicit rejection of unsupported pose (ring finger extended only).
  - Loading upstream Keras `sign_language_model.h5` and rejecting blank ROI input (`low_confidence`).
- **REST API v1 (`backend/tests/test_api.py`)**:
  - `GET /api/v1/health` (`200 OK`, MediaPipe `HandLandmarker` ready).
  - `GET /api/v1/gestures?mode=landmark_core` (`12` documented gestures).
  - `GET /api/v1/model/info` (`200 OK`).
  - `POST /api/v1/predict/image` and `POST /api/v1/predict/frame` (data-URI base64) returning `status: "no_hand"` cleanly on blank frames.
  - Validation error handling (`missing_image`, `invalid_image`, `invalid_mode`, JSON `404` for unknown `/api/v1/*` routes).
- **Dataset, Splitting, Training & Registry (`backend/tests/test_training_and_dataset.py`)**:
  - Consent enforcement (`consent_required` when `consent_granted=False`), path traversal rejection (`invalid_identifier`), and SHA-256 duplicate rejection (`duplicate_image`).
  - Leakage-resistant `GroupShuffleSplit` verifying zero overlap of `subject_id::session_id` across train/val/test.
  - End-to-end `train_landmark_model()` candidate selection (`ExtraTrees`, `RandomForest`, calibrated `SVC`), test evaluation (`macro_f1`, `ood_false_acceptance_rate`, latency), versioned promotion, rollback, and rejection of promoting an unvalidated model.

---

## 2. Frontend Build & Route Serving

Command executed in `frontend/`:
```powershell
npm run build
```
**Result**: `tsc -b && vite build` exited with code `0` (`16.91s`), producing route-split bundles under `frontend/dist/`.

Flask SPA & API route verification via `app.test_client()`:
- `GET /` -> `200` (`1302` bytes)
- `GET /app` -> `200` (`1302` bytes)
- `GET /dataset` -> `200` (`1302` bytes)
- `GET /api/v1/health`, `/gestures`, `/model/info`, `/models` -> `200`

---

## 3. Measured Inference Latencies & Benchmarks

1. **Live HTTP Server (`http://127.0.0.1:5000`, warm MediaPipe Tasks 1.3.0)**:
   - `GET /api/v1/health`: `26.05 ms`
   - `POST /api/v1/predict/image` (320×240 PNG, full HTTP multipart + MediaPipe): `109.5 ms – 294.78 ms`
   - `POST /api/v1/predict/frame` (base64 data-URI, full HTTP JSON + MediaPipe): `171.29 ms`
   - *Operational note*: MediaPipe `HandLandmarker` cold initialization on first call took ~32 seconds; startup warmup was added to `backend/run.py` so the server initializes before serving traffic.
2. **Landmark Core Engine (`extract_landmark_features` + `LandmarkCoreClassifier`)**:
   - **Synthetic anatomical benchmark** (120 perturbed poses across 12 classes, ±15° rotation, 0.7×–1.3× scale, L/R mirror): `120/120` (`1.0000` on synthetic fixtures), `median_ms = 2.610 ms`, `p95_ms = 3.495 ms`.
3. **Audited Legacy ASL CNN (`LegacyASLClassifier`)**:
   - Blank 128×128 ROI: `blank_rejected = True`, `reason = low_confidence`, `conf = 0.1318`, `median_ms = 889.15 ms` (down from `1303.82 ms` after switching `.predict()` to eager `model(batch, training=False)`).

---

## 4. Known Gaps & Unverified Items

- **Interactive Browser DevTools Verification**: Blocked in this session because Chrome remote debugging (`DevToolsActivePort`) was not active on the host machine. Frontend runtime compilation, bundle generation, and Flask route delivery passed, while live visual rendering, WebGL canvas interaction, and interactive DOM flows in Chrome remain to be verified by opening `http://127.0.0.1:5000/` in a browser.
- **Physical Webcam & Multi-Subject Human Evaluation**: Automated tests verify synthetic anatomical landmark variations and live MediaPipe blank-frame handling; real human webcam evaluation across varied lighting, skin tones, backgrounds, and real ASL fingerspelling holdout sets has not yet been recorded.
