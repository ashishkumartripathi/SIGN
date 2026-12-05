# Signary — Testing & Verification Report

Last reconciled: **2026-12-05**. All results below are strictly categorized into **Verified**, **Partially verified**, **Not verified**, and **Failed** based solely on runs executed against the reconciled workspace.

---

## 1. Verified (Observed Passing in Current Workspace)

### A. Backend Test Suite (`pytest`)
Command (`backend/`):
```powershell
..\.venv\Scripts\python.exe -m pytest -v
```
Result: **`88 passed, 1 warning in 55.22s`** (Python `3.13.9`, `pytest 9.2.0`; warning is upstream `fastapi/telemetry/_api.py` `DeprecationWarning` on `opentelemetry._logs`).

| File | Passed | Coverage |
| --- | --- | --- |
| `tests/test_api.py` | `20` | Health, `/gestures?engine=landmark_core`, `/model/info`, `/predict/frame`, `/predict/image`, invalid MIME/upload/margin bounds, security headers |
| `tests/test_imageops.py` | `10` | Image decoding, JPEG/PNG/WebP validation, decompression-bomb pixel guard, base64 bounds |
| `tests/test_numpy_cnn.py` | `7` | NumPy forward pass vs TensorFlow/Keras weights parity (`signary-cnn-v1`) |
| `tests/test_pipeline.py` | `11` | End-to-end vision pipeline gating, `no_hand`, crop framing, model metadata attachment |
| `tests/test_rejection.py` | `11` | Confidence threshold, runner-up margin rejection, unknown/uncertain decision states |
| `tests/test_training_and_dataset.py` | `5` | Refusing promotion of failed CNN model, consent & traversal/duplicate checks, group split without subject/session leakage, `train_landmark` + promotion + rollback, operator auth boundary & zero frame persistence on inference |
| `tests/test_vision.py` | `15` | NaN/collapsed landmark validation, all `12` `landmark_core` gestures, rotation/scale/left-hand invariance, unsupported pose rejection |
| `tests/test_vocabulary.py` | `9` | Vocabulary completeness, duplicate `A_aug` merge, `CORE_LANDMARK_VOCABULARY` consistency |

### B. Frontend Typecheck, Unit Tests & Production Build
Commands (`frontend/`):
```powershell
npx tsc --noEmit -p tsconfig.app.json
npx vitest run
npm run build
```
Results:
- `tsc --noEmit -p tsconfig.app.json`: **0 errors**
- `vitest run`: **`1 passed (13 tests)`** in `src/lib/transcript.test.ts` (`3.79s`)
- `npm run build` (`tsc -b && vite build`): **421 modules transformed**, built in `5.45s` into `backend/frontend_dist/` (`index.html`, CSS, lazy chunks `HandField3D`, `DatasetStudio`, `RecognitionApp`, `motion`, `index`, `three`)

### C. Live FastAPI/Uvicorn HTTP Smoke Verification (`backend/run.py`)
Verified live server process on `http://127.0.0.1:8000`:
- `GET /api/v1/health` -> `200 OK` (`status: ok`, `defaultEngine: landmark_core`, `engines: 2`)
- `GET /`, `GET /app`, `GET /dataset` -> `200 OK` (SPA bundle served)
- `GET /LICENSE` -> `200 OK`
- `GET /api/v1/gestures?engine=landmark_core` -> `200 OK`
- `GET /api/v1/model/info` -> `200 OK`
- `GET /api/v1/models` -> `200 OK`
- `GET /api/v1/dataset` (default config) -> `403 Forbidden` (`dataset_capture_disabled`)
- `POST /api/v1/predict/image` -> `200 OK` (`no_hand`, measured **`1,028.85–1,098.63 ms`** across 5 requests)
- `POST /api/v1/predict/frame` -> `200 OK` (`no_hand`, measured **`1,041.87–1,175.91 ms`** across 5 requests)
- `POST /api/v1/predict/frame?engine=asl_cnn` -> `200 OK` (`no_hand` with `usable: false`, `status: failed_evaluation`, and `modelWarning`)

---

## 2. Partially Verified

- **`signary-landmark-core-v1` (`landmark_core`)**: Verified on `120/120` synthetic perturbed 21-landmark poses (classifier-only median latency `2.61 ms`, p95 `3.495 ms`), plus rotation/scale/left-hand invariance tests. Because `landmark_core` uses uncalibrated deterministic geometric rules (`trained: false`, `calibrated: false`) and `humanCorpusEvaluation` is `null`, **real-world accuracy on diverse human webcam recordings is not yet measured**.
- **CPU Frame Throughput**: Verified functional over HTTP, but Windows CPU `HandLandmarker` (`IMAGE` mode) latency (~`1.03–1.18 s` per frame) exceeds the nominal `250 ms` (`4 fps`) polling interval and degrades live camera throughput to roughly ~1 fps on CPU.

---

## 3. Not Verified

- **Live Chrome DevTools UI Walkthrough**: Blocked in this environment because Chrome DevTools MCP could not locate an active browser `DevToolsActivePort`. Visual rendering, client-side routing interactions, and WebGL canvas behavior in Chrome remain unverified live.
- **Physical Webcam & Real User E2E Session**: Live `getUserMedia()` webcam capture, hand framing UX, and multi-gesture transcript composition with real human hands were not run.
- **Environmental Robustness**: Multi-signer, skin-tone, lighting, occlusion, motion-blur, and cross-browser tests have not been executed.

---

## 4. Failed

- **Inherited ASL CNN (`signary-cnn-v1`) External Corpus Evaluation (`docs/eval_smoke/report.json`)**:
  - Corpus: `26` external images (`1` per class `A`–`Z` from `Marxulia/asl_sign_languages_alphabets_v03`).
  - Product Top-1 Accuracy: **`0.0385` (`3.85%`, `1/26` correct — chance level)**.
  - Coverage: `0.6923` (`18/26` answered); Top-1 Accuracy When Answered: `0.0556` (`1/18`); Macro-F1: `0.0192`.
  - Confirmed across an 18-variant preprocessing sweep. Status remains **`failed_evaluation`** (`usable: false`, `validated: false`), blocked from default activation and blocked from promotion in `ModelRegistry`.
