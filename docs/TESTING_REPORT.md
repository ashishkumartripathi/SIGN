# Signary — Testing & Verification Report

Last updated: **2026-12-05** (Mission 04: Vocabulary Readiness on `feature/mission-04-vocabulary-readiness`). All results below strictly separate **Verified**, **Synthetic-only / Partially verified**, **Not verified**, and **Failed** checks based solely on direct runs in this worktree.

---

## 1. Verified (Observed Passing After Final Edits)

### A. Backend Test Suite (`pytest`)
Command (`backend/`):
```powershell
..\.venv\Scripts\python.exe -m pytest -v
```
Result: **`102 passed, 1 warning in 102.73s`** (Python `3.13.9`, `pytest 9.2.0`; warning is upstream `fastapi/telemetry/_api.py` `DeprecationWarning` on `opentelemetry._logs`).

| File | Passed | Coverage |
| --- | --- | --- |
| `tests/test_api.py` | `20` | Health, `/gestures?engine=landmark_core`, `/model/info` policy match, `/predict/frame`, `/predict/image`, invalid MIME/upload/margin bounds, security headers |
| `tests/test_evaluation_workflow.py` | `3` | `evaluate_landmarks.py`: consent enforcement (`consent_granted=true`), P/R/F1, confusion matrix, rejection & false-accept rates, sequence stability, latency percentiles |
| `tests/test_imageops.py` | `10` | Image decoding, JPEG/PNG/WebP/BMP validation, EXIF & pixel bomb guards, base64 bounds |
| `tests/test_numpy_cnn.py` | `7` | NumPy forward pass vs TensorFlow/Keras parity (`signary-cnn-v1`) |
| `tests/test_pipeline.py` | `11` | End-to-end vision pipeline gating, `no_hand`, crop framing, model metadata |
| `tests/test_rejection.py` | `11` | Confidence threshold, margin rejection, unknown/uncertain decision states |
| `tests/test_training_and_dataset.py` | `5` | Refusing promotion of failed CNN, consent & traversal/duplicate checks, group split without subject/session leakage, `train_landmark` + promotion + rollback, operator boundary & zero inference disk retention |
| `tests/test_vision.py` | `22` | NaN/collapsed check, all `12` gestures (Right & Left), `16:9` / `3:4` aspect projection invariance, rotation/scale invariance, boundary separation (`closed_fist`, `open_palm`, `ok_sign`, sideways thumb, ASL `'U'` OOD rejection), `<10 ms` classifier latency regression guard |
| `tests/test_vocabulary.py` | `9` | Vocabulary completeness, duplicate `A_aug` merge, `CORE_LANDMARK_VOCABULARY` consistency |
| `tests/test_vocabulary_readiness.py` | `4` | Reference 19-sign readiness tally (`1` unambiguous static / `1` orientation caveat / `17` unsupported), `/api/v1/gestures` exposure, `HandDetector` second-hand discard check, participant-level multi-session split isolation |

### B. Frontend Typecheck, Unit/UI Tests & Production Build
Commands (`frontend/`):
```powershell
npx tsc --noEmit -p tsconfig.app.json
npx vitest run
npm run build
```
Results:
- `tsc --noEmit -p tsconfig.app.json`: **0 errors**
- `vitest run`: **`2 test files passed, 20 tests passed`** (`Duration 8.33s`):
  - `src/lib/transcript.test.ts` (`15` tests): stability window, 1-frame flicker tolerance vs 2-miss reset, repeat cooldown for letters, hold-lock duplicate suppression until release for whole-word gestures, controls (`space`, `del`), manual edits
  - `src/app/RecognitionApp.test.tsx` (`5` tests, mocked `getUserMedia` and `api`): camera `NotAllowedError` denied state, `NotFoundError` unavailable state, Pause/Resume & Stop controls, image upload `no_hand` / `uncertain` / API `400` / client non-image error states, manual text editing/undo/clear
- `npm run build` (`tsc -b && vite build`): **421 modules transformed**, built in `5.15s` into `backend/frontend_dist/`

### C. CPU Pipeline & HTTP Transport Profiling
Measured directly against `.venv` and live Uvicorn HTTP (`127.0.0.1:8011`):
- `extract_landmark_features`: `p50 = 0.123 ms`, `p95 = 0.448 ms`
- `LandmarkCoreClassifier.predict`: `p50 = 0.101 ms`, `p95 = 0.304 ms`
- `decode_rgb` (`640×360` JPEG q0.72): `p50 = 1.93 ms`
- `HandDetector.detect` (`640×360` empty frame): `p50 = 11.84 ms`, `p95 = 16.00 ms`
- `TestClient` round-trip: `client p50 = 14.65 ms`, `server total p50 = 10.09 ms`, `p95 = 12.97 ms`
- Live Uvicorn `127.0.0.1` pooled keep-alive (`httpx.Client`): **`p50 = 18.63 ms`, `p95 = 44.49 ms`**
- Live Uvicorn `127.0.0.1` fresh TCP connection: `median = 192.54 ms`
- Live Uvicorn `localhost` fresh TCP connection: **`median = 2,226.01 ms`** (Windows IPv6 `::1` SYN fallback stall when bound only to `127.0.0.1`)

---

## 2. Synthetic-Only / Partially Verified

- **`signary-landmark-core-v1` (`landmark_core`) Gesture Rules**: `22` unit tests verify 12-gesture classification, Left/Right consistency, aspect projection invariance, and synthetic boundary poses cleanly (`120/120` synthetic baseline). **Real-world human webcam accuracy is not yet measured** (`humanCorpusEvaluation: null`).
- **Frontend `/app` UX Suite**: Verified via `@testing-library/react` + `jsdom` with mocked `getUserMedia` and mocked API transport rather than physical webcam video frames.

---

## 3. Not Verified

- **Real Multi-Participant Human Corpus Evaluation**: No consented human dataset is present on disk yet; must be collected and scored via [`REAL_WORLD_EVALUATION_PROTOCOL.md`](REAL_WORLD_EVALUATION_PROTOCOL.md).
- **Live Chrome Browser & Physical Webcam Walkthrough**: Blocked in this environment because Chrome DevTools MCP (`DevToolsActivePort` missing) and physical webcam capture are unavailable.

---

## 4. Failed

- **Inherited ASL CNN (`signary-cnn-v1`) External Corpus Evaluation (`docs/eval_smoke/report.json`)**:
  - `26` external images (`Marxulia/asl_sign_languages_alphabets_v03`), `keras` backend: Top-1 accuracy **`0.0385` (`3.85%`, `1/26` correct — chance level)**, `detectP50 = 146.12 ms`, `classifyP50 = 928.60 ms`, `p50 = 1,073.97 ms`. Permanently marked `failed_evaluation` (`usable: false`, blocked from promotion).
