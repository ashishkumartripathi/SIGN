# Signary — Deployment & Operations Guide

Last reconciled: **2026-12-05**. Canonical server: **FastAPI + Uvicorn on port `8000`**.

---

## 1. Prerequisites

- Python **3.12** (project tested with `.venv` containing `fastapi==0.165.1`, `uvicorn==0.55.0`, `mediapipe==1.3.0`, `tensorflow==2.22.0`, `scikit-learn==1.9.1`, `numpy==2.0.2`).
- Node.js **20+** & npm (only needed when rebuilding [`frontend/`](../frontend/) into [`backend/frontend_dist/`](../backend/frontend_dist/)).
- MediaPipe landmarker model at [`backend/models/mediapipe/hand_landmarker.task`](../backend/models/mediapipe/hand_landmarker.task).

---

## 2. Quick Start (Windows PowerShell)

```powershell
# Creates .venv if missing, installs requirements, builds frontend if absent, starts Uvicorn on :8000
.\scripts\run.ps1

# Optional flags:
.\scripts\run.ps1 -Port 8100 -Rebuild
```

---

## 3. Manual Setup & Execution

### Backend Setup & Run
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# Start Option A (direct Uvicorn from backend/)
Push-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Pop-Location

# Start Option B (Python launcher from repo root; honors SIGNARY_HOST and SIGNARY_PORT)
.\.venv\Scripts\python.exe backend\run.py
```

### Frontend Build & Dev Server
```powershell
Push-Location frontend
npm install
npm run build        # emits production bundle into ../backend/frontend_dist/
# Or run Vite dev server on http://localhost:5173 (proxies /api -> http://127.0.0.1:8000):
npm run dev
Pop-Location
```

Once running on port `8000`:
- Landing page: `http://127.0.0.1:8000/`
- Recognition studio: `http://127.0.0.1:8000/app`
- Operator dataset studio: `http://127.0.0.1:8000/dataset`
- Swagger API docs: `http://127.0.0.1:8000/api/docs`

---

## 4. Verification Commands

```powershell
# Backend test suite
Push-Location backend
..\.venv\Scripts\python.exe -m pytest -v
Pop-Location

# Frontend typecheck, unit tests, and production build
Push-Location frontend
npx tsc --noEmit -p tsconfig.app.json
npx vitest run
npm run build
Pop-Location
```

---

## 5. Configuration Reference (`backend/app/config.py` & `backend/run.py`)

Defaults are declared in [`backend/.env.example`](../backend/.env.example) (copy to `backend/.env` locally; never commit `.env`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SIGNARY_HOST` | `127.0.0.1` | Bind host used by `backend/run.py` |
| `SIGNARY_PORT` | `8000` | Bind port used by `backend/run.py` |
| `SIGNARY_DEFAULT_ENGINE` | `landmark_core` | Default recognition engine (`landmark_core`, `landmark_ml`, `asl_cnn`) |
| `SIGNARY_MODEL_DIR` | `backend/models` | Model registry and weights directory |
| `SIGNARY_MODEL_ID` | `""` | Optional override for CNN/registry lookup |
| `SIGNARY_INFERENCE_BACKEND` | `auto` | CNN backend preference (`auto`, `tflite`, `numpy`, `keras`) |
| `SIGNARY_PREFER_TFLITE` | `true` | Prefer TFLite when available in `auto` mode |
| `SIGNARY_CONFIDENCE_THRESHOLD` | `0.55` | Minimum score for acceptance |
| `SIGNARY_MARGIN_THRESHOLD` | `0.20` | Minimum lead over runner-up class |
| `SIGNARY_HAND_DETECTION_CONFIDENCE` | `0.55` | MediaPipe detection threshold |
| `SIGNARY_HAND_TRACKING_CONFIDENCE` | `0.5` | MediaPipe tracking threshold |
| `SIGNARY_HAND_MODEL_PATH` | `backend/models/mediapipe/hand_landmarker.task` | MediaPipe HandLandmarker task file |
| `SIGNARY_MAX_HANDS` | `2` | Maximum hands tracked per frame |
| `SIGNARY_CROP_PADDING` | `0.28` | Bounding-box padding for diagnostic CNN crop |
| `SIGNARY_MIN_HAND_FRACTION` | `0.04` | Minimum hand height ratio before `tooSmall` |
| `SIGNARY_MAX_UPLOAD_BYTES` | `8388608` | Max multipart upload bytes (8 MiB) |
| `SIGNARY_MAX_FRAME_BYTES` | `3145728` | Max decoded frame bytes (3 MiB) |
| `SIGNARY_MAX_BASE64_CHARS` | `12582912` | Max JSON base64 payload chars |
| `SIGNARY_MAX_IMAGE_PIXELS` | `24000000` | Decompression-bomb pixel limit |
| `SIGNARY_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed CORS origins |
| `SIGNARY_STATIC_DIR` | `backend/frontend_dist` | Directory served by SPA fallback |
| `SIGNARY_INFERENCE_WORKERS` | `2` | Bounded worker threads for inference |
| `SIGNARY_INFERENCE_QUEUE_TIMEOUT` | `5.0` | Queue wait timeout (seconds) |
| `SIGNARY_DATA_DIR` | `backend/data` | Local dataset storage root |
| `SIGNARY_ENABLE_DATA_CAPTURE` | `false` | Enables `/api/v1/dataset/*` & `/models/*/promote\|rollback` |
| `SIGNARY_OPERATOR_TOKEN` | `""` | Bearer token required for operator routes; mandatory outside direct loopback |
| `SIGNARY_LOG_LEVEL` | `INFO` | Application log level |
| `SIGNARY_LOG_JSON` | `true` | Emit structured JSON logs |
