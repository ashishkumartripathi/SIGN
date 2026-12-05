# DEPLOYMENT

## Prerequisites

- Windows 10/11, macOS 14+, or Linux (x86-64)
- Python 3.11–3.12
- Node.js 20+ and npm 10+ (build only; not needed at runtime)

## 1. Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

TensorFlow is the largest dependency (~600 MB). It is **optional at inference**: if
it is absent, the classifier falls back to the NumPy backend, which runs the same
weights (`ARCHITECTURE.md` §6).

## 2. Frontend

```powershell
cd frontend
npm ci            # or: npm install
npm run build     # emits ../backend/frontend_dist
```

`npm run build` runs `tsc -b` first, so a type error fails the build.

## 3. Run

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000**. The landing page is served at `/`, the application at
`/app`, API docs at `/api/docs`.

`http://localhost` is a secure context, so `getUserMedia` works without TLS. A LAN or
remote deployment **must** use HTTPS or the camera will not open.

## 4. Development mode

Two processes, one origin from the browser's perspective:

```powershell
# terminal 1
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# terminal 2
cd frontend
npm run dev        # http://localhost:5173, proxies /api -> :8000
```

## 5. Configuration

Every value is an environment variable; nothing is hard-coded. See
`backend/app/config.py` for the authoritative list.

| Variable | Default | Notes |
|---|---|---|
| `SIGNARY_VERSION` | `1.0.0` | reported by `/health` |
| `SIGNARY_DEBUG` | `false` | never enable on a network-exposed instance |
| `SIGNARY_MODEL_DIR` | `backend/models` | registry location |
| `SIGNARY_MODEL_ID` | *(empty)* | empty = registry `active` pointer |
| `SIGNARY_INFERENCE_BACKEND` | `auto` | `auto` \| `keras` \| `tflite` \| `numpy` |
| `SIGNARY_PREFER_TFLITE` | `true` | used only if a `.tflite` exists |
| `SIGNARY_CONFIDENCE_THRESHOLD` | `0.55` | absolute gate |
| `SIGNARY_MARGIN_THRESHOLD` | `0.20` | top-1 minus top-2 |
| `SIGNARY_HAND_DETECTION_CONFIDENCE` | `0.55` | MediaPipe palm detector |
| `SIGNARY_HAND_MODEL_PATH` | `backend/models/mediapipe/hand_landmarker.task` | required by MediaPipe ≥ 1.0 |
| `SIGNARY_MAX_UPLOAD_BYTES` | `8388608` | 8 MB |
| `SIGNARY_MAX_IMAGE_PIXELS` | `24000000` | decompression-bomb budget |
| `SIGNARY_CORS_ORIGINS` | `localhost:5173` | comma-separated; empty disables CORS |
| `SIGNARY_STATIC_DIR` | `backend/frontend_dist` | SPA build to serve at `/` |
| `SIGNARY_INFERENCE_WORKERS` | `2` | engine pool size |
| `SIGNARY_LOG_LEVEL` | `INFO` | |
| `SIGNARY_LOG_JSON` | `true` | one JSON object per line |

Copy `.env.example` to `.env` for local overrides. **`.env` is git-ignored and must
never be committed.**

## 6. Health check

```powershell
curl http://localhost:8000/api/v1/health
```

`status: "ok"` requires registry, classifier, detector and at least one engine. On a
failed start the process still runs and reports `degraded` with the reason in
`/api/v1/model/info` → `runtime.startupError`. This is deliberate: a container that
exits gives an operator nothing to read.

## 7. Production considerations

- Bind to `127.0.0.1` behind a reverse proxy (Caddy, nginx) that terminates TLS.
- **No authentication or rate limiting is implemented.** Add both at the proxy before
  exposing the service.
- Run as an unprivileged user; the service needs no write access except its own log
  stream.
- Warm the pool at start: the first inference in a process costs extra (MediaPipe
  graph + kernel initialisation).

## 8. Verification after deploy

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q          # 67 tests
curl http://localhost:8000/api/v1/gestures         # 29 gestures, 26 letters
curl -X POST http://localhost:8000/api/v1/predict/image -F "file=@sample.jpg"
```

## 9. Known deployment blockers

1. **Model performance.** v1 scores 3.85% — do not present the deployment as a working
   recogniser. See `AI_MODEL_CARD.md` §3.
2. **Dataset licence.** The evaluation corpus declares none, which blocks commercial
   distribution of weights trained on it. See `DATASET_DOCUMENTATION.md` §3.
