# Deployment & Local Setup Guide — SignScribe

## 1. Prerequisites

- **Python**: 3.11–3.13 (`pip`, `venv`)
- **Node.js**: 20+ & `npm` 10+
- **Model Assets**:
  - `backend/models/mediapipe/hand_landmarker.task`
  - `backend/models/legacy_asl_cnn/sign_language_model.h5` & `labels.json`

---

## 2. Local Development Setup

### Backend
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe backend/run.py
```
The API listens on `http://127.0.0.1:5000` (health check: `GET /api/v1/health`).

### Frontend (Development with Vite HMR)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:5000`.

---

## 3. Unified Production Build (Single Server)

1. Build the static frontend bundle:
   ```powershell
   cd frontend
   npm run build
   ```
2. Start the backend server (serves both `frontend/dist` SPA routes `/`, `/app`, `/dataset` and `/api/v1/*`):
   ```powershell
   .\.venv\Scripts\python.exe backend/run.py
   ```
   Or with Gunicorn on Linux/macOS:
   ```bash
   gunicorn -w 2 -b 0.0.0.0:5000 "backend.app:create_app()"
   ```

---

## 4. Environment Configuration

| Variable | Default | Description |
|---|---|---|
| `SIGNSCRIBE_HOST` | `127.0.0.1` | Bind host |
| `SIGNSCRIBE_PORT` | `5000` | Bind port |
| `SIGNSCRIBE_DEBUG` | `false` | Enable Flask debug mode (`false` in production) |
| `SIGNSCRIBE_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed CORS origins |
| `SIGNSCRIBE_MAX_UPLOAD_BYTES` | `5242880` | Max upload size (5 MB) |
| `SIGNSCRIBE_DEFAULT_MODE` | `landmark_core` | Default recognition engine |
| `SIGNSCRIBE_LANDMARK_MIN_CONFIDENCE` | `0.62` | Min calibrated confidence for landmark modes |
| `SIGNSCRIBE_LANDMARK_MIN_MARGIN` | `0.14` | Min top-2 probability margin for landmark modes |
| `SIGNSCRIBE_CNN_MIN_CONFIDENCE` | `0.60` | Min softmax confidence for `asl_cnn` |
| `SIGNSCRIBE_CNN_MIN_MARGIN` | `0.18` | Min top-2 margin for `asl_cnn` |
