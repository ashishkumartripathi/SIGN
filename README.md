# SignScribe — Accessible Static Hand Gesture Recognition Studio

**SignScribe** is a modular, privacy-first web application that translates a documented vocabulary of static hand gestures into readable text and optional speech using MediaPipe 21-landmark geometry, calibrated scikit-learn models, and an audited ASL fingerspelling CNN.

> **Scope Notice**: SignScribe recognizes a defined vocabulary of **static single-hand gestures** (`landmark_core`: 12 communication gestures; `asl_cnn`: 28 active ASL fingerspelling classes). It does not translate full natural sign languages (continuous grammar, facial non-manual markers, or motion-path signs).

---

## Architecture Overview

- **Experience A (`/`)**: Light-themed architectural product landing page with an interactive Three.js / React Three Fiber 3D 21-landmark hand showcase (plus 2D SVG WebGL fallback) and transparent pipeline & limitation documentation.
- **Experience B (`/app`)**: Live Recognition Studio supporting throttled webcam inference, image file upload, real-time 21-landmark SVG overlay, explicit state handling (`camera_off`, `no_hand`, `hand_detected`, `recognized`, `uncertain`, `unsupported`, `error`), temporal confirmation buffer, editable text composer, and Web Speech synthesis.
- **Experience C (`/dataset`)**: Consent-gated local sample collection with hand/border validation, SHA-256 & landmark duplicate detection, subject/session group splitting, model training/evaluation, and versioned model promotion/rollback.
- **Backend (`backend/`)**: Refactored Flask application factory exposing `/api/v1/*` endpoints, security headers, size/dimension validation, and local model registry (`backend/models/registry.json`).

---

## Quick Start

### 1. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

### 2. Frontend Build
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 3. Run Unified Application
```powershell
.\.venv\Scripts\python.exe backend/run.py
```
Open `http://127.0.0.1:5000/` for the Landing Website, `http://127.0.0.1:5000/app` for Recognition Studio, and `http://127.0.0.1:5000/dataset` for Dataset Studio.

For frontend hot-reload during development, run `npm run dev` inside `frontend/` (`http://localhost:5173`, proxying `/api/*` to `:5000`).

### 4. Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v backend/tests
```

---

## Project Documentation

- [MASTER_VISION.md](MASTER_VISION.md) — Product identity, brand tokens, mission, and philosophy
- [ENGINEERING_AUDIT.md](ENGINEERING_AUDIT.md) — Audit of upstream repository (`314Harsh/Sign-Language-Translator`)
- [PRODUCT_REQUIREMENTS.md](PRODUCT_REQUIREMENTS.md) — Functional and non-functional requirements
- [ARCHITECTURE.md](ARCHITECTURE.md) — System layers, inference flow, and design decisions
- [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md) — Phase completion status
- [AI_MODEL_CARD.md](AI_MODEL_CARD.md) — Engine specs, rejection gates, and limitations
- [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md) — Data provenance, consent rules, and group splitting
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — `/api/v1/*` endpoint schemas and error codes
- [SECURITY_AND_PRIVACY.md](SECURITY_AND_PRIVACY.md) — Input validation, CORS, and local-first privacy controls
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Upstream MIT attribution and dependency licenses
- [TESTING_REPORT.md](TESTING_REPORT.md) — Executed test results, latencies, and remaining gaps
- [DEPLOYMENT.md](DEPLOYMENT.md) — Local, production WSGI, and env configuration guide
