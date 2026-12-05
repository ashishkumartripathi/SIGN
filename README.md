# Signary

Static hand-gesture recognition with transparent confidence and explicit uncertainty rejection.

Signary runs MediaPipe 21-landmark detection locally over webcam frames or uploaded images, classifies supported static hand poses, and composes confirmed gestures into editable text.

> **Baseline & Model Status (2026-12-05)**:
> - **Active default (`signary-landmark-core-v1`)**: Deterministic anatomical geometry rules over 21 MediaPipe landmarks covering **12 static communication gestures** (`HELLO`, `STOP`, `YES`, `NO`, `OK`, `PEACE`, `ATTENTION`, `THREE`, `FOUR`, `I LOVE YOU`, `CALL`, `SPACE`). It is **not** a trained ML classifier and has not been calibrated on a human corpus.
> - **Inherited ASL CNN (`signary-cnn-v1`, 29 semantic classes)**: **FAILED EVALUATION (`3.85%` top-1 / chance-level on 26 external images)** across 18 preprocessing variants (`docs/eval_smoke/report.json`). Marked `usable: false` (`status: "failed_evaluation"`) and blocked from promotion in `backend/models/registry.json`.

---

## Key Capabilities & Scope

- **Single unified CV pipeline** (`FastAPI` on port `8000`) serving both throttled camera frames (`/api/v1/predict/frame`) and uploaded images (`/api/v1/predict/image`).
- **Five distinct recognition states**: `no_hand`, `rest`, `unknown`, `uncertain`, `recognized` (only `recognized` inserts text after temporal confirmation).
- **Local-first privacy**: Live prediction endpoints process frames in memory and discard them immediately. Optional dataset collection (`/api/v1/dataset/*`) is **disabled by default** (`SIGNARY_ENABLE_DATA_CAPTURE=false`) and gated behind an operator boundary + explicit consent.
- **Out of scope**: Full sign-language translation, continuous motion grammar, facial non-manual markers, two-handed signs, or certified assistive/medical use.

---

## Quick Start

```powershell
# 1. Python virtual environment & backend dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 2. Frontend build (emits backend/frontend_dist/)
cd frontend
npm install
npm run build
cd ..

# 3. Start unified FastAPI server (port 8000)
.\.venv\Scripts\python.exe backend\run.py
# Or equivalently from backend/:
# ..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the landing showcase, `/app` for the Recognition Studio, `/dataset` for the Dataset & Model Registry view, and `/api/docs` for OpenAPI documentation.

---

## Verification

```powershell
# Backend (88 passed)
cd backend
..\.venv\Scripts\python.exe -m pytest -v

# Frontend (tsc clean, 13 Vitest tests passed, Vite build clean)
cd ..\frontend
npx tsc --noEmit -p tsconfig.app.json
npx vitest run
npm run build
```

See [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md) for measured latencies and the explicit separation of verified vs. unverified areas (including pending Chrome DevTools & physical webcam testing).

---

## Documentation (`docs/`)

| Document | Purpose |
|---|---|
| [`docs/BASELINE_RECONCILIATION_REPORT.md`](docs/BASELINE_RECONCILIATION_REPORT.md) | Reconciliation of `main` vs `feature/signary-initial` and contradiction fixes |
| [`docs/ARCHITECTURE_DECISIONS.md`](docs/ARCHITECTURE_DECISIONS.md) | ADRs for identity, FastAPI, dual-engine status, and security boundaries |
| [`docs/BRAND.md`](docs/BRAND.md) | Canonical **Signary** identity, Warm Paper / Deep Forest palette, typography, voice |
| [`docs/MASTER_VISION.md`](docs/MASTER_VISION.md) | Vision, target users, scope, and release criteria |
| [`docs/ENGINEERING_AUDIT.md`](docs/ENGINEERING_AUDIT.md) | Audit of upstream `314Harsh/Sign-Language-Translator` |
| [`docs/PRODUCT_REQUIREMENTS.md`](docs/PRODUCT_REQUIREMENTS.md) | Functional & non-functional requirements with verified status |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Runtime topology, concurrency, module layout, and inference flow |
| [`docs/IMPLEMENTATION_ROADMAP.md`](docs/IMPLEMENTATION_ROADMAP.md) | Completed phases, current blockers, and next milestones |
| [`docs/AI_MODEL_CARD.md`](docs/AI_MODEL_CARD.md) | Model specs, 3.85% CNN failure disclosure, and deterministic `landmark_core` notes |
| [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md) | `/api/v1/*` request/response contracts and error codes |
| [`docs/DATASET_DOCUMENTATION.md`](docs/DATASET_DOCUMENTATION.md) | Provenance, consent-gated local store, and group splitting |
| [`docs/SECURITY_AND_PRIVACY.md`](docs/SECURITY_AND_PRIVACY.md) | Upload hardening, operator boundary, and privacy posture |
| [`docs/TESTING_REPORT.md`](docs/TESTING_REPORT.md) | Fresh test counts, latency measurements, and unverified gaps |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Local, dev, and production configuration (`port 8000`) |
| [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) | Upstream MIT attribution, libraries, model bundles, and corpus notices |

---

## Repository Layout

```text
backend/    FastAPI service (port 8000), MediaPipe + landmark/CNN engines, dataset store, training, tests
frontend/   React + TypeScript + Tailwind + Three.js landing page (/), studio (/app), dataset (/dataset)
docs/       Reconciled technical documentation, ADRs, and eval_smoke reports
legacy/     Original 314Harsh/Sign-Language-Translator source preserved verbatim under MIT
scripts/    Local launch helper (scripts/run.ps1)
```

---

## Attribution & Licence

Derived in part from `314Harsh/Sign-Language-Translator` (MIT, © 2025 314Harsh; preserved in `legacy/`). Original Signary implementation licensed under MIT — see [`LICENSE`](LICENSE) and [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md).
