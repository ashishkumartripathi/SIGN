# ARCHITECTURE — Signary

## 1. Unified Runtime Topology

One origin, one FastAPI ASGI process (port `8000`), serving both the built React SPA (`backend/frontend_dist/`) and `/api/v1/*`:

```text
                            Browser (localhost:8000 or Vite :5173 -> :8000)
          ┌──────────────────────────┬──────────────────────────┬────────────────────────┐
          │ /  Landing (React + R3F) │ /app  Recognition Studio │ /dataset  Studio (Opt) │
          └────────────┬─────────────┴────────────┬─────────────┴───────────┬────────────┘
                       │ GET /api/v1/health       │ POST /api/v1/predict/*  │ /api/v1/dataset/*
                       └──────────────────────────┴─────────────────────────┴────────────┘
                                                  ▼
                         FastAPI ASGI Server (uvicorn, backend/app/main.py, port 8000)
                         ├── Middleware: X-Request-Id, X-Response-Time-Ms, CORS, security headers
                         ├── routes.py ──────────▶ RecognitionService
                         │                           ├── ModelRegistry (SHA-256 + promotion gate)
                         │                           ├── LandmarkCoreClassifier (default active)
                         │                           ├── LandmarkMLClassifier (optional sklearn)
                         │                           ├── CnnClassifier (signary-cnn-v1 diagnostic)
                         │                           └── EnginePool (N MediaPipe HandLandmarker workers)
                         ├── dataset_routes.py ──▶ require_operator_access -> DatasetStore / train_landmark
                         └── Static hosting: backend/frontend_dist/, /docs/*.md, /LICENSE
```

## 2. Inference Pipeline

Both `POST /api/v1/predict/image` and `POST /api/v1/predict/frame` share `RecognitionService`:
1. **Ingest (`imageops.decode_rgb`)**: Content-Length pre-check (8 MB upload / 3 MB frame), magic-byte sniffing (PNG/JPEG/WEBP/BMP, animated GIF refused), pixel bomb cap (`24M` px), EXIF transposition.
2. **Hand Detection (`HandDetector.detect`)**: MediaPipe Tasks `HandLandmarker` (`IMAGE` mode) returns 21 3D landmarks, handedness, and bounding box. If no hand is found, returns `no_hand` immediately without invoking any classifier.
3. **Engine Dispatch**:
   - **`landmark_core` (Active Default)**: `extract_landmark_features` normalizes 21 landmarks for translation, palm scale, 2D rotation, and handedness; `LandmarkCoreClassifier` scores 12 anatomical configurations with conjunctive + OOD rejection.
   - **`landmark_ml` (Optional)**: Evaluates a locally trained & promoted scikit-learn pipeline on the 79-dim feature vector.
   - **`asl_cnn` (Diagnostic-Only, Marked Unusable)**: Crops a padded square hand ROI, resizes to `64x64`, runs `CnnClassifier` (`tflite` -> `numpy` -> `keras`), merges `A_aug` -> `A`, applies `rejection.decide`, and flags `usable: false`.

## 3. Repository Directory Structure

```text
backend/
  app/
    main.py            FastAPI factory, middleware, static + /docs hosting
    config.py          Env-driven immutable Settings
    errors.py          Structured ApiError envelopes (no stack trace leaks)
    logging_setup.py   JSON logs + X-Request-Id correlation
    schemas.py         Pydantic v2 request contracts (extra="forbid")
    routes.py          /health, /gestures, /model/info, /predict/{image,frame}
    dataset_routes.py  Operator-gated /dataset/*, /models/{id}/promote, /models/rollback
    services.py        RecognitionService orchestrating landmark & CNN paths
    model_registry.py  SHA-256 verification, failed-model promotion block, rollback
    vocabulary.py      29-class ASL vocabulary + 12-gesture CORE_LANDMARK_VOCABULARY
    dataset/store.py   Consent-gated local PNG/landmark capture + deduplication
    vision/            imageops, hand_detector, landmark_features, landmark_classifier, cnn, numpy_cnn, rejection, pipeline
  models/              registry.json, mediapipe/hand_landmarker.task, signary-cnn-v1/
  training/            corpus.py, prepare_corpus.py, split_dataset.py, evaluate.py, train_landmark.py, train_cnn.py
  tests/               88 pytest tests
  run.py               Uvicorn launcher (127.0.0.1:8000)
frontend/              React 18 + TypeScript + Tailwind 3.4 + Three.js/R3F + Vitest (13 tests)
docs/                  Canonical engineering, brand, audit, ADR, and evaluation docs
legacy/                Original 314Harsh/Sign-Language-Translator files preserved verbatim
scripts/run.ps1        Windows PowerShell unified launcher
```
