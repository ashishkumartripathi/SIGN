# Product Requirements Document (PRD) — SignScribe

## 1. Product Scope & Boundaries

SignScribe recognizes **static hand gestures** from webcam frames or uploaded images and converts confirmed recognitions into structured text and optional speech synthesis.

- **In Scope**: Static single-hand gestures across two selectable modes:
  1. `landmark_core`: 12 anatomically distinct static communication gestures using MediaPipe 21-landmark normalized geometry (and optional trained landmark ML models).
  2. `asl_cnn`: 28 active ASL fingerspelling classes (`A`–`Z`, `space`, `del`) using MediaPipe hand-ROI cropping + the audited Keras CNN (`sign_language_model.h5`).
- **Out of Scope**: Continuous dynamic sign language sentences, temporal motion signs (e.g., J/Z motion paths), two-handed grammatical signs, facial non-manual markers, or certified medical/legal interpretation.

---

## 2. Functional Requirements

### FR-1: Product Landing Website (`/`)
- Light-themed visual identity (`SignScribe`), responsive across desktop, tablet, and mobile.
- Interactive 3D articulated 21-landmark hand showcase built with Three.js / React Three Fiber with graceful non-WebGL fallback.
- Sections covering: Hero + primary/secondary CTAs, The Problem, The Solution, How It Works (pipeline), Real Features, Interactive Demonstration (real inference or clearly labeled illustrative landmark playback), Technology Stack, Limitations & Transparency, Final CTA, and Footer with documentation/privacy/notices links.

### FR-2: Recognition Studio (`/app`)
- Camera activation/deactivation via `navigator.mediaDevices.getUserMedia` with clear permission & hardware error handling.
- Controlled frame throttling (configurable interval, default 450ms, in-flight request lock so slow networks never queue stale frames).
- Image upload supporting PNG/JPEG/WebP up to size and resolution limits, passing through the same backend recognition pipeline.
- Distinct UI & API state machine:
  - `camera_off`
  - `no_hand`
  - `hand_detected`
  - `recognized`
  - `uncertain`
  - `unsupported`
  - `error`
- Live 21-landmark SVG/Canvas overlay returned from real backend landmark coordinates.
- Text composition studio: temporal stability window (N consecutive matching frames before committing), cooldown/duplicate suppression, Space, Backspace, Undo, Clear, editable textarea, and optional Web Speech API readout.
- Session recognition history with timestamps, mode, confidence, and margin metadata.

### FR-3: Controlled Dataset & Training Studio (`/dataset`)
- Explicit local consent gate before capturing any webcam or uploaded sample.
- Gesture label selection, sample capture, preview, validation (hand presence + landmark completeness check), and perceptual/landmark duplicate detection.
- Local storage organized by `<dataset_id>/<label>/<sample_id>.*` + manifest JSON with subject/session group IDs.
- Leakage-resistant group/stratified train/validation/test split.
- Training pipeline for landmark classifiers (`ExtraTrees` / `RandomForest` / `SVC`) and CNN fine-tuning.
- Objective evaluation report (accuracy, precision, recall, F1, confusion matrix, OOD false acceptance rate, latency) and model versioning with promotion gate and rollback.

### FR-4: Versioned Backend API (`/api/v1/*`)
- `GET /api/v1/health` — liveness, active engine/model status, MediaPipe readiness.
- `GET /api/v1/gestures` — formal gesture vocabulary catalog with descriptions and limitations.
- `GET /api/v1/model/info` — active model metadata, version, hash, metrics, rejection thresholds.
- `POST /api/v1/predict/image` — multipart image upload recognition.
- `POST /api/v1/predict/frame` — base64/JSON webcam frame recognition.
- Controlled dataset/training endpoints under `/api/v1/dataset/*` and `/api/v1/models/*` with strict path sanitization, size limits, and validation gates.

---

## 3. Non-Functional Requirements

- **NFR-1 Performance**: Landmark extraction + classification median latency < 80 ms on CPU for 640x480 frames; frontend frame throttling prevents CPU saturation.
- **NFR-2 Reliability & Calibration**: Unknown/unsupported inputs and empty backgrounds must be rejected (`no_hand`, `uncertain`, `unsupported`) rather than forced into a random vocabulary class.
- **NFR-3 Privacy**: Zero external paid AI APIs required; zero frames stored unless user explicitly enables consent in Dataset Studio; local-first storage.
- **NFR-4 Security**: Input validation (magic bytes + Pillow verify), upload byte caps (5 MB), image dimension caps, sanitized error responses (no tracebacks to clients), restricted CORS origins via env config.
- **NFR-5 Accessibility**: WCAG AA contrast on light surfaces, keyboard shortcuts, `prefers-reduced-motion` support, semantic landmarks and ARIA live regions for recognized text.
