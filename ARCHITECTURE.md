# System Architecture — SignScribe

## 1. High-Level Modular Separation

SignScribe separates concerns across five clean layers:

```text
+-------------------------------------------------------------------+
|  Frontend (React + TypeScript + Tailwind + Three.js/R3F)          |
|  - Experience A: Landing Website (/)                              |
|  - Experience B: Recognition Studio (/app)                        |
|  - Experience C: Dataset & Model Studio (/dataset)                |
+---------------------------------+---------------------------------+
                                  | HTTPS / REST JSON & Multipart (/api/v1/*)
+---------------------------------v---------------------------------+
|  Backend API Layer (Flask + Blueprints + Config + Validation)     |
|  - /api/v1/health, /gestures, /model/info                         |
|  - /api/v1/predict/image, /predict/frame                          |
|  - /api/v1/dataset/*, /api/v1/models/*                            |
+---------------------------------+---------------------------------+
                                  |
+---------------------------------v---------------------------------+
|  Computer Vision & Recognition Engine (backend/app/vision/)       |
|  1. Image Validator & Decoder                                     |
|  2. MediaPipe Hand Landmarker (21 3D landmarks + handedness)      |
|  3. Landmark Normalizer (wrist-centered, scale/rotation invariant)|
|  4. Classifiers:                                                  |
|     - Landmark Core Engine (calibrated geometric + optional ML)   |
|     - Legacy ASL CNN Engine (Hand-ROI crop + sign_language_model) |
|  5. Uncertainty & OOD Rejection Gate (confidence + margin)        |
+---------------------------------+---------------------------------+
                                  |
+---------------------------------v---------------------------------+
|  Dataset, Training & Model Registry (backend/training/)           |
|  - Consent-gated local sample store + duplicate detector          |
|  - Group-aware train/val/test splitter                            |
|  - Landmark ML & CNN trainers + confusion/F1/OOD evaluator        |
|  - Versioned Model Registry with SHA-256 hash & rollback          |
+-------------------------------------------------------------------+
```

---

## 2. Inference Pipeline Data Flow

1. **Input**: Client sends either a multipart file (`POST /api/v1/predict/image`) or a base64 JPEG/PNG frame (`POST /api/v1/predict/frame`) with optional `mode` (`landmark_core`, `landmark_ml`, or `asl_cnn`).
2. **Validation**: Check byte size (≤ 5 MB), decode with Pillow/OpenCV, verify image dimensions (≥ 32×32, ≤ 4096×4096), convert cleanly to RGB `np.ndarray`.
3. **Hand Detection (MediaPipe HandLandmarker)**:
   - Detects up to 2 hands; checks landmark finiteness and minimum hand bounding box area (≥ 0.008 of frame area) and edge-clipping status.
   - If `0` hands detected → return `status: "no_hand"`, `landmarks: []` immediately (never run downstream classification on an empty room!).
   - If `>1` hands detected → choose primary hand (largest bounding box) and attach `multiple_hands: true` notice.
4. **Feature Extraction**:
   - **Landmark modes**: Normalize 21 `(x, y, z)` landmarks relative to wrist `(0)` and palm scale (`dist(0, 9)`), align palm axis (`0 -> 9`) to canonical +Y, canonicalize handedness, and compute 21×3 normalized coords + joint flexion angles + normalized pairwise finger distances.
   - **CNN mode**: Compute padded square bounding box around the 21 landmarks, crop RGB ROI, resize to `64×64`, normalize `[0, 1]`.
5. **Classification & Rejection**:
   - Compute per-class calibrated scores/probabilities.
   - Evaluate `top1_score >= min_confidence` AND `(top1_score - top2_score) >= min_margin`.
   - If below threshold or predicted class is `"nothing"` → return `status: "uncertain"` or `"unsupported"` with explicit reason (`low_confidence`, `ambiguous_margin`, `background_class`).
   - If `asl_cnn` predicts upstream artifact `"A_aug"`, map cleanly to `"A"` with `mapped_from: "A_aug"` audit flag.
6. **Response**: Structured JSON containing `status`, `gesture`, `meaning`, `confidence`, `margin`, `top_candidates`, `landmarks`, `handedness`, `hand_count`, `edge_clipped`, `latency_ms`, and `model_version`.

---

## 3. Architectural Decisions & Rationale

- **Keep Flask (refactored into Application Factory + Blueprints)**: Upstream already uses Flask + Gunicorn cleanly; refactoring into modular blueprints with `marshmallow`/custom schema validation avoids unnecessary framework churn while delivering strict validation, logging, and testability (`app.test_client()`).
- **React + TypeScript + Vite + Tailwind CSS + React Three Fiber**: Cleanly separates the landing page (`/`) and recognition application (`/app`) in one cohesive SPA with route-level code splitting so `/app` never pays the WebGL bundle cost of the 3D landing showcase.
- **MediaPipe Tasks (`HandLandmarker`)**: Replaces deprecated `mp.solutions.hands` (which was removed in MediaPipe 1.x) with the maintained `mediapipe.tasks.python.vision.HandLandmarker` API backed by the official `hand_landmarker.task` asset.
