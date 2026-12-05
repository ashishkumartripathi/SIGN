# Engineering Audit — Upstream Repository Analysis

**Audited Repository**: `https://github.com/314Harsh/Sign-Language-Translator` (HEAD commit `1ac057c`, 9 commits total)  
**Audit Date**: 2026-12-05  
**License**: MIT License (`Copyright (c) 2025 314Harsh`)

---

## 1. Repository Inventory

| File | Size | Purpose in Upstream Repo |
|---|---|---|
| `app.py` | 6,552 B | Flask server serving `frontend.html`, `/health`, `/labels`, and `/predict` via `TFModelWrapper` |
| `frontend.html` | 38,358 B | Single-page HTML/CSS/JS UI with webcam preview, fake camera recognition, Web Speech TTS, and `/predict` upload form |
| `project.py` | 15,275 B | Standalone OpenCV desktop script using MediaPipe Hands + rule-based gesture heuristics + `pyttsx3` |
| `ML.py` | 1,116 B | Incomplete Flask `/predict` draft with hardcoded 5-class list `["A","B","C","D","E"]` and undefined `MODEL` |
| `train.py` | 2,244 B | Keras Sequential 3-conv CNN training script (`IMG_SIZE=64`, 15 epochs) |
| `split_data.py` | 1,657 B | Random per-file 80/10/10 splitter using `sklearn.model_selection.train_test_split` |
| `labels.json` | 336 B | 30-class JSON map (`0..29`: `A`, `A_aug`, `B`..`Z`, `del`, `nothing`, `space`) |
| `sign_language_model.h5` | 8,291,872 B | Keras 3.11.3 HDF5 Sequential CNN weights (input `[None, 64, 64, 3]`, output `[None, 30]`) |
| `requirements.txt` | 66 B | Unpinned `Flask`, `Flask-Cors`, `Pillow`, `numpy`, `tensorflow`, `requests`, `gunicorn` |
| `LICENSE` | 1,086 B | MIT License (`Copyright (c) 2025 314Harsh`) |
| `README.md` | 4,891 B | Project overview referencing unimplemented directories (`model/`, `dataset/`) and unimplemented endpoint (`/predict_url`) |

---

## 2. Component Reuse Assessment

| Component | Required Action | Assessment & Technical Rationale |
|---|---|---|
| **CNN model (`sign_language_model.h5`)** | **Inspect performance and compatibility; reuse if justified** | Valid Keras 3.11.3 Sequential model (`32 -> 64 -> 128 -> Dense(128) -> Dense(30)`). **Critical defects**: trained on 64x64 tight hand crops with an unintended `"A_aug"` class (`index 1`), no hand-detection gate, and no OOD/uncertainty rejection. Retain as an optional **ASL Fingerspelling (Legacy CNN)** mode paired with MediaPipe hand-ROI cropping and strict confidence/margin thresholds; do not use uncropped or as the sole classifier for arbitrary webcam scenes. |
| **Image prediction API (`app.py`)** | **Refactor and retain useful functionality** | Core `PIL` decoding, base64/multipart handling, and health/labels/predict routing are useful patterns. **Defects**: loads model at import time, runs `debug=True`, allows wildcard `CORS`, lacks upload byte/dimension caps, fails on `data:image/...;base64,` prefixes, lacks hand detection, and double-applies softmax in edge cases. Refactor into a modular, versioned `/api/v1/*` backend with clean configuration and validation. |
| **MediaPipe integration (`project.py`)** | **Reuse and improve** | MediaPipe 21-landmark extraction is a strong foundation for position- and lighting-resilient static gesture recognition. **Defects**: uses legacy `mp.solutions.hands` (deprecated/removed in newer MediaPipe `1.x` releases in favor of `mp.tasks.vision.HandLandmarker`), draws a neon hexagon overlay on the frame *before* running `hands.process()`, and does not handle multiple hands or partial/clipped landmarks. Upgrade to a clean MediaPipe HandLandmarker wrapper supporting both `tasks` API and image-crop extraction. |
| **Gesture recognition logic (`project.py`)** | **Audit, validate, and correct** | `project.py` implements 11 static gestures via landmark geometry. **Defects**: (1) `is_extended`/`is_curled` compare raw `tip[1] < pip[1]` (y-axis only, breaks on rotated or horizontal hands); (2) distance thresholds (`0.05`, `0.03`, `0.08`) are unnormalized and break as hand distance from the camera changes; (3) `Gun Shape` (`abs(index_tip[1] - middle_tip[1]) < 0.05`) shadows `Crossed Fingers` right beneath it; (4) `gesture_meanings` picks *random* strings per frame via `random.choice`. Replace with translation-, scale-, and orientation-normalized geometric + ML landmark classification with deterministic gesture meanings and explicit `uncertain`/`unsupported` rejection. |
| **Training scripts (`train.py`)** | **Repair and modernise** | **Defects**: (1) passes `test_dir` as `validation_data` (direct test-set leakage); (2) applies `horizontal_flip=True` to ASL alphabet images, corrupting handedness-sensitive signs; (3) saves only raw accuracy with no precision/recall/F1, confusion matrix, calibration, or model metadata; (4) uses legacy `ImageDataGenerator`. Replace with leakage-resistant training pipelines for both landmark ML models and CNN models with versioned manifests. |
| **Dataset pipeline (`split_data.py`)** | **Verify and redesign where necessary** | Splits individual files randomly without grouping by subject/recording session, lacks image integrity validation, duplicate hashing, and provenance tracking. Redesign with perceptual/content deduplication, group-aware stratified splitting, and consent-gated local sample capture. |
| **Existing frontend (`frontend.html`)** | **Do not use as the final design** | **CRITICAL DEFECT**: Live camera detection (`startSignDetection` / `simulateSignDetection`) is **100% simulated** — it never sends webcam frames to `/predict` and instead generates random words from `sampleSigns` with random 60–100% confidence scores. Only the upload form calls the backend. Visually uses generic purple gradient glassmorphism and mixes `Unfiltered_Coders` team credits. Discard entirely and build a genuine React/TypeScript application + 3D landing experience. |
| **Existing branding** | **Replace with the new product identity** | Replace `Neural Sign Translator v2.0` / `Unfiltered_Coders` / `Sign Language Translator` branding with **SignScribe**, while preserving MIT attribution in `THIRD_PARTY_NOTICES.md`. |

---

## 3. Summary of Critical Upstream Defects Discovered

1. **Simulated Camera Inference (`frontend.html:938-955`)**: Webcam detection picks random words from a hardcoded array instead of running computer vision or calling the backend.
2. **Dataset Class Pollution (`labels.json`)**: Class `"1"` is `"A_aug"`, indicating augmented samples were placed as a separate folder rather than inside `"A"`.
3. **Train/Test Leakage (`train.py:68`)**: Validation during training and `ModelCheckpoint(monitor="val_accuracy")` operate directly on `test_dir`.
4. **No Hand Presence or Out-of-Distribution Gate (`app.py:163-185`)**: Any arbitrary image (blank wall, face, cat, corrupted crop) receives a forced top-1 gesture label via softmax argmax.
5. **Broken Geometry Rules (`project.py:52-155`)**: Unnormalized pixel-fraction thresholds and y-only finger checks fail under rotation, scale changes, or left/right variance; `Crossed Fingers` is shadowed by `Gun Shape`; meanings are randomized with `random.choice`.
6. **Documentation Drift (`README.md`)**: Documents `/predict_url` and `model/` directory paths that do not exist in the repository (`app.py` reads from `.` and has no `/predict_url` route), and omits `project.py`'s dependency on `opencv-python`, `mediapipe`, `pyttsx3`, and `ML.py` / `split_data.py`'s `scikit-learn`.
7. **Security & Operations Gaps (`app.py`)**: `debug=True`, unbounded file/JSON upload sizes, unvalidated MIME/magic headers, wildcard CORS, and stack/exception text returned to clients (`"detail": str(e)`).
