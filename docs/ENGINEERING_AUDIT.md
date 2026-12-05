# Signary — Engineering Audit

Last reconciled: **2026-12-05**. This document replaces earlier conflicting SignScribe vs. Signary audits and classifies every inherited module and training pipeline strictly against verified repository behavior.

---

## 1. Upstream & Prior Baselines Preserved in History

1. **Upstream Reference (`github.com/314Harsh/Sign-Language-Translator`)**: Preserved unmodified under [`legacy/`](../legacy/) alongside [`legacy/LICENSE`](../legacy/LICENSE) (MIT, Copyright (c) 2025 314Harsh).
2. **Unified Git Baseline (`github.com/ashishkumartripathi/SIGN`)**: Reconciled `main` (`77031ac`, early Flask/SignScribe prototype) and `origin/feature/signary-initial` (`af1d7a8`, FastAPI/React Signary product) via `--allow-unrelated-histories --no-ff` merge commit on `main`. All duplicate Flask APIs and unverified root docs were removed; reusable dataset capture and landmark ML training modules were ported into the canonical FastAPI + Signary codebase.

---

## 2. Asset-by-Asset Audit & Disposition

| Asset / Module | Origin | Findings | Final Disposition |
| --- | --- | --- | --- |
| `legacy/app.py`, `legacy/project.py` | Upstream | Global mutable state, camera read inside server, classifies every frame without no-hand gate or confidence/margin thresholds, no input validation. | **Replaced** by [`backend/app/vision/hand_detector.py`](../backend/app/vision/hand_detector.py), [`backend/app/vision/pipeline.py`](../backend/app/vision/pipeline.py), [`backend/app/services.py`](../backend/app/services.py), [`backend/app/routes.py`](../backend/app/routes.py). |
| `legacy/ML.py` | Upstream | Unnormalized OpenCV `cvzone` hand-crop + Keras inference; leaked memory/state on every call. | **Replaced** by [`backend/app/vision/numpy_cnn.py`](../backend/app/vision/numpy_cnn.py) + [`backend/app/vision/cnn.py`](../backend/app/vision/cnn.py) with parity-tested `Conv2D`/`MaxPool`/`Dense` NumPy forward pass (`auto` tries TFLite → NumPy → Keras). |
| `legacy/sign_language_model.h5` + `labels.json` | Upstream | 30-class softmax (duplicate `A_aug`, unrecorded training recipe). Evaluated on 26 external images in [`docs/eval_smoke/report.json`](eval_smoke/report.json): **`3.85%` (`1/26`, chance level)** across an 18-variant preprocessing sweep. | **Retained strictly for diagnostics & audit traceability** as `signary-cnn-v1`; marked `status: "failed_evaluation"`, `usable: false`, `validated: false`; blocked from promotion by [`backend/app/model_registry.py`](../backend/app/model_registry.py). |
| `legacy/split_data.py` | Upstream | Naive file-level split risked putting adjacent near-identical frames from the same signer/sequence into both train and test. | **Replaced** by [`backend/training/split_dataset.py`](../backend/training/split_dataset.py) using `GroupShuffleSplit` on `subject_id:session_id` / parent group. |
| `legacy/train.py` | Upstream | Applied `RandomFlip("horizontal")` (destroys handed ASL chirality) and evaluated inconsistently against unsplit data. | **Replaced** by handedness-preserving [`backend/training/train_cnn.py`](../backend/training/train_cnn.py) (`train`/`val`/`test` split, no horizontal flip). |
| **Active Fallback** (`landmark_core`) | Original Signary | Deterministic geometric rules over 21 normalized MediaPipe landmarks (`wrist`-centered, palm-scaled) with conjunctive OOD rejection. `120/120` synthetic poses pass; **not** a trained ML model and **not** evaluated on human signers yet. | **Active Default** (`signary-landmark-core-v1`) in [`backend/app/vision/landmark_features.py`](../backend/app/vision/landmark_features.py) and [`backend/app/vision/landmark_classifier.py`](../backend/app/vision/landmark_classifier.py). |
| **Local ML Training & Store** | Ported SignScribe -> Signary | Consent-gated sample capture (`DatasetStore`), SHA-256 + pose duplicate rejection, `extra_trees`/`random_forest`/`rbf_svm` training (`train_landmark.py`). Needed FastAPI mounting + operator security boundary. | **Reconciled & Mounted** under [`backend/app/dataset_routes.py`](../backend/app/dataset_routes.py), disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false`), plus loopback/Bearer guard (`require_operator_access`). |

---

## 3. Architectural Contradictions Resolved

1. **Product Identity**: Canonicalized on **Signary**; retired `SignScribe`.
2. **Backend Stack**: Canonicalized on **FastAPI + Uvicorn (`backend/app/main.py`)** on port **`8000`**; removed duplicate Flask files; updated [`backend/run.py`](../backend/run.py) to run Uvicorn on port `8000`.
3. **Truthful Recognition Status**: Removed all claims that the 29-class CNN is usable; made `landmark_core` (`12` static gestures) the default in backend, registry, and React UI while clearly distinguishing deterministic geometric rules from trained ML.
4. **Privacy / Dataset Documentation**: Aligned documentation with code — `/predict/*` retains zero frames in RAM only; `/api/v1/dataset/*` and `/api/v1/models/*` exist, are disabled by default, require operator auth when enabled, and require `consent_granted=true`.
