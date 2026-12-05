# Signary — Product Requirements & Baseline Status

Last reconciled: **2026-12-05**. Status reflects verified code and tests on `main`.

---

## 1. Product Scope

Signary is a **static hand-gesture recognition workstation**, **not** a full sign-language translator:
- Supports a closed, explicitly documented vocabulary (`12` static communication gestures on the active `landmark_core` engine; extensible via local `landmark_ml` dataset training).
- Does **not** interpret continuous signing, ASL grammar, non-manual facial markers, spatial syntax, or motion signs (`J`, `Z`).

---

## 2. Functional Requirements & Verification Status

| ID | Requirement | Current State | Verification Notes |
| --- | --- | --- | --- |
| **FR-1** | Product landing page explaining capabilities, pipeline, and limitations (`/`) | **Implemented** | Verified built in `backend/frontend_dist/`; live Chrome browser visual walk not verified in this environment. |
| **FR-2** | Live recognition studio with webcam stream, image upload, confidence/margin gauges, and editable transcript composer (`/app`) | **Implemented** | API contracts + `transcript.ts` stabilizer (`13` Vitest unit tests) verified; physical webcam E2E not verified. |
| **FR-3** | Honest default engine + open-set rejection (`no_hand`, `unknown`, `uncertain`, `recognized`) | **Implemented** | `landmark_core` active (`12` gestures); thresholds `0.55`/`0.20` (`registry.json` policy `0.62`/`0.14`); `88` pytest cases pass. |
| **FR-4** | Inherited CNN quarantine (`signary-cnn-v1`) | **Implemented** | Marked `failed_evaluation` (`3.85%` in `docs/eval_smoke/report.json`), `usable: false`, refused by `ModelRegistry.promote()`. |
| **FR-5** | Controlled operator dataset collection & local model training (`/dataset`, `/api/v1/dataset/*`) | **Implemented (disabled by default)** | Gated by `SIGNARY_ENABLE_DATA_CAPTURE=false`, `require_operator_access`, `consent_granted=true`, SHA-256/pose dedup, group split (`GroupShuffleSplit`), `train_landmark.py` (`5` pytest tests). |
| **FR-6** | Trained & human-corpus-evaluated ML model replacing deterministic rules / failed CNN | **Not Implemented Yet** | `activeByEngine.landmark_ml` is `null`; requires real human corpus collection and training. |

---

## 3. Non-Functional Requirements

| ID | Requirement | Current State | Evidence / Caveat |
| --- | --- | --- | --- |
| **NFR-1** | Zero frame persistence during inference (`/predict/*`) | **Implemented** | Tested in `test_operator_boundary_and_zero_frame_persistence`; no inference disk writes. |
| **NFR-2** | Bounded uploads & decompression-bomb defense | **Implemented** | `8 MiB` multipart / `3 MiB` frame / `24 MP` pixel guards in `config.py`, `routes.py`, `imageops.py`. |
| **NFR-3** | Reproducible single-port serving (`FastAPI` + SPA on `:8000`) | **Implemented** | Live Uvicorn smoke test verified `/`, `/app`, `/dataset`, `/LICENSE`, `/api/v1/*` on `127.0.0.1:8000`. |
| **NFR-4** | Interactive CPU frame latency | **Known Constraint** | Live Windows CPU HTTP latency measured **`1,028–1,176 ms`** per frame due to MediaPipe `IMAGE`-mode detection (~1 fps throughput, slower than ideal 4 fps webcam polling). |
| **NFR-5** | Probability calibration (`calibrate.py`) & human accuracy benchmarks | **Pending** | `signary-landmark-core-v1` uses uncalibrated rule scores (`calibrated: false`); no human corpus benchmark on disk yet. |
