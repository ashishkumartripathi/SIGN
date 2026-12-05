# Signary — Implementation Roadmap

Last reconciled: **2026-12-05**.

---

## Completed Baseline (Milestone 01 + Mission 02 Reconciliation)

- **Reconciled Git & Canonical Identity**: Merged `main` and `feature/signary-initial` histories under **Signary**, retired duplicate Flask/SignScribe artifacts, unified root `LICENSE` + third-party notices.
- **FastAPI + React/TypeScript Stack**: Unified on port `8000`, React 18 SPA built to `backend/frontend_dist/`, Uvicorn launcher [`backend/run.py`](../backend/run.py) + [`scripts/run.ps1`](../scripts/run.ps1).
- **Truthful Multi-Engine Registry**:
  - Active default `landmark_core` (`signary-landmark-core-v1`, 12 deterministic geometric static gestures).
  - Unusable `signary-cnn-v1` quarantined at `status: "failed_evaluation"` (`3.85%` in [`docs/eval_smoke/report.json`](eval_smoke/report.json)) and blocked from promotion.
  - Registry promotion/rollback engine (`ModelRegistry`) + operator-gated `/api/v1/dataset/*`, `DatasetStore`, `split_dataset.py`, `train_landmark.py`, `train_cnn.py`, and `/dataset` UI (`DatasetStudio.tsx`).

---

## Next Planned Milestones

### Phase 1 — Multi-Signer Data Collection & Landmark ML Baseline (`landmark_ml`)
1. Collect a balanced, consent-granted corpus across multiple signers, lighting conditions, backgrounds, and left/right handedness using `SIGNARY_ENABLE_DATA_CAPTURE=true` + `/dataset`.
2. Train and evaluate `landmark_ml` via [`backend/training/train_landmark.py`](../backend/training/train_landmark.py) using strict `subject_id:session_id` group splits ([`backend/training/split_dataset.py`](../backend/training/split_dataset.py)).
3. Expand static vocabulary cleanly once per-class precision/recall on unseen subjects meets promotion gates (`test_macro_f1 >= 0.85`).

### Phase 2 — Calibration & Fingerspelling Replacement (`signary-cnn-v2` / Landmark Fingerspelling)
1. Implement `backend/training/calibrate.py` (temperature scaling / isotonic regression on held-out validation splits + reliability diagrams / ECE reporting) so reported `confidence` values are empirically calibrated.
2. Replace `signary-cnn-v1` using repaired [`backend/training/train_cnn.py`](../backend/training/train_cnn.py) or a landmark-based static fingerspelling classifier on a licensed human dataset (excluding motion letters `J` and `Z`, or clearly tagging motion support only after sequence modeling is built).
3. Gate promotion behind external-signer validation rather than synthetic/in-split accuracy.

### Phase 3 — Real-Time CPU Latency & Browser E2E Automation
1. Address CPU MediaPipe `IMAGE`-mode bottleneck (`1,028–1,176 ms` measured in baseline smoke tests): evaluate client-side MediaPipe Tasks WASM/WebGL landmark extraction (sending only 21 coordinates + optional diagnostics) or persistent `VIDEO`-mode tracking per session.
2. Add automated headless Playwright/DevTools webcam-mock E2E tests covering `/`, `/app`, and `/dataset`.
