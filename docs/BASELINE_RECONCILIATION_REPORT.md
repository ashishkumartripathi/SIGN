# Baseline Reconciliation Report — Mission 02

**Repository**: `https://github.com/ashishkumartripathi/SIGN`  
**Reconciliation Date**: 2026-12-05  
**Target Branch**: `main`

---

## 1. Git History Reconciliation

Inspection of `origin` revealed **two independent root commits** pushed to separate branches rather than a shared ancestor:

| Branch / Ref | Commit(s) | Parent | Origin Content |
|---|---|---|---|
| `main` | `77031ac` | *(root commit 1)* | **SignScribe** baseline: Flask (port `5000`, `backend/run.py`), `LandmarkCoreClassifier` (12 gestures), `LandmarkMLClassifier`, `DatasetStore` (`/api/v1/dataset/*`), `ModelRegistry` (`/api/v1/models/*`), root `*.md` docs, React/Tailwind v4 UI |
| `origin/feature/signary-initial` | `1d0f72e` → `af1d7a8` | *(root commit 2)* | **Signary** baseline: FastAPI/Uvicorn (port `8000`), `numpy_cnn.py`, `EnginePool`, `imageops.py`, `eval_smoke` corpus evaluation (`3.85%` CNN failure), `docs/*.md`, `docs/BRAND.md`, `legacy/`, `Vitest` tests, Warm Paper / Deep Forest React UI |

### Integration Strategy
- Merged `origin/feature/signary-initial` into `main` using `git merge --allow-unrelated-histories --no-ff --no-commit` so **both commit lineages (`77031ac` and `1d0f72e -> af1d7a8`) are preserved intact** with zero resets or force-pushes.
- Reconciled all 18 add/add conflicts and unified the codebase onto **one** runtime, **one** identity, and **one** documentation tree under `docs/` + root `README.md`.

---

## 2. Contradiction Resolution Matrix

| Contradiction | Authoritative Reconciled Resolution |
|---|---|
| **1. Product Identity (`SignScribe` vs `Signary`)** | **Signary** selected as the sole canonical identity (`docs/BRAND.md`, `docs/MASTER_VISION.md`, `README.md`, UI, `package.json`, `registry.json`). Upstream MIT attribution retained in `LICENSE`, `legacy/LICENSE`, and `docs/THIRD_PARTY_NOTICES.md`. |
| **2. Flask vs FastAPI** | **FastAPI** (`backend/app/main.py`) standardized as the single backend framework; superseded Flask modules removed. |
| **3. Port `5000` vs Port `8000`** | **Port `8000`** standardized across `backend/run.py`, `uvicorn app.main:app --port 8000`, `scripts/run.ps1`, `frontend/vite.config.ts`, and `docs/DEPLOYMENT.md`. |
| **4. `backend/run.py` vs Uvicorn** | `backend/run.py` refactored into a thin Uvicorn launcher invoking `app.main:app` on `127.0.0.1:8000` so both launch paths start the identical ASGI server. |
| **5. API Docs vs Actual Response Shapes** | `docs/API_DOCUMENTATION.md` updated to reflect actual `Prediction` (`status`, `gesture`, `confidence`, `margin`, `rejection`, `alternatives`, `hand`, `frame`, `timing`, `source`, `model`), `/api/v1/gestures`, `/api/v1/model/info`, `/api/v1/models`, and operator-gated `/api/v1/dataset/*`. |
| **6. Dataset Routes vs Privacy Claims** | Dataset & model-admin endpoints **do exist** (`/api/v1/dataset/*`, `/api/v1/models/*/promote`, `/api/v1/models/rollback`), are **disabled by default** (`SIGNARY_ENABLE_DATA_CAPTURE=false`), and are guarded by `require_operator_access` (loopback or `SIGNARY_OPERATOR_TOKEN` Bearer auth) plus server-side `consent_granted=true`. Live inference paths never persist frames. `docs/SECURITY_AND_PRIVACY.md` updated to match code. |
| **7. Model Registry vs Model Card** | `backend/models/registry.json` now records **both** `signary-landmark-core-v1` (active default, deterministic geometric rules — not ML) and `signary-cnn-v1` (`status: "failed_evaluation"`, `usable: false`, `validated: false`, `top1Accuracy: 0.0385`). `ModelRegistry.promote()` strictly refuses unusable/unvalidated models. |
| **8. Test Counts & Latency Claims** | Previous stale counts (`25` and `67`) replaced with fresh reconciled runs from this workspace: **88 backend pytest tests passing**, **13 frontend Vitest tests passing**, clean `tsc` and `vite build`, and live HTTP measurements (`~1,040–1,175 ms` per MediaPipe+inference request on this CPU). |
| **9. README vs Folder Structure** | `README.md` and `docs/ARCHITECTURE.md` updated to reflect the actual layout (`backend/`, `frontend/`, `docs/`, `legacy/`, `scripts/`). Stale duplicate root `.md` files removed in favor of `docs/`. |

---

## 3. Model & Recognition Audit Summary

- **Approach A — Landmark-Based (`signary-landmark-core-v1`, active default)**: Uses MediaPipe 21-landmark normalization + deterministic anatomical geometry rules for 12 static gestures (`open_palm`, `closed_fist`, `thumbs_up`, `thumbs_down`, `ok_sign`, `peace_sign`, `pointing_index`, `three_fingers`, `four_fingers`, `i_love_you`, `call_me`, `l_sign`). **Explicitly disclosed as deterministic geometric rules, NOT a trained ML classifier, and NOT calibrated on a human webcam corpus.** Optional `landmark_ml` remains unregistered (`null`) until locally trained.
- **Approach B — Image-Based CNN (`signary-cnn-v1`, diagnostic-only)**: Scored **3.85% top-1 accuracy (1/26, chance-level)** across 18 preprocessing configurations on `Marxulia/asl_sign_languages_alphabets_v03`. Marked `status: "failed_evaluation"`, `usable: false`, `validated: false`; blocked from promotion in `ModelRegistry.promote()`.
