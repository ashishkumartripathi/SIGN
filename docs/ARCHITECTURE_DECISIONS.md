# Architecture Decision Records (ADRs) — Signary

## ADR-001: Canonical Product Identity — Signary
- **Decision**: Standardize on **Signary** (`docs/BRAND.md`) and retire the conflicting **SignScribe** name used on initial `main` (`77031ac`).
- **Context**: Two incompatible identities existed across branches (`SignScribe` on `main`, `Signary` on `feature/signary-initial`).
- **Rationale**: *Signary* ("a finite inventory of signs") states the exact scope boundary (closed static vocabulary, not full sign-language translation) and already had a complete `BRAND.md`, typography (`Instrument Serif`, `Inter`, `JetBrains Mono`), and WCAG-conscious Warm Paper / Deep Forest palette.
- **Consequences**: All UI titles, API metadata, registry IDs, and docs use `Signary`. Legal trademark clearance remains an open pre-commercial task (`docs/THIRD_PARTY_NOTICES.md` §7).

## ADR-002: Unified Backend Runtime — FastAPI + Uvicorn on Port 8000
- **Decision**: Standardize on FastAPI (`backend/app/main.py`) served via Uvicorn on port `8000`, with `backend/run.py` acting as a thin Uvicorn launcher.
- **Context**: `main` used Flask (`5000`) while `feature/signary-initial` introduced FastAPI (`8000`) with Pydantic schemas, `EnginePool`, request-id middleware, and generated OpenAPI `/api/docs`.
- **Rationale**: FastAPI provides declarative schema validation (`extra="forbid"`), non-blocking `asyncio.to_thread` dispatch over a bounded `EnginePool`, and same-origin SPA + `/docs/*.md` serving without duplicate route docs.
- **Consequences**: Flask dependencies and duplicate app factories were removed; both `uvicorn app.main:app --port 8000` and `python backend/run.py` launch the identical server.

## ADR-003: Dual-Engine Separation & Active Baseline Selection
- **Decision**: Keep `landmark_core` (`signary-landmark-core-v1`, deterministic anatomical geometry over 21 MediaPipe landmarks) as the default active engine, keep `landmark_ml` unregistered until locally trained & validated, and mark `signary-cnn-v1` (`asl_cnn`) as `failed_evaluation` / `usable: false`.
- **Context**: External evaluation (`docs/eval_smoke/report.json`) established `signary-cnn-v1` achieves only `3.85%` (1/26, chance-level) accuracy.
- **Rationale**: Shipping a chance-level classifier as active violates product honesty. Separating deterministic geometric rules (`landmark_core`) from trained ML (`landmark_ml` / `asl_cnn`) prevents confusing rule heuristics with calibrated machine learning.
- **Consequences**: `ModelRegistry.promote()` strictly rejects any model with `usable=false` or `validated=false`. Selecting `asl_cnn` in the UI displays a prominent diagnostic-only failure warning.

## ADR-004: Operator Boundary on Dataset & Model-Administration Endpoints
- **Decision**: Retain `/api/v1/dataset/*` and `/api/v1/models/*/promote` + `/rollback` behind `require_operator_access` (`SIGNARY_ENABLE_DATA_CAPTURE=false` by default; when enabled, requires loopback origin or constant-time `Authorization: Bearer <SIGNARY_OPERATOR_TOKEN>`).
- **Context**: `feature/signary-initial` docs claimed no dataset endpoints existed, while `main` exposed dataset/training/promotion endpoints without an authentication/origin boundary.
- **Rationale**: A frontend consent checkbox cannot protect network-exposed APIs. Server-side disablement by default + loopback/token enforcement + `consent_granted=true` enforcement protects local data and prevents unauthorized model promotion.
- **Consequences**: Public inference (`POST /api/v1/predict/*`) never writes pixels to disk; operator workflows are explicitly opt-in.

## ADR-005: Single Canonical Documentation Root (`docs/` + `README.md`)
- **Decision**: Store all 15 engineering, brand, audit, and reconciliation documents in `docs/`, keeping only `README.md` and `LICENSE` at the repository root.
- **Rationale**: Eliminates duplicate root-vs-`docs/` Markdown drift and integrates cleanly with FastAPI's read-only `/docs/{filename}` endpoint.
