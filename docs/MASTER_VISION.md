# MASTER VISION — Signary

## Vision

Signary is a local-first web application that recognizes a closed, documented vocabulary of static hand gestures and renders them into editable text with explicit uncertainty feedback.

## Mission

1. **Honest recognition over simulated output**: Every webcam frame and uploaded image flows through one computer vision pipeline.
2. **Clear uncertainty semantics**: Separate `no_hand`, `rest`, `unknown`, and `uncertain` from `recognized` rather than forcing an argmax guess.
3. **Transparent model status**: Clearly distinguish deterministic geometric rules (`landmark_core`) from trained ML models (`landmark_ml`) and honestly disclose failed artifacts (`signary-cnn-v1` at `3.85%` top-1).
4. **Local-first privacy**: Zero cloud AI dependencies and zero silent frame retention.

## Scope & Boundaries

- **In Scope**:
  - `landmark_core`: 12 deterministic static communication gestures (`HELLO`, `STOP`, `YES`, `NO`, `OK`, `PEACE`, `ATTENTION`, `THREE`, `FOUR`, `I LOVE YOU`, `CALL`, `SPACE`).
  - `landmark_ml`: Optional locally trained scikit-learn landmark model (unregistered until trained & validated).
  - `asl_cnn` (`signary-cnn-v1`, diagnostic-only): Inherited 29-class ASL fingerspelling CNN wrapped with MediaPipe hand cropping; currently marked **unusable (`failed_evaluation`, `3.85%` top-1)**.
  - Operator-gated local dataset capture (`/dataset`) disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false`).
- **Out of Scope**: Full sign-language translation, grammar/syntax, continuous motion signs, facial non-manual markers, two-handed signs, or certified medical/assistive use.

## Success Measures & Current Baseline Status

| Measure | Target | Current Reconciled State |
|---|---|---|
| Inherited CNN (`signary-cnn-v1`) top-1 | >= 85% | **3.85% (1/26) — FAILED EVALUATION, UNUSABLE** |
| Deterministic `landmark_core` synthetic benchmark | >= 95% | **100% (120/120 synthetic poses); human corpus untested** |
| Live HTTP `detect + classify` latency (CPU) | <= 250 ms p95 | **~1,041–1,175 ms** (MediaPipe 1.3.0 IMAGE graph CPU bound) |
| Backend + frontend automated tests | 100% pass | **88 backend pytest + 13 frontend Vitest passing** |
| Live Chrome DevTools + physical webcam E2E | Verified | **Not yet verified in live browser/webcam** |
