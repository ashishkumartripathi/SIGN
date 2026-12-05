# Mission 05 — Isolated Temporal Recognition Foundation Report

- **Dedicated Branch**: `feature/mission-05-temporal-foundation`
- **Verified Base Commit**: `eba9308bf3be85649c8cfe12de651df6fc50d676` (`feature/mission-04-vocabulary-readiness`)
- **Isolated Worktree Path**: `K:\All Project - One Place\SIGN LANGUAGE\signary-mission-05-wt`
- **Last updated**: 2026-12-05

---

## 1. Original Architecture Findings

Auditing the Mission 04 baseline (`eba9308`) identified five structural blockers preventing dynamic and two-handed sign support:
1. [`backend/app/vision/hand_detector.py`](../backend/app/vision/hand_detector.py): MediaPipe `HandLandmarker` was configured with `max_hands=2`, yet `_from_tasks` (`chosen = hands[best_idx]`) and `_from_solutions` discarded secondary hands before returning `HandObservation`.
2. [`backend/app/vision/landmark_features.py`](../backend/app/vision/landmark_features.py): Normalised single-hand geometry existed cleanly, but no 3D palm-facing normal vector (`cross(index_mcp - wrist, pinky_mcp - wrist)`) was exposed to separate palm-forward from dorsal orientation.
3. **No Temporal Buffering or Sequence Extraction**: API schemas ([`schemas.py`](../backend/app/schemas.py)) and [`services.py`](../backend/app/services.py) accepted only stateless single-image requests with zero chronological ordering, dropout accounting, or motion kinematics.
4. **Static Registry Only**: [`registry.json`](../backend/models/registry.json) tracked static rules (`landmark_core`), local static sklearn (`landmark_ml`), and failed static CNN (`asl_cnn`) with no versioned temporal recognizer interface.
5. **Static Frame Debouncer (`transcript.ts`)**: Assumed discrete labels repeat identically on consecutive frames; incompatible with dynamic trajectory signs (`thank_you`, `yes`, `more`, etc.) and sliding-window tails.

---

## 2. Mission Objectives

Build an isolated, strictly backward-compatible temporal recognition foundation featuring:
- Dual-hand landmark preservation in `HandDetector`.
- Anatomical 3D palm orientation normals alongside isotropic aspect-corrected normalization.
- Bounded configurable temporal frame buffer (`16–24` frame target band, default `20`, `min_frames=8`).
- Timestamped multi-hand kinematic feature extraction with missing-frame and gap handling.
- Versioned `TemporalRecognizer` interface registered safely as an experimental untrained scaffold (`usable: false`, `validated: false`) alongside `POST /api/v1/predict/sequence`.
- Transition-aware frontend sequence committer (`temporalCommitter.ts`) with duplicate suppression and explicit interruption states.

---

## 3. Design Decisions & Rationale

| Component | Design Choice | Rationale |
|---|---|---|
| **Multi-hand retention** | Add `DetectedHand` tuple (`hands`) on `HandObservation` sorted highest-score first | Retains both hands cleanly (`count=2`, `hands[]`) without breaking any single-hand field (`landmarks`, `handedness`, `bbox`) consumed by existing callers. |
| **3D palm orientation** | `compute_palm_orientation(pts_iso, handedness)` computing chirality-aligned unit normal | Uses isotropic `(x, y, z)` coordinates so front vs dorsal Z-polarity is physically consistent across Left/Right hands and non-square frames while leaving the existing 79-dim `landmark_ml` vector backwards-compatible. |
| **Temporal buffer (`temporal_buffer.py`)** | Thread-safe `TemporalFrameBuffer` (`deque(maxlen=window_size)`) + LRU `SessionBufferStore(max_sessions=64)` | Prevents unbounded RAM growth, enforces strictly monotonic timestamps, evicts frames older than `max_age_ms` (`2500 ms`), resets cleanly after large gaps (`> 900 ms`), and retains empty (`no_hand`) timestamps so dropout rate is measured honestly. |
| **Kinematics (`temporal_features.py`)** | `TemporalWindowFeatures` emitting a 30-dim fixed vector | Computes valid/two-hand/dropout fractions, duration, net displacement, RMS wrist speed, X/Y oscillation sign reversals, mean 3D palm normals per slot, inter-hand wrist distance min/mean/std, and finger extension mean/std. |
| **Fail-closed engine (`temporal_classifier.py`)** | `TemporalFoundationRecognizer` + `TemporalSequenceClassifier` behind `TemporalRecognizer` protocol | `TemporalFoundationRecognizer` enforces `no_hand`, `insufficient_temporal_window`, `interrupted_hand_dropout`, and explicit `unknown` (`temporal_model_untrained`) — refusing to invent dynamic classifications. `TemporalSequenceClassifier` enforces confidence, margin, and fail-closed `missing_second_hand_for_two_hand_sign` gates for future trained models. |
| **Selectable API (`routes.py`, `schemas.py`)** | Additive `POST /api/v1/predict/sequence` (`frames[]` or `sessionId + frame + timestampMs`) | Independent from `/predict/frame` and `/predict/image`; keeps `defaultEngine = "landmark_core"` unchanged. |
| **Transition committer (`temporalCommitter.ts`)** | Separate state machine (`idle -> collecting -> candidate -> recognized -> cooldown / interrupted`) | Requires multi-tick candidate confirmation, enforces cooldown + neutral-return release lock against sliding-window duplicate inserts, and surfaces dropout/gap interruptions cleanly without touching `transcript.ts`. |

---

## 4. Files Created and Modified

### Created
- [`backend/app/vision/temporal_features.py`](../backend/app/vision/temporal_features.py)
- [`backend/app/vision/temporal_buffer.py`](../backend/app/vision/temporal_buffer.py)
- [`backend/app/vision/temporal_classifier.py`](../backend/app/vision/temporal_classifier.py)
- [`backend/tests/test_temporal_foundation.py`](../backend/tests/test_temporal_foundation.py)
- [`frontend/src/lib/temporalCommitter.ts`](../frontend/src/lib/temporalCommitter.ts)
- [`frontend/src/lib/temporalCommitter.test.ts`](../frontend/src/lib/temporalCommitter.test.ts)
- `docs/MISSION_05_FINAL_REPORT.md` (this report)

### Modified
- [`backend/app/vision/hand_detector.py`](../backend/app/vision/hand_detector.py) (`DetectedHand`, `hands` preservation, public `"hands"` serialization)
- [`backend/app/vision/landmark_features.py`](../backend/app/vision/landmark_features.py) (`compute_palm_orientation`, `palm_normal` field)
- [`backend/app/model_registry.py`](../backend/app/model_registry.py) (`landmark_temporal` family loading)
- [`backend/models/registry.json`](../backend/models/registry.json) (registered `signary-temporal-foundation-v1` with `usable: false`, `validated: false`, blocked from promotion)
- [`backend/app/schemas.py`](../backend/app/schemas.py) (`SequenceFrameItem`, `SequenceRequest`)
- [`backend/app/services.py`](../backend/app/services.py) (`SessionBufferStore`, `TemporalFoundationRecognizer`, `RecognitionService.predict_sequence`)
- [`backend/app/routes.py`](../backend/app/routes.py) (`POST /api/v1/predict/sequence`, `landmark_temporal` entry in `GET /api/v1/model/info`)

---

## 5. Compatibility Assessment

- **`landmark_core` (`signary-landmark-core-v1`) remains active default**: All 12 static gesture classes, thresholds (`0.62` / `0.14`), `79`-dim `feature_vector` layout, and `/api/v1/predict/frame` + `/predict/image` behavior are preserved intact.
- **`signary-cnn-v1` remains blocked**: Remains `status: "failed_evaluation"`, `usable: false`, and rejected by `ModelRegistry.promote()`.
- **`signary-temporal-foundation-v1` cannot become active default**: Marked `experimental_uncalibrated`, `usable: false`, `validated: false`, and blocked from promotion until trained and evaluated on human data.
- **Running prototype untouched**: Live Signary instance on port `8000` (`Sign Language Gesture Recognition Prototype`), Mission 04 worktree (`signary-mission-04-wt`), `main`, and `.venv` remained isolated and unmodified throughout.

---

## 6. Test Results (Executed Inside Isolated `signary-mission-05-wt`)

- **Backend `pytest`** (`..\.venv\Scripts\python.exe -m pytest -v` from `signary-mission-05-wt/backend`):
  - **`108 passed, 1 warning in 58.09s`** (warning: upstream `fastapi/telemetry/_api.py` OpenTelemetry `DeprecationWarning`).
  - Verified all existing suites (`102` tests) plus `6` new tests in `tests/test_temporal_foundation.py` covering multi-hand sorting/retention, front/back 3D palm normals, buffer capacity/monotonicity/gap resets/session LRU, kinematic wave reversal & dropout metrics, fail-closed states + 2H guard, registry promotion blocking, and `POST /api/v1/predict/sequence` batch & stateful modes.
- **Frontend checks** (from `signary-mission-05-wt/frontend`):
  - `npx tsc --noEmit -p tsconfig.app.json`: **0 errors**
  - `npx vitest run`: **`3 test files passed, 23 tests passed`** (`temporalCommitter.test.ts`: `3`, `transcript.test.ts`: `15`, `RecognitionApp.test.tsx`: `5`)
  - `npm run build`: **421 modules transformed**, built cleanly in `5.17s` into `signary-mission-05-wt/backend/frontend_dist/` (git-ignored).

---

## 7. Known Limitations

1. **No Trained Dynamic Sign Weights**: `signary-temporal-foundation-v1` executes the full detection, buffering, orientation, and kinematic path, then explicitly returns `unknown` (`temporal_model_untrained`) for complete windows until human dynamic recordings are collected and trained.
2. **Upper-Body Pose Anchors Not Integrated Yet**: Signs anchored to temple, chin, mouth, or chest (`hello`, `thank_you`, `please`, `sorry`, `eat`, `drink`, `my_name_is`) still await `PoseLandmarker` face/torso anchor integration defined in [`MISSION_04_TARGET_RECOGNITION_ARCHITECTURE.md`](MISSION_04_TARGET_RECOGNITION_ARCHITECTURE.md).
3. **Window Sizing & Sampling Rate**: Default `16–24` frame window (`window_size=20`, `min_frames=8`) is an unvalidated architectural target and depends on client sampling rate (`fps`). Fast oscillations (`no`, `where`) need `>= 15 Hz` landmark sampling in future milestones.
4. **Live Browser UI & Hardware Webcam**: Not connected to the running web app during this isolated mission; `temporalCommitter.ts` is not wired into `RecognitionApp.tsx` yet because no validated temporal model exists.

---

## 8. Dataset & Human-Validation Requirements

Before any temporal model (`landmark_temporal`) may set `usable: true` or leave experimental status:
1. Obtain qualified signer dialect sign-off on all dynamic/two-hand target labels (`SV`).
2. Record consented multi-participant sequences (`>= 15–20` participants, balanced Left/Right, varied lighting/backgrounds/distances, plus OOV/rest transitions) preserving contiguous timestamped frames per [`MISSION_04_HUMAN_DATASET_PROTOCOL.md`](MISSION_04_HUMAN_DATASET_PROTOCOL.md).
3. Enforce strict participant-independent train/val/test separation (`group_by="subject"`) and verify acceptance gates (unseen-participant macro-F1 `>= 0.85`, OOV false recognition `<= 0.05`, two-hand fail-closed check, false triggers/min `<= 0.5`) per [`MISSION_04_EVALUATION_STRATEGY.md`](MISSION_04_EVALUATION_STRATEGY.md).

---

## 9. Git Branch & Exact Commit Traceability

- **Mission Branch**: `feature/mission-05-temporal-foundation` (created cleanly from Mission 04 `eba9308bf3be85649c8cfe12de651df6fc50d676`).
- **Commit Hash**: Recorded on `origin/feature/mission-05-temporal-foundation` immediately following final check and commit (see completion summary / `git log -n 1` on branch).

---

## 10. Worktree & Working-Tree Status

- Isolated worktree: `K:\All Project - One Place\SIGN LANGUAGE\signary-mission-05-wt` (`feature/mission-05-temporal-foundation`, committed & clean).
- Mission 04 worktree: `K:\All Project - One Place\SIGN LANGUAGE\signary-mission-04-wt` (`feature/mission-04-vocabulary-readiness` @ `eba9308`, unmodified).
- Original running repository: `K:\All Project - One Place\SIGN LANGUAGE\Sign Language Gesture Recognition Prototype` (`main` @ `e085823`, live daemon untouched, `M scripts/run.ps1` BOM diff preserved verbatim).
