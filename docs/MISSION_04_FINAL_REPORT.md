# Mission 04 — Final Consolidated Report

- **Branch**: `feature/mission-04-vocabulary-readiness` (branched strictly from `main` @ `e085823` in isolated worktree `signary-mission-04-wt`)
- **Last updated**: 2026-12-05

---

## 1. Executive Assessment Summary

Mission 04 evaluated Signary's codebase and recognition pipeline against the **19 reference vocabulary targets** (`hello`, `my_name_is`, `thank_you`, `yes`, `no`, `help`, `i_love_you`, `please`, `sorry`, `stop`, `pain`, `eat`, `drink`, `more`, `bathroom`, `how`, `what`, `where`, `when`):

1. **Vocabulary Feasibility**: Only **`1 / 19`** (`i_love_you`) is genuinely static and unambiguous on the shipped single-hand, single-frame pipeline. One more (`stop`) is static-leaning (`open_palm` facing outward) yet collides directly with the shipped `open_palm → "HELLO"` alias and lacks palm-normal orientation modeling. The remaining **`17 / 19`** require temporal sequences (`17`), two-hand extraction (`7`), body/face landmarks (`7`), or orientation (`11`), and all **`19 / 19`** lack verified reference media (`SV`).
2. **Shipped Alias Hazard**: The existing 12 deterministic classes in [`CORE_LANDMARK_VOCABULARY`](../backend/app/vocabulary.py) (`open_palm → HELLO`, `closed_fist → STOP`, `thumbs_up → YES`, `thumbs_down → NO`, `pointing_index → ATTENTION`) are handshape aliases with English word displays rather than genuine ASL/ISL signs.
3. **Architecture Audit**: Inspected MediaPipe (`HandDetector` discards secondary hands despite `max_hands=2`; no `PoseLandmarker`), `landmark_features.py` (no 3D palm normal, no inter-hand/body anchors, no temporal kinematics), API schemas (`FrameRequest` single image only), frontend loop (`4 Hz` single-frame JPEGs + 3-identical-frame `transcript.ts` debouncer), and `split_feature_records` (`subject_id::session_id` allowed same-participant leakage across sessions).
4. **Recommended Target Architecture**: **Option C (Multi-Landmark Temporal Pipeline)** — retain dual hands + add sparse upper-body `PoseLandmarker` + 3D palm normals + `16–24` frame sliding window with compact sequence classifier (`BiGRU`/`1D-TCN` or windowed GBDT/MLP) and transition-aware transcript committer, backed by [`MISSION_04_HUMAN_DATASET_PROTOCOL.md`](MISSION_04_HUMAN_DATASET_PROTOCOL.md) and [`MISSION_04_EVALUATION_STRATEGY.md`](MISSION_04_EVALUATION_STRATEGY.md). Interim product messaging remains restricted strictly to documented static capabilities (Option A).

---

## 2. Justified Small Code & Diagnostic Improvements Implemented

In strict compliance with scope constraints (no large new model training, no false 19-sign claims, `signary-cnn-v1` remains `usable: false`), the following targeted improvements were implemented and verified:
1. [`backend/app/vocabulary.py`](../backend/app/vocabulary.py) & [`backend/app/routes.py`](../backend/app/routes.py): Added machine-readable `REFERENCE_VOCABULARY_19` readiness metadata and exposed `referenceVocabulary19` additively on `GET /api/v1/gestures?engine=landmark_core`.
2. [`backend/training/split_dataset.py`](../backend/training/split_dataset.py): Updated `split_feature_records(..., group_by="subject")` so multi-session recordings from a single participant never straddle train/val/test when `>= 3` participants exist.
3. [`frontend/src/app/RecognitionPanel.tsx`](../frontend/src/app/RecognitionPanel.tsx): Added explicit `N hands · primary only` warning badge whenever MediaPipe detects multiple hands (`hand.count > 1`).
4. [`backend/tests/test_vocabulary_readiness.py`](../backend/tests/test_vocabulary_readiness.py): Added 4 regression/diagnostic tests verifying the 19-sign readiness tally, API exposure, `HandDetector._from_tasks` second-hand drop observation (`hand_count=2`), and zero multi-session participant leakage.
5. Updated [`AI_MODEL_CARD.md`](AI_MODEL_CARD.md) and [`TESTING_REPORT.md`](TESTING_REPORT.md) cleanly.

---

## 3. Six Required Mission 04 Deliverables

1. [`MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md`](MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md)
2. [`MISSION_04_RECOGNITION_ARCHITECTURE_GAP_ANALYSIS.md`](MISSION_04_RECOGNITION_ARCHITECTURE_GAP_ANALYSIS.md)
3. [`MISSION_04_TARGET_RECOGNITION_ARCHITECTURE.md`](MISSION_04_TARGET_RECOGNITION_ARCHITECTURE.md)
4. [`MISSION_04_HUMAN_DATASET_PROTOCOL.md`](MISSION_04_HUMAN_DATASET_PROTOCOL.md)
5. [`MISSION_04_EVALUATION_STRATEGY.md`](MISSION_04_EVALUATION_STRATEGY.md)
6. [`MISSION_04_FINAL_REPORT.md`](MISSION_04_FINAL_REPORT.md) (this document)

---

## 4. Verification Status

- **Backend `pytest`**: `102 passed, 1 warning in 102.73s` inside `signary-mission-04-wt/backend`.
- **Frontend checks**: `npx tsc --noEmit -p tsconfig.app.json` (`0` errors), `npx vitest run` (`2 test files / 20 tests passed`), `npm run build` (`421` modules built in `5.41s`).
- **Remaining Blockers Outside Environment**: Zero consented human participant corpus exists yet; physical browser webcam and qualified-signer dialect verification remain pending outside this environment.
