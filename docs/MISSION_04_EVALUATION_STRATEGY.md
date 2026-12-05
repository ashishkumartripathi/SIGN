# Mission 04 — Evaluation Strategy

- **Branch**: `feature/mission-04-vocabulary-readiness` (base `e085823`)
- **Last updated**: 2026-12-05
- **Code Anchors**: [`backend/training/evaluate_landmarks.py`](../backend/training/evaluate_landmarks.py), [`backend/app/model_registry.py`](../backend/app/model_registry.py)

---

## 1. Strict Evidence & Separation Rules

1. **Synthetic vs. Human Results Never Mixed**: Synthetic pose suites (`backend/tests/test_vision.py`) strictly verify mathematical invariants (rotation, aspect scaling, NaN rejection). They cannot be promoted as human recognition accuracy.
2. **Legacy Failed CNN Blocked**: `signary-cnn-v1` (`3.85%` in `docs/eval_smoke/report.json`) remains `status: "failed_evaluation"`, `usable: false`, `validated: false`. `ModelRegistry.promote()` refuses promotion of any model failing human validation.
3. **Participant-Independent Held-Out Scoring Only**: Reported accuracy, macro-F1, rejection, and calibration curves must come strictly from **unseen participants (`subject_id` disjoint from training/tuning)** via [`split_feature_records(..., group_by="subject")`](../backend/training/split_dataset.py).

---

## 2. Two-Tier Metrics Framework

### Tier A — Frame / Static Sign Metrics (Already Implemented in `evaluate_landmarks.py`)
Used for static vocabulary subsets (`i_love_you`, `landmark_core`, and frame-level `landmark_ml`):
- Per-gesture **Precision, Recall, F1, Support**
- **Overall Accuracy** vs **Accuracy When Answered** + **Coverage**
- Full **Confusion Matrix** (`rowsTruth × colsPred` including `__rejected__`)
- **Unknown / Rejection Rate** (`unknown + uncertain + no_hand` fraction on valid signs)
- **False Recognition Rates**:
  - `inVocabFalseRecognitionRate`: wrong class emitted instead of rejecting (e.g., open palm emitting `"HELLO"` on `"STOP"`)
  - `oovFalseRecognitionRate`: unsupported/negative frames (`__unknown__`, `__no_hand__`) falsely accepted
- **Condition Breakdowns**: sliced by `handedness` (`Left` vs `Right`), `lighting`, `background`, and `distance_tag`
- **CPU Latency**: `detect`, `classify`, and `total` **`p50` and `p95`** measured end-to-end from image input (ensuring visible-hand detection cost is measured rather than only empty frames)

### Tier B — Temporal Sequence & Stream Metrics (Required Before Promoting 19-Sign Models)
Because 17/19 target labels require motion/temporal context and/or two hands:
1. **Clip-Level Macro-F1 & Balanced Accuracy**: Balanced across all active classes on unseen-subject recordings (including Left/Right & OOV negative clips).
2. **Cross-Participant Stability (`stabilizedLabelFlipRate` & Temporal IoU)**: Measures consecutive agreement across frame sequences and prevents single-sign double triggers.
3. **Stream False-Trigger Rate (Per Minute of Rest/Conversation)**: Evaluates continuous unscripted webcam streams where the signer rests, scratches face, or chats casually (`target: <= 0.5 false word commits/min`).
4. **Probability Calibration (ECE & Reliability Diagram)**: Verifies that `confidence >= threshold` actually reflects empirical posterior precision (fixing `calibrated: false` on heuristic models).
5. **Two-Hand Fail-Closed Check**: For every `2H` sign (`help`, `more`, `pain`, `how`, `what`, `when`, `my_name_is`), hiding either hand must yield `unknown`/`uncertain` — never confident emission from one hand alone.

---

## 3. Promotion Acceptance Gates (Required to Enable Any New Model in `registry.json`)

No static or temporal model may replace `signary-landmark-core-v1` or advertise 19-sign support unless ALL of the following pass on a consented held-out test split (`>= 3` unseen participants):
- Held-out **Unseen-Participant Macro-F1 ≥ 0.85** across every supported vocabulary class (minimum per-class recall `≥ 0.75`).
- **OOV False Recognition Rate ≤ 0.05** (`≤ 5%` false accepts on `__unknown__` / `__no_hand__` negatives).
- **Left vs Right Hand Accuracy Gap ≤ 0.05** (`5` percentage points max parity delta).
- **Stream Latency**: End-to-end inference budget compatible with target sampling (`p95 <= 120 ms` per frame/window evaluation cleanly without UI stalls).
- **Empirical Calibration**: Held-out Expected Calibration Error (`ECE <= 0.08`) documented in [`registry.json`](../backend/models/registry.json) before `calibrated: true` may be set.
