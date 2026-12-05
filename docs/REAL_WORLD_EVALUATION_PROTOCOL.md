# Signary — Real-World Evaluation Protocol

Last updated: **2026-12-05**. Implemented by [`backend/training/evaluate_landmarks.py`](../backend/training/evaluate_landmarks.py), [`backend/app/dataset/store.py`](../backend/app/dataset/store.py), and [`backend/training/split_dataset.py`](../backend/training/split_dataset.py).

Synthetic unit tests (`backend/tests/test_vision.py`) **must never** be reported as real-world human accuracy. This protocol defines how to collect consented recordings and measure true recognition performance.

---

## 1. Consent & Privacy Requirements (Mandatory)

1. Collection routes are disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false`). Operators must explicitly enable local capture (`SIGNARY_ENABLE_DATA_CAPTURE=true`) and set `SIGNARY_OPERATOR_TOKEN` if accessible beyond direct loopback.
2. Every participant must provide explicit informed consent prior to recording. Both `POST /api/v1/dataset/samples` (`consent_granted: true`) and `evaluate_consented_dataset()` enforce `consent_granted === true` and **refuse or skip** any unconsented sample.
3. All recordings remain stored strictly locally under `SIGNARY_DATA_DIR` (`backend/data/`, git-ignored) unless explicitly exported by the operator with participant approval. Do not commit participant images to Git.

---

## 2. Corpus Design Requirements

A valid baseline evaluation corpus should collect:
- **Participants (`subject_id`)**: At least `5–10+` distinct individuals with varied hand proportions and skin tones.
- **Handedness**: Balanced **Left** and **Right** hand captures across all gestures.
- **Gestures**: All `12` `landmark_core` gestures (`open_palm`, `closed_fist`, `thumbs_up`, `thumbs_down`, `ok_sign`, `peace_sign`, `pointing_index`, `three_fingers`, `four_fingers`, `i_love_you`, `call_me`, `l_sign`) **plus** explicit negative / out-of-vocabulary samples (`label = "__unknown__"` for unsupported ASL poses like `U`/`R`/relaxed rest hands, and `label = "__no_hand__"` for empty/background scenes).
- **Environmental Stratification** (optional condition tags supported by `/api/v1/dataset/samples` and stored in `manifest.jsonl`):
  - `lighting`: e.g. `bright`, `indoor_mixed`, `low_light`, `backlit`
  - `background`: e.g. `plain`, `cluttered`, `skin_tone_backdrop`
  - `distance_tag`: e.g. `near`, `medium`, `far`, `tilted_30deg`
- **Temporal Sequences**: Record short ordered clips (e.g. `5–10` consecutive frames per gesture within a `(subject_id, session_id)` stream) alongside varied static poses so frame-to-frame stability can be measured.
- **Participant-Independent Splitting (`landmark_ml` training)**: [`backend/training/split_dataset.py`](../backend/training/split_dataset.py) uses `GroupShuffleSplit` keyed on `subject_id` / `session_id` so the same person/session never appears in both `train` and `test`.

---

## 3. Repeatable Evaluation Command & Metrics

Run from `backend/`:

```powershell
..\.venv\Scripts\python.exe -m training.evaluate_landmarks `
  --dataset-dir data\raw\<dataset_id> `
  --engine landmark_core `
  --out ..\docs\eval_human_report.json
```

The script feeds every consented saved image through `HandDetector -> extract_landmark_features(..., aspect_ratio=w/h) -> classifier` and writes a JSON report containing:

1. **Per-gesture Precision, Recall, F1, Support, Answered & Rejected counts**
2. **Overall Accuracy & Accuracy When Answered**
3. **Confusion Matrix** (`rowsTruth` × `colsPred` including `__rejected__`)
4. **Unknown / Rejection Rate** (`unknown`, `uncertain`, `no_hand` fraction on in-vocab samples)
5. **False Recognition Rates**:
   - `inVocabFalseRecognitionRate`: wrong accepted label rate over in-vocab samples
   - `oovFalseRecognitionRate`: false acceptance rate over negative `__unknown__` / `__no_hand__` samples
6. **Consecutive-Frame Prediction Stability** (`rawConsecutiveAgreement` and simulated 3-frame `stabilizedLabelFlipRate`)
7. **Latency Percentiles (`ms`)**: `detectP50`, `detectP95`, `classifyP50`, `classifyP95`, `totalP50`, `totalP95`
8. **Stratified Breakdowns**: accuracy & rejection rate sliced by `handedness`, `lighting`, `background`, and `distanceTag`
9. **`evaluationType: "real_human_recorded"`** (distinct from synthetic sanity suites)
