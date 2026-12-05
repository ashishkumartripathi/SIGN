# Signary — AI Model Card & Recognition Audit

Last reconciled: **2026-12-05** (updated for Mission 03) against [`backend/models/registry.json`](../backend/models/registry.json) and the Signary codebase.

Signary registers and surfaces three recognition engines. Only **`signary-landmark-core-v1`** is active by default; the inherited **`signary-cnn-v1`** model failed external evaluation at chance level (`3.85%`) and is permanently flagged unusable and blocked from promotion.

---

## 1. Engine Summary

| Engine Key | Registry ID | Type | Active by Default | Vocabulary | Trained ML? | Human Eval Status | Usable? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `landmark_core` | `signary-landmark-core-v1` | Deterministic geometric rules over 21 MediaPipe landmarks | **Yes** (`activeByEngine.landmark_core`) | 12 static gestures | **No** (`trained: false`) | **Not evaluated on human corpus** (`humanCorpusEvaluation: null`; synthetic `120/120` only) | Yes (scope-bound baseline) |
| `landmark_ml` | `null` (none registered) | scikit-learn pipeline (`extra_trees` / `random_forest` / `rbf_svm`) via [`backend/training/train_landmark.py`](../backend/training/train_landmark.py) | No | Custom local dataset labels | Yes (once trained locally) | Not trained out of the box | Only after operator training passes `min_test_f1` |
| `asl_cnn` | `signary-cnn-v1` | 2D Keras CNN (`64×64` RGB, 30 logits → 29 classes) inherited from `314Harsh/Sign-Language-Translator` | **No** (`activeByEngine.asl_cnn: null`) | 26 letters (`A`–`Z`) + `del`, `nothing`, `space` | Yes (upstream weights, provenance incomplete) | **FAILED**: `3.85%` top-1 (`1/26`, chance level) in [`docs/eval_smoke/report.json`](eval_smoke/report.json) | **No (`usable: false`, `validated: false`)** |

---

## 2. Active Default: `signary-landmark-core-v1` (`landmark_core`)

### Architecture & Decision Policy
1. **Detector**: Google MediaPipe `HandLandmarker` (`IMAGE` mode, [`backend/models/mediapipe/hand_landmarker.task`](../backend/models/mediapipe/hand_landmarker.task)) extracts 21 3D hand landmarks and handedness. Frames with no hand or bounding-box height below `SIGNARY_MIN_HAND_FRACTION` (`0.04`) terminate early (`no_hand`).
2. **Normalization**: Coordinates are aspect-corrected (`x` and `z` scaled by `width / height` for consistency between widescreen camera frames and portrait uploads), translated to wrist index `0`, and scaled by palm size so classification is invariant to camera distance and 2D position.
3. **Classifier ([`backend/app/vision/landmark_classifier.py`](../backend/app/vision/landmark_classifier.py))**: Evaluates deterministic anatomical geometry (finger extension ratios, thumb opposition/spread, index-loop/pinch constraints, vertical thumb direction) rather than learned weights.
4. **OOD & Margin Gates**: `signary-landmark-core-v1` enforces conjunctive heuristic thresholds (`confidenceThreshold: 0.62`, `marginThreshold: 0.14` in `registry.json` and exposed consistently via `/api/v1/model/info`; overrideable within `[0.2, 0.99]` / `[0.0, 0.99]` per frame request without mutating shared classifier state). Output statuses are `recognized`, `uncertain`, `unknown`, `rest`, or `no_hand`.

### Supported Vocabulary (`CORE_LANDMARK_VOCABULARY`, 12 static gestures)
- Words (11): `open_palm` (`HELLO`), `closed_fist` (`STOP`), `thumbs_up` (`YES`), `thumbs_down` (`NO`), `ok_sign` (`OK`), `peace_sign` (`PEACE`), `pointing_index` (`ATTENTION`), `three_fingers` (`THREE`), `four_fingers` (`FOUR`), `i_love_you` (`I LOVE YOU`), `call_me` (`CALL`).

  > **Scope correction (Mission 04, 2026-12-05).** "Words (11)" is a *handshape
  > inventory*, not a sign inventory. Each class detects finger-extension geometry and
  > prints an English word; it does **not** recognise the ASL/ISL sign of that name.
  > Most of those signs are produced with motion, two hands, or body contact, none of
  > which this pipeline observes. Measured on 26 real photographs of ASL letters, a
  > closed fist emits `STOP` (letters E/J/M/S/T) and a thumb-up emits `YES` (letter A)
  > at up to 0.980 confidence — see
  > [`MISSION_04_HUMAN_VALIDATION_REPORT.md`](MISSION_04_HUMAN_VALIDATION_REPORT.md) §2.2.
  > Of the 19-sign reference vocabulary, **one** (`i_love_you`) is genuinely a static
  > sign this engine can express; see
  > [`MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md`](MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md).
- Control (1): `l_sign` (` ` / space token).

### Verification & Limitations (Important)
- **Not trained ML, not calibrated**: `trained: false`, `calibrated: false`, `calibratedOn: "uncalibrated_heuristic_thresholds"`. Probability-like confidence values are geometric rule match scores, not calibrated posterior probabilities.
- **No human-corpus accuracy claim**: The only quantitative check on record is a synthetic perturbation benchmark (`120` synthetic 21-landmark poses across the 12 classes in [`backend/tests/test_vision.py`](../backend/tests/test_vision.py), `1.0` synthetic accuracy, classifier-only median latency `2.61 ms`, p95 `3.495 ms`). Real-world webcam accuracy across diverse signers, skin tones, camera angles, and occlusion has **not** been measured yet.
- **CPU Latency Profile**: Under [`backend/training/evaluate_landmarks.py`](../backend/training/evaluate_landmarks.py) and live HTTP profiling, pure feature extraction (`p50 = 0.123 ms`) and geometric classification (`p50 = 0.101 ms`) are sub-millisecond, `640×360` empty-frame MediaPipe detection runs in `p50 = 11.84 ms`, and keep-alive `127.0.0.1` HTTP round-trips run at `p50 = 18.63 ms` (`p95 = 44.49 ms`). Previous `>1 s` client timings were traced to two distinct causes: Windows IPv6 `::1` fallback stalls on `localhost` (`2,226 ms` vs `192 ms` on fresh `127.0.0.1`) and slow Keras CNN execution (`928.6 ms` classify latency in `eval_smoke`). Detection with visible hands and large uploads remains slower (~`146 ms` `detectP50` observed in `eval_smoke`).
- **Scope**: Static single-hand poses only. Continuous signing, ASL grammar, facial expressions, non-manual markers, fingerspelling motion (`J`, `Z`), and two-handed spatial grammar are unsupported.

---

## 3. Diagnostic / Failed Entry: `signary-cnn-v1` (`asl_cnn`)

### Provenance & Integrity
- **Source**: Inherited unmodified from `github.com/314Harsh/Sign-Language-Translator` (`model.h5`, SHA-256 `271becca6c79222a7b4dea08e6bfe5f81a8f8895193cba65ced76abdbc571d5c`; `labels.json`, SHA-256 `597b2041ffdcf5c1fdae0014592d65f6e75c139482c85efc46e7b8abba37c50a`).
- **Architecture**: `64×64×3` RGB scaled by `1/255` -> `Conv2D(32)` -> `MaxPool` -> `Conv2D(64)` -> `MaxPool` -> `Conv2D(128)` -> `MaxPool` -> `Flatten` -> `Dense(128)` -> `Dropout(0.5)` -> `Dense(30, softmax)` (`A`, `A_aug`, `B`–`Z`, `del`, `nothing`, `space`; `A_aug` folded into `A`).

### Evaluation Evidence (`docs/eval_smoke/report.json`)
Evaluated on **26 external images** (`1` per letter `A`–`Z`) from `Marxulia/asl_sign_languages_alphabets_v03`:
- **Product Top-1 Accuracy**: **`0.0385` (`3.85%`, `1/26` correct)** — indistinguishable from `1/26` chance.
- **Coverage**: `0.6923` (`18/26` answered, `8/26` rejected).
- **Top-1 Accuracy When Answered**: `0.0556` (`1/18`).
- **Macro F1**: `0.0192`.
- **18-Variant Sweep**: Confirmed chance-level performance across color-order, crop-padding, and preprocessing variations; also documented upstream `RandomFlip("horizontal")` + train/val split leakage risks in the original training script.

### Registry Safeguards
- `backend/models/registry.json` pins `status: "failed_evaluation"`, `usable: false`, `validated: false`, and `activeByEngine.asl_cnn: null`.
- `ModelRegistry.promote()` raises `RegistryError` if asked to promote any model marked `usable=false`, `validated=false`, or with status in `{"failed_evaluation", "rejected", "deprecated"}`.
- Querying `?engine=asl_cnn` triggers an explicit warning (`modelWarning`) and `usable: false` in the API response and frontend studio banner.

---

## 4. Optional Local Training: `landmark_ml`

Operators who enable local dataset collection (`SIGNARY_ENABLE_DATA_CAPTURE=true`) can capture consent-granted samples per label (`subject_id`, `session_id`) and run [`backend/training/train_landmark.py`](../backend/training/train_landmark.py) via `POST /api/v1/dataset/{dataset_id}/train`. Candidate scikit-learn pipelines (`extra_trees`, `random_forest`, `rbf_svm`) are split by subject/session groups ([`backend/training/split_dataset.py`](../backend/training/split_dataset.py)) and only registered as validated when `test_macro_f1 >= min_test_f1` (default `0.70`).
