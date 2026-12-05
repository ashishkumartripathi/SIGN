# Signary — Dataset & Training Provenance

Last reconciled: **2026-12-05** against [`backend/app/dataset/store.py`](../backend/app/dataset/store.py), [`backend/training/`](../backend/training), and [`docs/eval_smoke/report.json`](eval_smoke/report.json).

---

## 1. Repository Dataset Policy

No large image datasets, raw user webcam captures, or third-party corpora are committed to Git (`backend/data/` is git-ignored in [`.gitignore`](../.gitignore)). Only trained artifacts' hashes, compact evaluation summaries (`docs/eval_smoke/report.json`), and tooling to collect, split, and train models live in the repository.

---

## 2. Active Default Engine (`landmark_core`) — Zero Training Set

`signary-landmark-core-v1` is **not** a statistical model trained on a dataset:
- It applies deterministic geometric equations over 21 MediaPipe hand landmarks ([`backend/app/vision/landmark_classifier.py`](../backend/app/vision/landmark_classifier.py)).
- Verified behavior is limited to synthetic perturbed poses in [`backend/tests/test_vision.py`](../backend/tests/test_vision.py) (`120/120` synthetic samples).
- No human-collected landmark corpus currently exists in the repository; collecting and labeling multi-signer samples is a prerequisite before publishing calibrated human-corpus metrics or shipping a trained `landmark_ml` baseline.

---

## 3. External Evaluation Corpus Used Against `signary-cnn-v1`

To audit the inherited Keras CNN weights (`signary-cnn-v1`), `backend/training/evaluate.py` evaluated a 26-image diagnostic smoke set (`1` sample per class `A`–`Z`) sourced from `Marxulia/asl_sign_languages_alphabets_v03`:
- **Provenance & Licensing Caveat**: Upstream Hugging Face / mirror distribution declares **no explicit license** (`not declared`), and its relationship to the original `314Harsh/Sign-Language-Translator` Kaggle-style training split is unknown. Consequently, it is used strictly for offline diagnostic verification and is not redistributed in this repository.
- **Measured Result**: `1/26` correct (`3.85%` top-1 accuracy; chance level) in [`docs/eval_smoke/report.json`](eval_smoke/report.json), triggering the permanent `failed_evaluation` / `usable: false` status on `signary-cnn-v1`.

---

## 4. Local Controlled Data-Collection Workflow (`DatasetStore` + `DatasetStudio`)

When an operator explicitly sets `SIGNARY_ENABLE_DATA_CAPTURE=true` (disabled by default):
- **Storage Layout**: Stored locally under `SIGNARY_DATA_DIR/datasets/<dataset_id>/` (default `backend/data/`) via [`backend/app/dataset/store.py`](../backend/app/dataset/store.py):
  - `samples/<label>/<sample_id>.jpg`
  - `manifest.jsonl` containing `sample_id`, `dataset_id`, `label`, `subject_id`, `session_id`, `handedness`, normalized 21 landmarks, derived geometric feature vector, SHA-256 image digest, consent flag (`consent_granted=true`), and UTC timestamp.
- **Ingestion Guardrails**:
  - Rejects capture if `consent_granted` is not `true` (`403 consent_required`).
  - Validates safe slug identifiers (`subject_id`, `session_id`, `label`, `dataset_id`) to prevent path traversal.
  - Requires MediaPipe hand detection with acceptable minimum hand size before saving.
  - Detects exact SHA-256 duplicates (`409 duplicate_image`) and near-identical normalized landmark poses (`409 near_duplicate_pose`) unless `allow_duplicates=true`.
- **Frontend UI**: Accessible at `/dataset` ([`frontend/src/pages/DatasetStudio.tsx`](../frontend/src/pages/DatasetStudio.tsx)), warning users when `SIGNARY_ENABLE_DATA_CAPTURE` is `false` and supporting optional operator bearer tokens in memory.

---

## 5. Leak-Free Splitting & Repaired Training Pipelines

- **Group-aware splitting ([`backend/training/split_dataset.py`](../backend/training/split_dataset.py))**:
  - Uses `sklearn.model_selection.GroupShuffleSplit` keyed on `subject_id:session_id` (for `DatasetStore` feature records) or directory/sequence groups (for image corpora), preventing near-identical consecutive webcam frames from leaking across `train`, `val`, and `test`.
- **Landmark ML Training ([`backend/training/train_landmark.py`](../backend/training/train_landmark.py))**:
  - Compares `extra_trees`, `random_forest`, and calibrated `rbf_svm` (`CalibratedClassifierCV`) on the `val` split, evaluates latency, accuracy, macro-F1, and OOD rejection on `test`, saves artifacts under `backend/models/`, and gates registration/promotion on `test_macro_f1 >= min_test_f1`.
- **Repaired Image CNN Training ([`backend/training/train_cnn.py`](../backend/training/train_cnn.py))**:
  - Replaces the flawed `legacy/train.py` script (which previously applied chiral-corrupting horizontal flips to handed ASL signs and evaluated on unsplit/leaked data) with explicit `train`/`val`/`test` splits and handedness-safe augmentations (`RandomRotation`, `RandomZoom`, `RandomContrast` — no horizontal flip).
