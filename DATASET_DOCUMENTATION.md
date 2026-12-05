# Dataset Documentation — SignScribe

## 1. Upstream Dataset Provenance & Audit Findings

The legacy model `backend/models/legacy_asl_cnn/sign_language_model.h5` and `labels.json` originate from `314Harsh/Sign-Language-Translator`:
- **Classes (`30`)**: `A`, `A_aug`, `B`–`Z`, `del`, `nothing`, `space`.
- **Identified Provenance Gaps**:
  - The upstream repository did not publish the raw training images, source dataset citation/license, subject count, or train/validation/test split manifest.
  - Class `"1"` (`"A_aug"`) indicates augmented images for `"A"` were mistakenly stored as a standalone class directory during upstream training.
  - Upstream `train.py` passed `test_dir` directly as `validation_data` and enabled `horizontal_flip=True` on handedness-sensitive signs.
- **Mitigation in SignScribe**:
  - Runtime wrapper `LegacyASLClassifier` merges `A_aug` probability cleanly into `A` and treats `nothing` as a non-gesture rejection signal.
  - `backend/training/split_dataset.py` excludes `*_aug` directories, validates image integrity, and supports leakage-resistant `GroupShuffleSplit` across `subject_id::session_id`.

---

## 2. Controlled Local Dataset Collection (`DatasetStore`)

Samples captured through `/dataset` (`POST /api/v1/dataset/samples`) follow strict rules:

1. **Explicit Consent**: Capture fails (`403 consent_required`) unless `consent_granted: true`.
2. **Hand & Border Validation**: Every frame must pass MediaPipe `HandLandmarker` extraction with non-collapsed landmarks and `edge_clipped == false`.
3. **Duplicate Prevention**:
   - Exact image duplicates rejected via SHA-256 hash (`409 duplicate_image`).
   - Near-identical canonical poses for the same label (mean normalized L2 landmark distance `< 0.025`) rejected (`409 near_duplicate_pose`).
4. **Storage Layout** (gitignored locally under `backend/data/raw/<dataset_id>/`):
   - `<label>/<sample_id>.png`
   - `manifest.jsonl`: records `sample_id`, `label`, `subject_id`, `session_id`, `handedness`, `image_sha256`, `feature_vector` (79 floats), and `created_at`.

---

## 3. Splitting Policy

`backend/training/split_dataset.py` enforces `70% train / 15% validation / 15% test`:
- When `>= 3` unique `(subject_id, session_id)` groups exist, `GroupShuffleSplit` guarantees no subject/session crosses between train, validation, and test splits.
- When fewer groups exist (e.g., single-user quick tests), the splitter falls back to `StratifiedShuffleSplit` and explicitly logs `"stratified_sample_fallback_single_group"` in the model metadata so evaluation limitations remain transparent.
