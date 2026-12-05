# Signary Mission 06 — Data Minimization, Consent, Retention & Deletion Policy

---

## 1. Runtime Data Minimization Rules

1. **Inference Path (`/api/v1/predict/frame`, `/api/v1/predict/image`):**
   - Frames and uploaded images are decoded, checked (`max_image_pixels=24_000_000`), processed in RAM by MediaPipe `HandDetector` + `landmark_core`/`landmark_ml`, and immediately released.
   - Zero raw frames, cropped images, or landmark vectors are written to `SIGNARY_DATA_DIR` or stdout logs.
   - Hand crops (`debugPreview`) are only serialized into HTTP responses when the caller explicitly passes `includePreview=true`.

2. **Temporal Sequence Buffer (`/api/v1/predict/sequence`):**
   - `SessionBufferStore` operates solely in RAM (`max_sessions=64`, `max_age_ms=2500.0`, `max_gap_ms=900.0`).
   - Old frames age out automatically after `2.5` seconds; sessions can be explicitly wiped mid-flow via `resetBuffer=true` or `DELETE /api/v1/predict/sequence/{session_id}`.

3. **Training & Registry Separation:**
   - `train_landmark_model()` reads `feature_vector` and `label` from `manifest.jsonl`, writing ONLY trained scikit-learn pipelines (`model.pkl`) and aggregate evaluation metrics (`manifest.json`). Raw PNGs, individual landmark feature rows, and `subject_id`s are never copied into `SIGNARY_MODEL_DIR`.

---

## 2. Purpose-Bound Consent & Revocation (`backend/app/dataset/consent.py`)

Whenever `SIGNARY_ENABLE_DATA_CAPTURE=true` and `POST /api/v1/dataset/samples` is called, `ConsentLedger` (`SIGNARY_DATA_DIR/consent/consent_records.jsonl`) enforces:

- **Explicit Opt-In:** `consent_granted` MUST be `true` (default `false` -> `403 consent_required`).
- **Purpose Binding:** `consent_purpose` must belong to the fixed allow-list:
  - `landmark_training` (default)
  - `gesture_evaluation`
  - `temporal_training`
  Invalid purposes fail with `400 invalid_consent_purpose`.
- **Consent Versioning:** `consent_version` must match `^[a-zA-Z0-9_.-]{1,64}$` (default `"1.0"`). Every saved sample stores `consent_id`, `consent_purpose`, and `consent_version` alongside the sample record in `manifest.jsonl`.
- **Withdrawal & Future-Collection Blocking:**
  - `POST /api/v1/dataset/consent/withdraw` records a `withdraw` event scoped to `subject_id` (and optionally `dataset_id`, else `"*"`) and by default (`delete_existing_data=true`) immediately invokes `delete_subject_data()`.
  - Once withdrawn, any subsequent capture for that participant raises **`403 consent_withdrawn`**, preventing future storage before touching disk.
  - Reactivation is denied unless the caller supplies an explicit new affirmative capture with `allow_reconsent=true`.
- **Status Inspection:** `GET /api/v1/dataset/consent/{subject_id}` returns `status` (`active`, `withdrawn`, or `unrecorded`), `active_purposes`, `withdrawn_at`, `withdrawal_reason`, and `event_count`.

---

## 3. Atomic Deletion Guarantees (`backend/app/dataset/store.py`)

Deletion removes **both** raw images **and** derived biometric-adjacent landmark vectors together under `DatasetStore._lock`:

| Operation | Endpoint | Scope Removed | Atomicity / Safety |
|---|---|---|---|
| **Single Sample Deletion** | `DELETE /api/v1/dataset/{dataset_id}/samples/{sample_id}` | Unlinks `<label>/<sample_id>.png` + removes matching entry (`feature_vector`, `image_sha256`, metadata) from `manifest.jsonl` | Path-confined `.resolve().is_relative_to(ds_dir)`; rewrites `manifest.jsonl` via `os.replace`. |
| **Participant Deletion** | `DELETE /api/v1/dataset/subjects/{subject_id}` (optional `?dataset_id=...`) | Unlinks all `.png` files for `subject_id` across target/all datasets + removes all matching `manifest.jsonl` rows | Ensures derived `79`-float landmark vectors never outlive deleted PNGs. |
| **Temporal Session Flush** | `DELETE /api/v1/predict/sequence/{session_id}` | Clears in-RAM landmarks buffered for `session_id` | Prevents stale buffered frames from persisting between users. |

**Retraining Caveat:** Deleting samples removes raw PNGs and derived `manifest.jsonl` vectors immediately, **but** previously trained `model.pkl` weights remain static until an operator retrains and promotes a new model version.

---

## 4. Retention Policy & Explicit Purge (`SIGNARY_DATASET_RETENTION_DAYS`)

- **Default Retention Window:** `Settings.dataset_retention_days = 30` (configurable via `SIGNARY_DATASET_RETENTION_DAYS`, minimum `1` day).
- **Non-Destructive Default:** Signary does **NOT** run silent background auto-deletion at startup or in background timers so operator datasets are never unexpectedly wiped without audit visibility.
- **Explicit Operator Purge:** `POST /api/v1/dataset/retention/purge` (accepting `retention_days`, optional `dataset_id`, and `dry_run: bool`):
  - `dry_run=true` reports exact `expired_samples` and `datasets_affected` for preview without modifying files.
  - `dry_run=false` deletes expired `.png` files (`created_at < now - retention_days`), rewrites `manifest.jsonl` atomically, and logs a `dataset_retention_purged` security audit event.

### Recommended Retention Schedule Summary

| Data Class | Retention Target | Deletion Mechanism |
|---|---|---|
| Live camera frames & uploaded inference images | **0 seconds** (request RAM only) | Automatic GC at end of HTTP request |
| Temporal sequence window buffers | **<= 2.5 seconds** idle (`max_age_ms=2500.0`) | TTL eviction, `resetBuffer`, or `DELETE /predict/sequence/{id}` |
| Consented dataset PNGs & derived landmark `manifest.jsonl` | **30 days** default (`SIGNARY_DATASET_RETENTION_DAYS`) or until withdrawal | `POST /dataset/retention/purge`, `DELETE /dataset/...`, `consent/withdraw` |
| Security audit logs & consent ledger events | Operator-governed compliance window (metadata only; zero frames/vectors) | External SIEM/WORM archive rotation; no raw biometric payloads inside |
