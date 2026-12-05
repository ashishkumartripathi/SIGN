# Signary Mission 07 — Participant Enrollment & Consent Protocol

This protocol extends Mission 06's `ConsentLedger` (`backend/app/dataset/consent.py`) to support structured human dataset collection while keeping **real participant collection disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false`)**.

---

## 1. Pseudonymous Enrollment (`participants.jsonl`)

- **No Automatic Enrollment:** Calling `POST /api/v1/dataset/sessions`, `POST /api/v1/dataset/temporal/samples`, or `POST /api/v1/dataset/consent/grant` fails with `403 participant_not_enrolled` unless the participant was explicitly enrolled first via `POST /api/v1/dataset/participants`.
- **No PII Collection:** `ParticipantEnrollRequest` uses `ConfigDict(extra="forbid")` and accepts only `participant_id` (`^[a-zA-Z0-9_-]{1,64}$`), `preferred_hand` (`unknown|right|left|ambidextrous`), `signer_proficiency`, `language_experience`, and `protocol_version`. Real names, emails (`@`), spaces, and identity documents are rejected.
- **Separated Storage:** Enrollment metadata lives exclusively in `SIGNARY_DATA_DIR/consent/participants.jsonl`, separate from `temporal/samples/`, `temporal/sequences/`, and `temporal/versions/`.

---

## 2. Purpose-Specific Versioned Consent

Supported `ALLOWED_PURPOSES`:
1. `landmark_training` — static landmark dataset training
2. `gesture_evaluation` — benchmark evaluation
3. `temporal_training` — temporal dynamic sign sequence training
4. `research_sharing` — de-identified research / external collaboration sharing (future-gated)

### Strict Purpose Isolation Rules
- Consent granted for one purpose (`landmark_training`) **never** authorizes sessions or samples for another purpose (`temporal_training` or `research_sharing`). Attempting to do so fails with **`403 consent_purpose_not_granted`**.
- Every grant records `consent_id`, `consent_version`, `dataset_id` scope (`"*"` or explicit dataset ID), and UTC `recorded_at`.
- Every recording session and temporal sample embeds `consent_id`, `consent_purpose`, and `consent_version` for end-to-end provenance traceability.

---

## 3. Withdrawal, Re-Consent, and Participant Deletion

- **Global or Purpose-Scoped Withdrawal (`POST /api/v1/dataset/consent/withdraw`):**
  - Records a `withdraw` ledger event immediately blocking future session creation and sample ingestion (`403 consent_withdrawn`).
  - With `delete_existing_data=true` (default), atomically deletes both static samples/images (`DatasetStore.delete_subject_data`) and temporal sample metadata + sequence JSON payloads + sessions (`HumanTemporalDatasetStore.delete_participant_data`).
  - Passing `delete_participant_profile=true` (or `DELETE /api/v1/dataset/subjects/{subject_id}?delete_profile=true`) removes the participant's enrollment record from `participants.jsonl`.
- **Explicit Re-Consent Only:** A withdrawn participant cannot re-enter data collection unless an explicit grant passes `allow_reconsent=true`.
- **Retention Synergy:** `POST /api/v1/dataset/retention/purge` cleans expired records in both static and temporal dataset stores according to `SIGNARY_DATASET_RETENTION_DAYS`.
- **Honest Deletion Limitation:** Active deletion erases primary sample files, derived landmark vectors, sequences, and enrollment rows, and invalidates existing released dataset version manifests referencing deleted/withdrawn samples. However, it **cannot** automatically purge weights inside already-trained models or offline/external backups.
