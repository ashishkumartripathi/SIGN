# Signary Mission 07 — Human Dataset Infrastructure Final Report

**Branch:** `feature/mission-07-human-dataset-infrastructure`  
**Baseline:** Branched cleanly from verified Mission 06 commit `8290098afbf459cb827c7d784d274d3af055b2ee` into `signary-mission-07-wt`.  
**Collection Posture:** Real participant data capture remains **disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false`)**.

---

## 1. Architecture Diagram

```text
+-------------------------------------------------------------------------+
| Operator Auth Boundary (require_operator_access -> 403 when disabled)   |
| - SIGNARY_ENABLE_DATA_CAPTURE=false blocks all write/admin routes       |
| - Constant-time Bearer token (hmac.compare_digest) + proxy header guard |
+-------------------------------------------------------------------------+
      |
      +--> ConsentLedger & Enrollment (consent/participants.jsonl + consent_records.jsonl)
      |      * Explicit pseudonymous enrollment only (no PII, no auto-enroll)
      |      * Purpose isolation: landmark_training | gesture_evaluation |
      |                           temporal_training | research_sharing
      |
      +--> HumanTemporalDatasetStore (temporal/)
      |      * RecordingSession -> TemporalSignSample -> Ordered Sequence JSON
      |      * Preserves Left + Right hands, palm_normal, empty no-hand frames
      |      * Quality checks: dimensions (21x3), finite coords, monotonic ts,
      |                        frame gaps, duplicates, explicit ASL vs ISL
      |      * Annotation state machine (unannotated -> pending_review ->
      |        annotated -> independently_verified -> accepted | rejected)
      |
      +--> Participant-Independent Splitting & Dataset Versioning
      |      * split_participant_dataset: strict participant grouping, refuses
      |        small-N test splits (no sample-level fallback), hash-overlap check
      |      * DatasetVersionManager: immutable SHA-256 manifests; blocks distribution
      |        (409 version_invalidated) upon deletion or consent withdrawal
      |
      +--> Mission 08 Evaluation Readiness (evaluation_prep.py)
             * Outputs verified ground-truth items & condition slices without
               training models or fabricating metrics
```

---

## 2. Data Model & API Summary
- **Separated Identity & Samples:** Participant profiles (`consent/participants.jsonl`), consent ledger (`consent/consent_records.jsonl`), sessions (`temporal/sessions/*.jsonl`), sample metadata (`temporal/samples/*.jsonl`), sequence coordinates (`temporal/sequences/<ds>/<id>.json`), and immutable version manifests (`temporal/versions/<ds>/<ver>.json`).
- **New/Extended Modules:** `consent.py`, `quality.py`, `temporal_store.py`, `splitting.py`, `versioning.py`, `evaluation_prep.py`, `training/split_dataset.py`, `services.py`, `dataset_routes.py`.
- **New Endpoints:** `/dataset/participants*`, `/dataset/consent/grant`, `/dataset/sessions*`, `/dataset/temporal/samples`, `/dataset/temporal/{ds}/samples/{id}*`, `/dataset/temporal/{ds}/split`, `/dataset/temporal/{ds}/versions*`, `/dataset/temporal/{ds}/evaluation-ready`; existing `/dataset/consent/withdraw`, `DELETE /dataset/subjects/{id}`, and `POST /dataset/retention/purge` now purge both static and temporal stores cleanly.

---

## 3. Consent, Annotation, Quality, Splitting & Versioning Guarantees
- **Consent:** Explicit enrollment required; granting `landmark_training` rejects `temporal_training` (`403 consent_purpose_not_granted`); withdrawal blocks subsequent capture (`403 consent_withdrawn`) and deletes samples/sequences.
- **Annotation Lifecycle:** Enforces `unannotated -> pending_review -> annotated -> independently_verified -> accepted` (or `rejected` with mandatory reason). Blocks machine predictions (`403 machine_prediction_cannot_become_truth`) and self-verification (`403 self_verification_forbidden`). Neither ASL nor ISL are equated; `signary_19_ref` stays marked `vocabulary_validated=False`.
- **Quality:** Distinguishes `accepted`, `rejected` (`HTTP 422`), and `needs_review`; never conflates `technically_valid` with `linguistically_verified`.
- **Splitting & Leakage Prevention:** Groups strictly by `participant_id`, refuses `test` splits when `< 3` participants exist for 3-way partitioning (`InsufficientParticipantsError`), verifies zero participant overlap and zero `sequence_sha256` overlap, and reports missing classes & small-N statistical caveats.
- **Versioning:** Immutable manifests with `content_sha256` & `manifest_sha256`; automatically invalidates distribution (`409 version_invalidated`) if any sample is deleted or its participant withdraws consent.

---

## 4. Verification Results
- **Backend (`pytest -v`):** **`118 passed, 0 failed`** (includes 5 new suites in `tests/test_human_dataset_infrastructure.py` using synthetic non-biometric fixtures in isolated `tmp_path` storage + all 113 Mission 01–06 tests).
- **Frontend:** Zero frontend files modified in Mission 07.
- **Privacy Limitations & Future Collection Prerequisites:**
  - Deletion & version invalidation do not retroactively unlearn weights in pre-existing trained models or erase external backups; host-level disk encryption (BitLocker/LUKS), TLS 1.2+ proxy termination, `SIGNARY_OPERATOR_TOKEN`, IRB/participant ethics approval, qualified Deaf/fluent signer annotation staffing, and explicit owner authorization are required before enabling `SIGNARY_ENABLE_DATA_CAPTURE=true` for real human participants.

---

## 5. Deliverables
1. [MISSION_07_DATASET_ARCHITECTURE.md](./MISSION_07_DATASET_ARCHITECTURE.md)
2. [MISSION_07_PARTICIPANT_AND_CONSENT_PROTOCOL.md](./MISSION_07_PARTICIPANT_AND_CONSENT_PROTOCOL.md)
3. [MISSION_07_ANNOTATION_PROTOCOL.md](./MISSION_07_ANNOTATION_PROTOCOL.md)
4. [MISSION_07_DATASET_QUALITY_AND_SPLITTING.md](./MISSION_07_DATASET_QUALITY_AND_SPLITTING.md)
5. [MISSION_07_DATASET_VERSIONING.md](./MISSION_07_DATASET_VERSIONING.md)
6. [MISSION_07_FINAL_REPORT.md](./MISSION_07_FINAL_REPORT.md)
