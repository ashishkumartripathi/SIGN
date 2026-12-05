# Signary Mission 07 — Human Dataset Architecture

**Branch:** `feature/mission-07-human-dataset-infrastructure`  
**Status:** Infrastructure implemented & verified with synthetic non-biometric fixtures; **real participant capture remains disabled by default (`SIGNARY_ENABLE_DATA_CAPTURE=false`)**.

---

## 1. Existing Data Model Before Mission 07
- **Static Samples (Mission 03–06):** Stored flat under `SIGNARY_DATA_DIR/raw/<dataset_id>/<label>/<sample_id>.png` + `manifest.jsonl` (`79`-float canonical/feature vector, single dominant hand, no sequence timestamps).
- **Live Temporal Inference (Mission 05):** `TemporalFrameSample` (`timestamp_ms`, `frame_width`, `frame_height`, `hands` up to 2 `DetectedHand`s) buffered ephemerally in `SessionBufferStore` RAM and summarized into 30-dim `TemporalWindowFeatures`.
- **Consent & Audit (Mission 06):** `ConsentLedger` (`consent/consent_records.jsonl`) tracked per-subject grants/withdrawals (`landmark_training`, `gesture_evaluation`, `temporal_training`), and `SecurityAuditLog` (`audit/security_audit.jsonl`) recorded sanitized hash-chained events.

---

## 2. Versioned Temporal Dataset Hierarchy

Mission 07 extends this foundation cleanly without duplicating `ConsentLedger`, `SecurityAuditLog`, or Mission 05 `TemporalFrameSample` / `extract_landmark_features` / `extract_window_kinematics`:

```text
Participant (consent/participants.jsonl — pseudonymous profile only, zero PII)
  └── ConsentLedger (consent/consent_records.jsonl — versioned purpose grants/withdrawals)
       └── RecordingSession (temporal/sessions/<dataset_id>.jsonl)
            └── TemporalSignSample (temporal/samples/<dataset_id>.jsonl)
                 ├── Provenance, Vocabulary Ref, Consent Ref, Annotation Lifecycle, Quality Result
                 └── Sequence Payload (temporal/sequences/<dataset_id>/<sample_id>.json)
                      └── Ordered Frames[] (not truncated; preserves 0, 1, or 2 hands)
                           ├── timestamp_ms (monotonic, finite)
                           ├── frame_width, frame_height
                           └── hands[]: handedness, score, landmarks (21x3), palm_normal (3,)
```

### Physical Separation of Concerns
- **Identity / Profile Separation:** Real names, emails, and identity documents are never collected; pseudonymous `participant_id` profiles (`participants.jsonl`) live in `consent/`, physically separated from `temporal/samples/` and `temporal/sequences/`. Filesystem paths use `dataset_id` and `sample_id` only — never participant names or `participant_id` folders.
- **Immutability Boundary:** Released dataset snapshots (`temporal/versions/<dataset_id>/<version_id>.json`) reference `included_sample_ids`, SHA-256 integrity hashes, protocol versions, and split configurations without duplicating raw landmark payloads or PII.

---

## 3. Sample Record Schema (`HumanTemporalDatasetStore`)

Every persisted record in `temporal/samples/<dataset_id>.jsonl` stores:
- **Identifiers:** `sample_id`, `participant_id` (pseudonymous), `session_id`, `dataset_id`
- **Linguistic Target:** `vocabulary_id` (`signary_19_ref` | `core_12` | `custom`), `sign_id`, `sign_language` (explicit e.g. `ASL` vs `ISL`), `language_variety`
- **Temporal & Sequence Provenance:** `sequence_path`, `sequence_sha256`, `sequence_timestamps` (`frame_count`, `start_ms`, `end_ms`, `duration_ms`, `values_ms`)
- **Consent & Protocol Provenance:** `consent_id`, `consent_purpose`, `consent_version`, `capture_protocol_version`, `provenance` (`tool_version`, `vocabulary_validated: false`, `recording_metadata`, `created_at`)
- **Annotation & Quality:** full `annotation` lifecycle state object and `quality` result (`status`, `technically_valid`, `linguistically_verified`, `issues`, `metrics`, `kinematic_summary`).

---

## 4. Operator API Surface (`backend/app/dataset_routes.py`)

All routes enforce `Depends(require_operator_access)` (default `403 dataset_capture_disabled`):
- `POST /api/v1/dataset/participants`, `GET /api/v1/dataset/participants/{participant_id}`
- `POST /api/v1/dataset/consent/grant` (plus Mission 06 `POST /consent/withdraw`, `GET /consent/{subject_id}`)
- `POST /api/v1/dataset/sessions`, `POST /api/v1/dataset/sessions/{session_id}/complete`, `GET /api/v1/dataset/sessions/{session_id}`
- `POST /api/v1/dataset/temporal/samples`, `GET /api/v1/dataset/temporal/{dataset_id}/samples/{sample_id}`, `DELETE /api/v1/dataset/temporal/{dataset_id}/samples/{sample_id}`
- `POST /api/v1/dataset/temporal/{dataset_id}/samples/{sample_id}/annotate`
- `POST /api/v1/dataset/temporal/{dataset_id}/split`
- `POST /api/v1/dataset/temporal/{dataset_id}/versions`, `GET /api/v1/dataset/temporal/{dataset_id}/versions/{version_id}`
- `GET /api/v1/dataset/temporal/{dataset_id}/evaluation-ready`
