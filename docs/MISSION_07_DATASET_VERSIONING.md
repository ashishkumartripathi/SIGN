# Signary Mission 07 — Dataset Versioning, Provenance & Privacy Interaction

Implemented in `backend/app/dataset/versioning.py` (`DatasetVersionManager`) and exposed via `/api/v1/dataset/temporal/{dataset_id}/versions*`.

---

## 1. Immutable Version Manifests

Dataset versions are written once under `SIGNARY_DATA_DIR/temporal/versions/<dataset_id>/<version_id>.json` using exclusive creation (`open(..., "x")`). Reusing an existing `version_id` fails with **`409 version_already_exists`**; changes always produce a new `version_id` optionally linking `parent_version_id`.

### Manifest Contents (Zero Raw Personal Data)
Each version manifest records:
- `version_id`, `dataset_id`, `parent_version_id`, `created_at`, `tool_version`
- `included_sample_ids` & `sample_count` (sorted deterministically)
- Protocol & configuration pins:
  - `vocabulary_version` (`signary_19_ref_v1_unvalidated`)
  - `annotation_protocol_version` (`1.0.0`)
  - `consent_policy_version` (`2026-12-mission07-v1`)
  - `quality_check_version` (`1.0.0`)
- `split_config` (optional embedded participant-split sample-ID lists, participant/sample counts, leakage verification — never raw landmarks)
- `consent_provenance` (`sample_id -> {consent_id, consent_purpose, consent_version}`)
- `content_sha256`: SHA-256 of canonical `(sample_id, sequence_sha256, consent_id, consent_purpose, consent_version, annotation_status)` entries
- `manifest_sha256`: SHA-256 over the full manifest metadata payload

Raw images, 21-point landmarks, temporal sequences, and participant names are **never** stored inside version manifests.

---

## 2. Withdrawal & Deletion Distribution Gate

When calling `GET /api/v1/dataset/temporal/{dataset_id}/versions/{version_id}` or requesting Mission 08 evaluation readiness (`GET /evaluation-ready?version_id=...`), `get_version_and_validate()` performs a live provenance check:
1. Re-verifies `manifest_sha256` against the on-disk manifest.
2. Confirms every `sample_id` in `included_sample_ids` still exists in `temporal/samples/<dataset_id>.jsonl` (`missing_sample_ids`).
3. Re-checks `ConsentLedger.verify_active_purpose_consent` for every included sample (`withdrawn_sample_ids`).
4. Re-computes `content_sha256` over the active samples.

If **any** included sample was deleted (via participant deletion, sample deletion, or retention purge) or has withdrawn consent:
- `validation.distribution_allowed` becomes `False` (`status = "invalidated"`).
- Distribution endpoints (e.g., `/evaluation-ready?version_id=...`) refuse with **`409 version_invalidated`**.
- Operators must mint a new clean child version (excluding withdrawn/deleted samples) rather than distributing the invalidated release.

---

## 3. Documented Privacy Limitations
- Blocking a manifest blocks future Signary API evaluation/training runs against that version, but **does not retroactively delete** archival filesystem snapshots made externally or model weights previously trained before the withdrawal date. Retraining from a newly minted clean child version is required when participant withdrawals affect an already-trained checkpoint.
