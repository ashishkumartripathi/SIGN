# Signary Mission 07 — Dataset Quality Rules & Participant-Independent Splitting

---

## 1. Configurable Technical Quality Validation (`backend/app/dataset/quality.py`)

Before persisting any sequence into `HumanTemporalDatasetStore`, `validate_temporal_sample` runs `QualityConfig` checks (`min_frames=8`, `max_frames=300`, `min_duration_ms=200.0`, `max_duration_ms=15000.0`, `max_gap_ms=900.0`, `min_valid_hand_fraction=0.60`, `min_two_hand_fraction=0.40`):

| Check Code | Outcome Bucket | Condition / Purpose |
|---|---|---|
| `empty_sequence` | `rejected` | `len(frames) == 0` |
| `insufficient_frames` / `excessive_frames` | `rejected` | Outside `[min_frames, max_frames]` |
| `non_monotonic_timestamps` | `rejected` | Negative, malformed, duplicate, or decreasing timestamps |
| `duration_too_short` / `duration_too_long` | `rejected` | Sequence span outside `[min_duration_ms, max_duration_ms]` |
| `excessive_frame_gap` | `rejected` | Any consecutive frame delta `> max_gap_ms` |
| `invalid_landmark_dimensions` | `rejected` | Hand landmarks not an exact `(21, 3)` structure |
| `non_finite_coordinates` | `rejected` | `NaN` or `Inf` coordinates in landmarks or timestamps |
| `no_hand_landmarks` | `rejected` | Zero frames contain valid hand landmarks |
| `duplicate_sample_id` / `duplicate_sequence_hash` | `rejected` | Prevents ID collision and identical re-submissions |
| `invalid_vocabulary_reference` / `invalid_sign_language` | `rejected` | Unknown sign target or ambiguous ASL/ISL label |
| `missing_consent_reference` / `invalid_participant_session` | `rejected` | Broken consent or participant/session linkage |
| `excessive_no_hand_dropout` | `needs_review` | Valid hand fraction `< min_valid_hand_fraction` |
| `incomplete_two_hand_sequence` | `needs_review` | Two-hand candidate missing second hand `< min_two_hand_fraction` |

- Sequences classified as `rejected` fail fast (`HTTP 422`) and are counted in session `quality_summary.rejected` without saving malformed frames.
- Multi-hand and no-hand intervals (`hands: []`) in valid frames are preserved verbatim without silent truncation.

---

## 2. Participant-Independent Splitting (`backend/app/dataset/splitting.py`, `backend/training/split_dataset.py`)

`split_participant_dataset(...)` partitions verified samples strictly by `participant_id`:

- **Zero Random Sample Fallback:** Sample-level and intra-participant session-level random splitting are strictly forbidden.
- **Minimum Participant Gate:** For a 3-way `train / val / test` split, at least **3 distinct participants** are required (minimum `1` train, `1` val, `1` test). When participant count is insufficient, `split_participant_dataset` raises `InsufficientParticipantsError` (`422 insufficient_participants`) or returns explicit diagnostics with **`test_split_created: false`** — it never manufactures an unsafe test split.
- **Determinism:** Given identical sample IDs and `seed`, participant shuffle and allocations are 100% reproducible.
- **Leakage Assertions:**
  - Asserts `participants[train]`, `participants[val]`, and `participants[test]` are strictly pairwise disjoint.
  - Asserts `sequence_sha256` sets across splits have zero overlap (`sequence_hash_overlap: false`).
- **Diagnostics & Small-N Warnings:**
  - Outputs per-split participant counts, sample counts, and per-class distributions.
  - Emits `missing_class_warnings` when any gesture class has zero samples in a split.
  - Emits explicit `statistical_limitations` when participant count `< 10` or sample count `< 30` noting high metric variance and signer-style bias.
