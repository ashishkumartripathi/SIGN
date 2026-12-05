# Signary Mission 07 — Annotation, Sign-Language & Verification Protocol

Defined in `backend/app/dataset/quality.py` (`validate_annotation_transition`, `validate_vocabulary_reference`) and `backend/app/dataset/temporal_store.py` (`annotate_sample`).

---

## 1. Strict Separation of Prediction vs. Ground Truth

- Machine-generated predictions (`source="machine_prediction" | "model" | "auto" | "heuristic"`) are **forbidden** from transitioning any sample into `annotated`, `independently_verified`, or `accepted` (`403 machine_prediction_cannot_become_truth`).
- Every temporal sample starts in `unannotated` with `quality.linguistically_verified = False`.
- Technical validity (`quality.technically_valid = True`) **never** implies linguistic correctness (`quality.linguistically_verified`).

---

## 2. Annotation State Machine

```text
unannotated ──▶ pending_review ──▶ annotated ──▶ independently_verified ──▶ accepted
     │                │                │                    │
     └────────────────┴────────────────┴────────────────────┴──▶ rejected (requires rejection_reason)
```

### Enforced State & Role Invariants
- Illegal transitions (e.g. skipping `unannotated -> accepted`) return `409 invalid_annotation_transition`.
- Transitioning to `rejected` from any non-terminal state requires a non-empty `rejection_reason` (`400 missing_rejection_reason`).
- `annotated` requires a pseudonymous human `annotator_id`.
- `independently_verified` and `accepted` require a pseudonymous `verifier_id` **strictly distinct** from `annotator_id` (`403 self_verification_forbidden`).
- Reaching `accepted` sets `quality.linguistically_verified = True` and locks the annotation state.

---

## 3. Annotation Metadata Schema

Every sample's `annotation` block supports:
- `target_sign_id`, `sign_language`, `language_variety`
- `dominant_hand` (`left|right|both|none`)
- `handedness_mode` (`single_hand|two_hand|either`)
- `movement_required` (`bool`)
- `orientation_required` (`bool`)
- `facial_body_context_required` (`bool`)
- `start_frame`, `end_frame` (validated strictly against `[0, frame_count - 1]`)
- `annotator_id`, `verifier_id`, `verification_status`
- `annotation_protocol_version` (default `"1.0.0"`)
- `rejection_reason` & full timestamped `history[]`

---

## 4. Honest Vocabulary & Sign-Language Separation Rules

- **Explicit Sign-Language Tag Required:** Every session, sample, and vocabulary lookup explicitly specifies `sign_language` (`ASL`, `ISL`, `BSL`, `AUSLAN`, `LSF`, `OTHER`). Conflated tags (e.g., `"ASL_AND_ISL"`) are rejected (`422 invalid_sign_language`).
- **ASL and ISL Are Never Equated:** Signari does not map ASL lexical items onto ISL signs implicitly; distinct regional varieties are tracked via `language_variety` (`en-US`, `en-IN`, etc.).
- **19-Sign Reference Vocabulary Status:** All samples mapped to `vocabulary_id="signary_19_ref"` retain `provenance.vocabulary_validated = False` — Signary explicitly treats the 19-sign reference list as candidate engineering targets requiring qualified signer review before claiming linguistic validation.
