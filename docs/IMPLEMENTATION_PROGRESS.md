# IMPLEMENTATION PROGRESS

Living status ledger. Updated whenever work lands on this repository.

- **Baseline:** `77031ac` on `main`
- **Review branch:** `feature/engineering-review`
- **Last update:** 2026-12-05

Every entry names its state in one of five buckets. A capability is only "Tested" if a
command in this repository exercises it and passes.

---

## State summary

| Bucket | Count |
|---|---|
| Implemented and tested | 12 |
| Implemented, partially verified | 5 |
| Implemented, not verified | 4 |
| Not implemented | 7 |
| Blocked | 3 |

---

## 1. Implemented and tested

| # | Capability | Evidence |
|---|---|---|
| 1 | App factory, blueprints, JSON error envelope | `test_api.py` |
| 2 | `/health`, `/gestures`, `/model/info` contracts | `test_health_gestures_and_model_info` |
| 3 | Image validation: size, format, dimensions, GIF refusal | `test_vision.py` (3 tests) |
| 4 | Landmark validation: NaN, collapsed hand | `test_landmark_validation_rejects_nan_and_collapsed` |
| 5 | `landmark_core` recognises all 12 gestures | `test_landmark_core_recognizes_all_12_vocabulary_gestures` |
| 6 | `landmark_core` invariance: scale, rotation, left hand | `test_landmark_core_invariance_scale_rotation_and_left_hand` |
| 7 | `landmark_core` rejects ambiguous poses | `test_landmark_core_rejects_unsupported_ambiguous_pose` |
| 8 | CNN wrapper loads and gates uncertainty | `test_legacy_cnn_loads_and_gates_uncertainty` |
| 9 | Consent gate, traversal guard, duplicate + near-duplicate rejection | `test_dataset_consent_traversal_and_duplicate_checks` |
| 10 | Group-aware split prevents subject/session leakage | `test_group_split_prevents_subject_session_leakage` |
| 11 | Train → evaluate → register → promote → rollback | `test_landmark_training_evaluation_registry_promotion_and_rollback` |
| 12 | **New:** error redaction, mode whitelist, F1 gate bounds, label allowlist, dataset erasure, artifact digest enforcement | `test_hardening.py` (24 cases) |

Full run after this review:

```
$ python -m pytest -q            # from the repository root
49 passed in 36.36s
```

Baseline before this review:

```
$ python -m pytest -q
25 passed in 59.14s
```

## 2. Implemented, partially verified

| # | Capability | What is missing |
|---|---|---|
| 13 | `landmark_core` handshape classification | Proven on synthetic landmarks and on 5 real images (4/5 groupings defensible). Not measured at scale; one false positive at 0.971 confidence. |
| 14 | Dataset capture workflow | Consent, validation and duplicates are tested; per-sample erasure is not implemented. |
| 15 | Model registry | Versioning, gating and rollback tested; digest enforcement is new and covers `landmark_ml` only. |
| 16 | `landmark_ml` training path | Exercised end-to-end in tests with a synthetic dataset; never trained on real captures. |
| 17 | SPA hosting | Flask serves `frontend/dist` with an SPA fallback; not exercised because `node_modules` is absent so the build was not produced in this review. |

## 3. Implemented, not verified

| # | Capability | Why unverified |
|---|---|---|
| 18 | Camera loop in `/app` | No browser run, no webcam in this review. |
| 19 | Image upload UI | Same. |
| 20 | Transcript construction | No frontend tests exist. |
| 21 | 3D landing scene | Never rendered or visually inspected. |

## 4. Not implemented

| # | Gap |
|---|---|
| 22 | `rest` state (design gap — see roadmap P1.3) |
| 23 | Per-sample erasure |
| 24 | Frontend test suite |
| 25 | Pinned backend dependencies |
| 26 | Root `pytest.ini` (tests only run from repo root; undocumented at baseline) |
| 27 | Startup warm-up (first inference ~18 s) |
| 28 | Threshold calibration on validation data |

## 5. Blocked

| # | Item | Blocker |
|---|---|---|
| 29 | Replacing the CNN | No licensed corpus with declared provenance. Current weights are at chance. |
| 30 | Real-image evaluation of `landmark_core` | Needs a labelled 12-gesture set with multiple subjects. |
| 31 | Commercial distribution of any retrained weights | Dataset licensing unresolved. |

---

## 6. Model status (summary)

| Mode | State | Note |
|---|---|---|
| `landmark_core` | Default, functioning, unvalidated at scale | 155–184 ms steady state |
| `landmark_ml` | Inactive, no artifact | Digest now enforced before unpickling |
| `asl_cnn` | **Fails** — 0/5 on real images, confidence up to 1.000 | Must not be presented as a letter recogniser |

## 7. Safety and privacy status

| Control | State |
|---|---|
| Consent before capture | Enforced (403 without it), tested |
| Path traversal on dataset ids | Blocked at store and route level, tested |
| Upload limits, format allowlist, pixel bounds | Enforced, tested |
| Artifact integrity before unpickle | Enforced, tested |
| Path disclosure in error responses | Redacted, tested |
| Erasure of captured data | Dataset-level added; sample-level missing |
| Authentication on mutating endpoints | **Absent** — localhost binding is the only control |
| Secrets in VCS | None found; `.env` ignored |

## 8. Documentation status

| File | State |
|---|---|
| Root-level docs (`ARCHITECTURE.md`, `AI_MODEL_CARD.md`, …) | Present from baseline; **not yet reconciled** with these findings |
| `docs/COMPARATIVE_ENGINEERING_ASSESSMENT.md` | New |
| `docs/MODEL_VALIDATION_REPORT.md` | New |
| `docs/TECHNICAL_IMPROVEMENT_ROADMAP.md` | New |
| `docs/IMPLEMENTATION_PROGRESS.md` | New (this file) |

The root-level documents were left in place rather than moved, so existing links and
references keep working. They describe a system whose CNN is assumed usable; that
assumption is now contradicted by measurement, and reconciling them is the first
documentation task of the next milestone.
