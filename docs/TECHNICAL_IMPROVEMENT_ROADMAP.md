# TECHNICAL IMPROVEMENT ROADMAP

Baseline `77031ac` · review branch `feature/engineering-review`

Ordered by risk, not by novelty. Items already done in this review are marked **DONE**
with the branch that carries them.

---

## P0 — Correctness and truthfulness (do first)

### P0.1 Stop presenting the CNN as a letter recogniser — **OPEN**
Measured 0/5 with confidence up to 1.000 (`MODEL_VALIDATION_REPORT.md` §2).
- Interim (cheap, safe): mark `asl_cnn` as *unvalidated* in `/api/v1/model/info`
  `health`, and in the UI mode selector. Do not delete the mode — the wrapper is good.
- Real fix: retrain per §P1.

### P0.2 Warm up the inference path at startup — **OPEN**
First call costs ~18 s. Run one synthetic frame per enabled mode inside `create_app`.
Measure: first-request latency before/after.

### P0.3 Calibrate the rejection thresholds — **OPEN**
Sweep confidence × margin on a labelled validation split; record the chosen operating
point in the registry entry. Highest value per unit effort, because it needs no
retraining. Concrete failure it must fix: `A → thumbs_up` at 0.971.

---

## P1 — Model quality

### P1.1 Evaluate `landmark_core` on real images — **OPEN**
Every existing test uses `make_hand_landmarks()`. Build a small labelled set of the 12
core gestures (>20 samples each, ≥3 subjects), run the engine, produce a confusion
matrix. This is the only way to know whether the default mode works.

### P1.2 Retrain the letter classifier — **OPEN**
Preconditions: a corpus with a declared licence; group-aware split; BatchNorm +
`GlobalAveragePooling` instead of `Flatten→Dense` (the current head is
translation-sensitive with 803 k parameters); **no horizontal flip** (it inverts
handedness and corrupts several letters); checkpoint on validation loss only; test set
touched once.
Acceptance: `MODEL_VALIDATION_REPORT.md` §8.

### P1.3 Add a `rest` state — **OPEN** (design gap, not a bug)
A resting hand and ASL `A`/`S`/`M` are all "fingers curled" and are currently
indistinguishable. Options: (a) register `nothing`/`rest` in the core vocabulary with a
deliberate all-curled + low-spread rule, (b) require a minimum confidence *and* an
open-palm prior, (c) accept the ambiguity and document it. Needs a product decision.

---

## P2 — Security and data protection

### P2.1 Authenticate state-changing endpoints — **OPEN**
`promote`, `rollback`, `train`, `delete` are unauthenticated. Localhost binding is the
only control. Before any LAN deployment: token auth or a reverse proxy with auth.

### P2.2 Move training off the request thread — **OPEN**
`POST /dataset/<id>/train` blocks a worker for the duration. Introduce a job record
(`queued|running|succeeded|failed`) and return `202` with a job id. This also makes
training observable, which it currently is not.

### P2.3 Per-sample erasure — **OPEN**
Dataset-level `DELETE` was added (D5). A sample-level delete
(`DELETE /dataset/<id>/samples/<sample_id>`) plus manifest rewrite is still missing, and
"erase one bad capture" is the common privacy request.

### P2.4 Verify the CNN artifact too — **OPEN**
D6 verifies `landmark_ml` before unpickling, where the risk is code execution. The Keras
`.h5` is loaded with `compile=False` and is a data format, so the same urgency does not
apply — but `verify_artifact` already exists and wiring it in is a two-line change.

---

## P3 — Test and build integrity

### P3.1 Frontend tests — **OPEN**
No test runner. Minimum worthwhile set: transcript/commit-debounce logic, API error
mapping, and a render smoke test per route. Extract the commit/stability logic into a
pure module first so it is testable without a camera.

### P3.2 Pin dependencies — **OPEN**
`requirements.txt` uses ranges. Generate a lock (`pip freeze` into
`requirements.lock.txt`) and keep the ranges as the human-facing constraint file.

### P3.3 Add pytest configuration — **OPEN**
`pytest` from `backend/` fails (`No module named 'backend'`). A root `pytest.ini` with
`testpaths = backend/tests` and `pythonpath = .` makes the command unambiguous.

### P3.4 Browser end-to-end — **OPEN**
Nothing has driven `/app` in a real browser with a real webcam. Until that exists, the
camera path is assumed, not verified.

---

## P4 — Data engineering

### P4.1 De-duplicate `split_image_directory` — **OPEN**
Random per-class permutation leaks adjacent frames. Replace with a contiguous-segment or
hash-grouped split, mirroring the landmark path.

### P4.2 Dataset manifests and traceability — **PARTIAL**
Capture writes a JSONL manifest with `sample_id`, `label`, `subject_id`, `session_id`,
`image_sha256`, `created_at` and the feature vector. Missing: a dataset-level manifest
(version, source, consent record, counts) and a direct
`dataset_version → model version` link that can be followed in both directions.

### P4.3 Balance reporting — **OPEN**
`get_dataset_summary` returns `class_counts` but nothing acts on it. Warn before
training when a class is under-represented or a single subject dominates.

---

## P5 — Product surface

### P5.1 Make `landmark_core` the honest headline — **OPEN**
The landing page leads with fingerspelling and the CNN. The measured truth is that the
CNN does not work and the geometric classifier does. Copy should lead with what is
verified.

### P5.2 Five-state legend in the app — **OPEN**
The engine emits `no_hand`, `recognized`, `uncertain`, `unsupported`. The UI should
explain each state in place; `rest` is absent entirely (see P1.3).

---

## Sequencing

```
P0.1 ─ P0.2 ─ P0.3 ─┐
                    ├─→ P1.2 (retrain) ─→ re-measure ─→ promote
P1.1 (real images) ─┘
P2.1 / P2.2 / P3.3  (independent, low risk)
P3.1 ─→ P3.4 (frontend confidence)
```

Do not start P1.2 before P1.1 completes: retraining against an unmeasured baseline
repeats the mistake that produced the current artifact.

## What this roadmap deliberately excludes

Temporal/motion recognition, grammatical translation, additional sign languages and
two-handed signs. Each would require a different input representation (sequence, not
frame) and none can be claimed from the current architecture.
