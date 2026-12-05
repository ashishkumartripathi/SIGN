# COMPARATIVE ENGINEERING ASSESSMENT — SIGN

Scope: this repository only. The independently owned `SignSync` repository was not
cloned, fetched, pushed to, or modified. Where the brief supplied historical figures
from that system, they are used as a benchmark and marked as such.

Review date: 2026-12-05
Baseline commit: `77031ac` (`main`, "feat: initialize SignScribe flagship gesture
recognition baseline"), working tree clean, 61 tracked files.

### Provenance legend for every figure in this document set

| Tag | Meaning |
|---|---|
| **Measured here** | Produced by a command run against this repository during this review; the command and its output are quoted. |
| **Benchmark (supplied)** | A figure about the other system, supplied by the owner. Never re-measured, never treated as local evidence. |
| **Unverified** | A belief, recollection or inference that could not be checked here. Labelled as such and never used to support a conclusion. |

A conclusion is only drawn from *Measured here*. Where a benchmark is quoted it is for
context and is explicitly marked. No claim of cross-repository artifact identity is
made: the local artifact was hashed in this review, but the benchmark supplied no
digest and that repository is out of scope, so identity is **unconfirmed**
(`MODEL_VALIDATION_REPORT.md` §2).
Assessment branch: `feature/engineering-review`.

---

## 1. Verified current state

Everything in this section was confirmed by execution or by reading the file named.

| Item | Verified value |
|---|---|
| VCS | git, branch `main`, HEAD `77031ac`, clean tree |
| Remotes | `origin` → `ashishkumartripathy/SIGN` (only remote) |
| Backend framework | **Flask 3.x + flask-cors** — not FastAPI |
| Hand detection | MediaPipe **Tasks** `HandLandmarker`, `RunningMode.IMAGE`, 21 landmarks |
| Classifiers | 3 modes: `landmark_core` (geometric), `landmark_ml` (sklearn pickle), `asl_cnn` (Keras) |
| Default mode | `landmark_core` |
| Frontend | React 18, Vite 6, TypeScript 5.7, Tailwind **v4** (`@tailwindcss/vite`), three 0.169, react-router 7 |
| Routes | `/`, `/app`, `/dataset`, `*` → `/` |
| Tests | 25 cases in 3 files at baseline; **49 after this review** |
| Test command | `python -m pytest -q` **from the repository root** (imports are `backend.app.*`) |
| Test result (baseline) | `25 passed in 59.14s` |
| Test result (after fixes) | `49 passed in 36.36s` |
| Model registry | `backend/models/registry.json`, 1 CNN entry, `landmark_ml` unregistered |
| CNN artifact | `sha256 271becca6c79222a7b4dea08e6bfe5f81a8f8895193cba65ced76abdbc571d5c` |

| Build | Result |
|---|---|
| Backend import / app factory | pass (exercised by every test) |
| `npm run build` | **not run** (frontend `node_modules` not installed in this review) |

### Note on the brief's description

The brief lists a "FastAPI backend". SIGN uses **Flask**. No FastAPI dependency or
import exists. This is not a defect — the Flask app has a proper factory, blueprint,
error handlers and security headers — but the documentation and the review basis
should be corrected.

---

## 2. Existing capabilities

| # | Capability | State |
|---|---|---|
| 1 | Premium landing page | Implemented (25.8 kB `LandingPage.tsx`, 3D `HandScene3D.tsx`) |
| 2 | Real-time recognition app | Implemented (`AppStudio.tsx`, 36.5 kB; camera → `POST /predict/frame`) |
| 3 | Image upload | Implemented (`POST /predict/image`, multipart) |
| 4 | Transcript / history | Implemented in `AppStudio` with stability handling |
| 5 | Dataset management | Implemented: consent-gated capture, manifest JSONL, duplicate + near-duplicate detection, summary |
| 6 | Dataset Studio UI | Implemented (18.4 kB) |
| 7 | Training infrastructure | Implemented: `train_cnn.py`, `train_landmark.py`, `split_dataset.py`, `evaluate.py` |
| 8 | Model registry | Implemented: versioning, SHA-256, validation gate, promote, rollback, history |
| 9 | Confidence + rejection | Implemented: confidence **and** margin gates on all three classifiers |
| 10 | Five-way state model | Implemented: `no_hand`, `recognized`, `uncertain`, `unsupported` — see §5 W7 re `rest` |
| 11 | Landmark feature engineering | Implemented (`landmark_features.py`, 9.6 kB, canonical orientation/scale normalisation) |
| 12 | Tests | 25 cases covering API, vision, dataset, splitting, training, promotion, rollback |

This is a genuinely broad implementation. It is **wider in product surface** than the
benchmark system described in the brief: SIGN has Dataset Studio, Application Studio,
a landmark-ML training path with promotion gates, and a 12-gesture geometric
classifier. The benchmark's demonstrated strengths were narrower but deeper on
verification (more tests, measured evaluation, numerical equivalence evidence).

---

## 3. Tested versus untested

### Tested (executes and passes)

- App factory, health, gestures, model-info contracts.
- `POST /predict/image` and `/predict/frame` on a no-hand blank image.
- Validation errors: missing image, oversize, corrupt, too small, GIF rejection.
- Landmark validation: NaN and collapsed-hand rejection.
- `landmark_core` recognises all 12 vocabulary gestures from synthetic landmarks.
- `landmark_core` invariance to scale, rotation and mirrored (left) hand.
- `landmark_core` rejection of an unsupported/ambiguous pose.
- Legacy CNN loads and its uncertainty gates fire.
- Dataset consent, path traversal, exact-duplicate and near-duplicate checks.
- Group split prevents subject/session leakage.
- Train → evaluate → register → promote → rollback, end to end.

### Untested

- **No evaluation of any classifier on real photographs.** Every landmark test uses
  `make_hand_landmarks()`, a synthetic builder. Geometry is proven; perception is not.
- No frontend tests. `package.json` has no test runner and no test files.
- No browser end-to-end run; no webcam run in this review.
- No latency assertions.
- No test that the registry's `sha256` is enforced (this review added them).
- No calibration of any threshold on validation data.

---

## 4. Architectural strengths

1. **The default path does not depend on the broken CNN.** `landmark_core` is a
   deterministic geometric classifier over normalised landmarks. It needs no dataset,
   no training and no artifact. For a product whose CNN is unusable, this is the
   single most important design decision in the repository.
2. **Rejection is designed in, not bolted on.** All three classifiers expose
   `confidence`, `margin`, `top_candidates` and a `rejection_reason`, and the engine
   maps them onto user-visible states. The benchmark system has this too; SIGN's
   version additionally fuses an anatomical match score with a calibrated softmax and
   an explicit OOD anchor.
3. **Group-aware splitting.** `split_feature_records` uses `GroupShuffleSplit` on
   `subject_id::session_id`, with a stratified fallback and an explicit
   `strategy` label in the output. This is stronger than a plain random split and
   prevents the classic leakage defect.
4. **Consent-gated capture with real validation.** Samples are only written when
   `consent_granted` is true, the hand must be detected, edge-clipped hands are
   rejected, exact duplicates are caught by SHA-256 and near-duplicates by canonical
   landmark distance.
5. **Registry with a validation gate.** `promote()` refuses any model whose
   `validated` flag is false, and rollback keeps history. Deployment cannot silently
   follow training.
6. **Clean API error envelope** and app-level handlers for 413/404/Exception, plus
   security headers (`nosniff`, `X-Frame-Options`, `Referrer-Policy`).
7. **Typed frontend API layer** with a single `ApiError` type and no ad-hoc parsing.
8. **No fabricated results anywhere in the UI.** A grep for `Math.random`, `simulate`,
   `mock`, `fake` and `dummy` across `pages/` and `lib/` returns only a React key
   generator and copy text. This is the defect the upstream reference project had, and
   SIGN is clean of it.

---

## 5. Technical weaknesses

**W1 — The CNN is unusable (release blocker).** Measured in this repository: 0/5
correct on real photographs, with confidences of 0.728–1.000. Details in
`docs/MODEL_VALIDATION_REPORT.md` §2.

**W2 — No real-image validation of `landmark_core`.** It is only tested against
synthetic landmark geometry. Its behaviour on real hands (lighting, occlusion, partial
views) is unmeasured.

**W3 — Thresholds are uncalibrated.** `landmark_min_confidence=0.62`,
`landmark_min_margin=0.14`, `cnn_min_confidence=0.60`, `cnn_min_margin=0.18` are
constants with no evidence of selection on validation data.

**W4 — Internal path disclosure.** `predict_image` / `predict_frame` returned
`str(exc)` to clients on `RuntimeError`; classifier load errors embed absolute paths.
**Fixed** — see §8 D1.

**W5 — Registry digest was recorded but never verified.** `sha256` was written at
registration and never read back. Because `landmark_ml` is loaded with `pickle.load`,
a substituted artifact would execute arbitrary code. **Fixed** — see §8 D6.

**W6 — Auto-promotion gate was client-settable to any value**, including `0.0`, which
would promote a model that failed validation. **Fixed** — see §8 D3.

**W7 — No `rest` state.** ASL has no dedicated rest class here; `landmark_core` maps
"all fingers curled" to `closed_fist`, which is also ASL letter **A/S/M**. A resting
hand and those letters are therefore indistinguishable by handshape alone. The
benchmark system models `rest` separately. This is a **design gap, not a bug**, and is
recorded for the roadmap rather than patched under time pressure.

**W8 — Capture accepted any label.** `add_sample` validated the label only against an
identifier regex, so `"banana"` was accepted, producing a dataset that trains a model
which can never be predicted. **Fixed** — see §8 D4.

**W9 — Captured personal data could not be erased.** No deletion path existed for
consent-withdrawn samples. **Partly fixed** — dataset-level erasure added (§8 D5);
per-sample erasure is a roadmap item.

**W10 — Training runs synchronously inside an HTTP request**
(`POST /dataset/<id>/train`). A long training call occupies a worker and can be used
to exhaust the server. Not fixed — needs a job queue, which is an architectural
change.

**W11 — No authentication on state-changing endpoints** (`promote`, `rollback`,
`train`, `delete`). Mitigated by binding to `127.0.0.1`; unacceptable if the service is
exposed. Not fixed.

**W12 — Frontend has zero automated tests**, and `npm run build` was not verifiable in
this review because `node_modules` is absent.

**W13 — Dependencies use ranges, not pins.** `Flask>=3.1.0,<4.0.0` etc. Two installs
months apart can differ. Partly mitigated by `package-lock.json` on the frontend only.

**W14 — `split_image_directory` splits each class by random permutation**, so
consecutive frames from one recording land on both sides. This is the leakage defect
the landmark path avoids; it applies only to image-directory datasets.

**W15 — No pytest configuration.** `pytest` from `backend/` fails with
`ModuleNotFoundError: No module named 'backend'`; it must be run from the repository
root. Undocumented at baseline.

---

## 6. Reusable components

| Component | Reuse assessment |
|---|---|
| `landmark_features.py` | Strong. Orientation/scale canonicalisation is the right abstraction and is model-independent. |
| `landmark_classifier.LandmarkCoreClassifier` | Strong, with W2 caveat. Deterministic, explainable, no artifact, fast. |
| `dataset/store.py` | Strong. Consent gate, duplicate detection and path safety are real. Needs erasure (now added) and per-sample delete. |
| `dataset/registry.py` | Strong. Versioning + gates are correct; digest enforcement now added. |
| `vision/image_io.py` | Strong. Sized/format/dimension validation with typed errors. |
| `vision/hand_detector.py` | Strong. Tasks API, multi-hand selection by bbox, ROI crop with padding. |
| `split_dataset.split_feature_records` | Strong. Group-aware with explicit strategy reporting. |
| `api/v1.py` | Good structure; now hardened. |
| `cnn_classifier.py` | **The wrapper is sound; the weights are not.** Keep the wrapper, replace the artifact. |
| `AppStudio.tsx` / `DatasetStudio.tsx` | Substantial UI to preserve, not rebuild. |

---

## 7. High-risk issues

| # | Risk | Severity | State |
|---|---|---|---|
| R1 | CNN mode returns confident wrong letters | **Critical** | Open; mode should be disabled or relabelled until replaced |
| R2 | `pickle.load` of an unverified artifact | **High** (RCE) | Fixed |
| R3 | Auto-promotion gate bypass | **High** (unsafe deploy) | Fixed |
| R4 | Internal path disclosure | Medium | Fixed |
| R5 | Captured hand photographs cannot all be erased | Medium | Partly fixed |
| R6 | Training endpoint as DoS vector | Medium | Open |
| R7 | Unauthenticated state-changing endpoints | Medium (localhost only) | Open |
| R8 | No real-image accuracy evidence for any mode | **High** (product claim) | Open |
| R9 | Model weights train on a corpus with no licence | **High** (legal) | Open |

---

## 8. Improvements implemented in this review

Branch `feature/engineering-review`, one commit per concern.

| ID | Defect | Change | Regression test |
|---|---|---|---|
| **D1** | 503 responses leaked absolute paths | `_public_runtime_message()` redacts drive/UNC/POSIX paths and bounds length; full detail still logged | `test_runtime_message_*` (3) |
| **D2** | `/gestures?mode=landmark_ml` returned 400 for a mode the predictor accepts | Whitelist now derives from `SUPPORTED_MODES` | `test_gestures_accepts_every_supported_mode` |
| **D3** | `min_test_f1` accepted `0.0`, disabling the promotion gate | Rejects non-numeric and out-of-range; floor `MIN_TEST_F1_FLOOR = 0.50` | 6 parametrised cases |
| **D4** | Capture accepted labels no model can predict | `ALLOWED_LABELS` = union of both vocabularies, enforced before any file write | `test_capture_rejects_label_outside_vocabulary` |
| **D5** | No way to erase consent-withdrawn data | `DELETE /api/v1/dataset/<id>` with matching `?confirm=<id>`, refuses traversal, reports file count | 4 tests |
| **D6** | Registry digest never enforced before unpickling | `ModelRegistry.verify_artifact()`; engine refuses to load a tampered `landmark_ml` artifact | 4 tests |

Not attempted, deliberately: W7 (`rest`), W10 (job queue), W11 (auth), W12 (frontend
tests), W13 (pinning), W14 (image split), R1 (model retraining). Each is either an
architectural change or blocked on data; doing them in this pass would have risked the
working baseline.

---

## 9. Evidence index

| Claim | Evidence |
|---|---|
| 25 → 49 tests pass | `python -m pytest -q` from repo root: `25 passed in 59.14s` at baseline, `49 passed in 36.36s` after |
| Tests must run from root | Running from `backend/` gives `ModuleNotFoundError: No module named 'backend'` (observed) |
| CNN is at chance | `docs/MODEL_VALIDATION_REPORT.md` §2, 5 real images, 0 correct |
| `landmark_core` is fast and coherent | Same table: 155–184 ms, anatomically plausible groupings |
| `landmark_core` is letter-agnostic | A→`thumbs_up`, M→`closed_fist`, B→`four_fingers`, L→`l_sign` |
| No fabricated UI results | grep for `Math.random|simulate|mock|fake|dummy` → only a React key + copy |
| Registry digest was decorative | `registry.py` wrote `compute_sha256` at registration; no read-back existed before D6 |
| Pickle RCE surface | `landmark_classifier.py` `_ensure_loaded` → `pickle.load(f)` |
| Group-aware split | `split_dataset.py` `GroupShuffleSplit` on `subject::session` |
| Flask, not FastAPI | `requirements.txt` line 1; `from flask import ...` in `api/v1.py` |
