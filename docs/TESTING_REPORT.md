# TESTING REPORT

Generated from actual executions. Commands are reproducible.

Environment: Windows 11, Python 3.12.2, Node 22.23.2, npm 10.9.8,
`.venv` with TensorFlow 2.22.0, MediaPipe 1.3.0, FastAPI 0.165.1, NumPy 2.0.2,
pytest 9.2.0.

---

## 1. Summary

| Area | Result |
|---|---|
| Backend unit + integration tests | **67 passed, 0 failed** |
| Frontend type check (`tsc --noEmit`) | **pass** |
| Frontend unit tests (Vitest) | **12 passed** |
| Frontend production build | **pass** (420 modules, three.js isolated in a lazy chunk) |
| NumPy ↔ Keras numerical equivalence | **pass** (max deviation < 1e-3) |
| Model accuracy (external corpus) | **FAIL — 3.85%, at chance** |
| End-to-end browser flows | **NOT VERIFIED** (see §6) |

**The software works. The model does not.** These are separate findings and are
reported separately.

---

## 2. Backend tests

```
cd backend
..\.venv\Scripts\python.exe -m pytest -q
...................................................................  [100%]
67 passed
```

Coverage by file:

| File | Tests | Covers |
|---|---:|---|
| `test_api.py` | 19 | health, vocabulary scope, model info, multipart upload, JSON base64, data-URI frames, missing field (400), wrong content type (400), oversized multipart (413), declared oversize (413), frame validation (422), unknown field (422), threshold bounds (422), request-id echo and sanitisation, 404/405 envelopes, internal-error non-leakage |
| `test_rejection.py` | 12 | duplicate-class summation, ranking, no-hand short-circuit, confident accept, flat distribution → unknown, close runner-up → uncertain, margin gate, tiny hand, rest class, ambiguous rest, margin arithmetic |
| `test_vocabulary.py` | 10 | 29-gesture invariant, 26-class mapping, `_aug` folding, unmappable class raises, empty list raises, support flags, public payload provenance honesty, motion-letter flagging |
| `test_pipeline.py` | 13 | preprocessing contract, crop squareness/padding/clamping, no-hand skips the CNN entirely, confident detection, crop-not-frame invariant, payload fields, tiny-hand rejection |
| `test_imageops.py` | 9 | magic-byte sniffing, RGB decode, GIF refusal, corrupt PNG, pixel budget, base64 limits, data-URI, malformed base64 |
| `test_numpy_cnn.py` | 6 | artefact presence, head size, parameter count, distribution validity, rank validation, **equivalence with Keras**, argmax agreement |

### Notable verified behaviours

- **`no_hand` never invokes the classifier.** Asserted by call counting
  (`test_no_hand_skips_classification_entirely`). This is both a correctness property
  and the main compute saving.
- **The classifier receives a crop, not the frame.** Asserted by shape comparison
  (`test_classifier_receives_a_crop_not_the_whole_frame`).
- **Internal error text is never serialised.** `test_internal_error_is_not_leaked`
  injects `InferenceFailed(internal="secret/inner/path.py line 42")` and asserts the
  string is absent from the response body.
- **Unsafe request ids are replaced**, not echoed.

---

## 3. Frontend

```
cd frontend
npx tsc --noEmit -p tsconfig.app.json   ->  no output (pass)
npx vitest run                          ->  12 passed
npm run build                           ->  built in 12.42s
```

Build output (before the final chunking adjustment): `index` 52.58 kB,
`three` 713.81 kB in a **separate lazy chunk**, `motion` 117.30 kB, `RecognitionApp`
23.30 kB (route-split), CSS 33.75 kB. A visitor reading only the landing page never
downloads the recognition-app chunk.

Transcript tests (12) cover the stability window, streak reset on gesture change and
on hand exit, non-insertion for `uncertain`/`unknown`/`rest`, repeat suppression
inside the cooldown, deliberate repeat after cooldown, space de-duplication, deletion,
rest no-op, and undo/clear.

---

## 4. Model evaluation

```
cd backend
..\.venv\Scripts\python.exe -m training.evaluate --per-class 1 \
    --out ../docs/eval_smoke --skip-wide --skip-false-accept
```

26 images, one per letter, from `Marxulia/asl_sign_languages_alphabets_v03`.

| Metric | Value |
|---|---|
| Top-1 accuracy | **3.85%** (1/26) |
| Coverage (a letter was committed) | 69.2% (18/26) |
| Accuracy when answered | 5.56% |
| Status breakdown | recognized 18, uncertain 5, no_hand 3 |
| Rejection reasons | low_confidence 4, no_hand_detected 3, low_margin 1 |

Hand detection itself worked on every image where a hand was present; 3 images were
rejected as `no_hand`, 5 as `uncertain`. The failure is classification, not detection.

A six-variant × three-padding preprocessing sweep (18 configurations) produced a best
score of 2/26. The weights are degenerate. Full analysis: `AI_MODEL_CARD.md` §3.

**This is a release blocker.** The recognition product cannot ship a model that
performs at chance.

---

## 5. Latency — measured, and it is a blocker

Taken from the same 26-image run, `keras` inference backend, single image at a time
(~447 × 407 source, MediaPipe + 64×64 CNN):

| Metric | Value |
|---|---|
| p50 end-to-end | **1073.97 ms** |
| p95 end-to-end | **1483.67 ms** |

Cross-checked over HTTP in the live server: 1309.74 ms for a multipart upload,
1058.64 ms for a JSON data-URI frame. The two paths agree, so the figure is real and
not an artefact of the harness.

**Consequence: the 4 fps camera loop cannot be sustained.** The frontend requests a
frame every 250 ms, and `useRecognition` refuses to overlap requests, so the effective
rate degrades to roughly 1 fps and the stability window takes ~3 s instead of ~0.75 s.
The product still functions, but it is sluggish — and the client-side "frames
classified" counter will expose this immediately in a real session.

The likely causes, in order of suspicion:

1. `keras` backend per-call overhead on CPU (eager invocation, thread-pool spin-up).
2. MediaPipe graph initialisation cost on the first calls of a process.
3. No warm-up at startup — the pool is built but never exercised before the first
   user request.

Untested fixes, all cheap: force the `numpy` backend (`SIGNARY_INFERENCE_BACKEND=numpy`)
and compare; set `tf.config.threading` explicitly; run a warm-up inference per engine
during `RecognitionService.start()`.

This corrects an earlier statement in this report and in conversation that latency was
"not reported" and implied to be ~100 ms. It is ~1.07 s. The number is now the
measured one.

---

## 6. Not verified — stated plainly

1. **No browser was driven end-to-end.** Landing → `/app` → camera → recognition →
   transcript has not been exercised in a real browser with a real webcam. All the
   component logic is unit-tested and the API is integration-tested, but the composed
   flow is unverified.
2. **No real webcam capture was tested.** `useCamera` handles the permission, absence,
   in-use and insecure-context cases in code; the branches have not been triggered by
   a real device in this build.
3. **No lighting / background / orientation robustness sweep.** The corpus has natural
   variation, but no controlled experiment was run.
4. **3D fallback not visually inspected.** The WebGL feature check and the SVG fallback
   exist and type-check; neither has been rendered and reviewed.
5. **No cross-browser pass.** Target is Chromium; Firefox and Safari untested.
6. **Landmark classifier (Approach 2) not built or evaluated.**
   `training/train_landmarks.py` was not written. The audit's request to evaluate two
   approaches is therefore **unfulfilled** — and evaluating a landmark model would be
   pointless until there is a working image model to compare against.

I would rather list six unverified areas than claim six verified ones.

---

## 7. Defects found by testing during this build

| Defect | Found by | Fix |
|---|---|---|
| `decide()` returned a `Candidate` where a `Gesture` was declared | unit test | `gesture=top.gesture` |
| Control gestures were built with `kind="space"` / `"nothing"` | unit test | tuple order corrected to `control` / `rest` |
| PIL `DecompressionBombError` escaped the decode handler | unit test | caught explicitly, mapped to `ImageTooLarge` |
| Vocabulary module hard-coded a 30-class model | retraining design | mapping built per model entry at load |
| PowerShell `.Replace` injected literal `` `r`n `` into Python source twice | syntax check | repaired by hand; noted as a process hazard |

---

## 8. Reproducing

```powershell
# backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\python.exe -m pytest -q

# frontend
cd ..\frontend
npm install
npx tsc --noEmit -p tsconfig.app.json
npx vitest run
npm run build

# evaluation (network required; see AI_MODEL_CARD.md §3)
cd ..\backend
..\.venv\Scripts\python.exe -m training.evaluate --per-class 12
```
