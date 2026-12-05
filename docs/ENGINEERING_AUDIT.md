# ENGINEERING AUDIT — Legacy Repository Analysis

**Audited repository:** `https://github.com/314Harsh/Sign-Language-Translator`
**Audited commit:** `HEAD` of `main`, cloned 2026-12-05 (shallow clone, full working tree inspected)
**Licence of origin:** MIT, `Copyright (c) 2025 314Harsh`
**Auditor:** Signary engineering
**Scope:** every file in the repository, including the binary model artefact, its HDF5
architecture metadata, and the runtime behaviour of the frontend JavaScript.

---

## 1. Repository inventory

| File | Size | Role | Verdict |
|---|---:|---|---|
| `app.py` | 6.4 KB | Flask image-classification API | Refactor (logic reused) |
| `project.py` | 14.9 KB | Standalone OpenCV/MediaPipe desktop app | Landmark concepts reused, recognition logic rejected |
| `ML.py` | 1.1 KB | Dead Flask snippet | Not reusable (retained in `legacy/`) |
| `train.py` | 2.2 KB | CNN training script | Repaired and replaced |
| `split_data.py` | 1.6 KB | Dataset splitter | Replaced (leakage defect) |
| `frontend.html` | 37.5 KB | Single-file UI | Rejected (fabricated inference) |
| `labels.json` | 0.3 KB | 30-entry class map | Reused after correction |
| `sign_language_model.h5` | 8.1 MB | Keras CNN | Reused (validated) |
| `requirements.txt` | 0.1 KB | Unpinned dependency list | Replaced |
| `LICENSE` | 1.1 KB | MIT | Preserved |
| `README.md` | 4.8 KB | Documentation | Superseded; defect noted |

No tests, no CI, no packaging, no configuration layer, no logging, no model card,
no dataset provenance, and no evaluation artefacts existed.

---

## 2. Model artefact analysis (evidence, not assumption)

The `.h5` file was opened directly and its `model_config` read. Verbatim findings:

* `keras_version` **3.11.3**, `backend` **tensorflow**, format `.h5` (legacy Keras HDF5).
* `Sequential`, input `(None, 64, 64, 3)`, `float32`, channels-last.
* `Conv2D(32,3×3,relu,padding=valid)` → `MaxPool(2×2)` →
  `Conv2D(64,3×3)` → `MaxPool` → `Conv2D(128,3×3)` → `MaxPool` →
  `Flatten` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(30, softmax)`.
* Optimiser recorded: Adam, `lr=1e-3`, categorical cross-entropy.
* **No metric metadata is stored in the artefact.** There is no record of accuracy,
  dataset, split, training date, or class ordering other than `labels.json`.

**Consequence:** claims about this model's accuracy cannot be taken from the README,
because the README makes none and the artefact carries none. Accuracy had to be
measured. See `AI_MODEL_CARD.md` for the measured result and `TESTING_REPORT.md`
for the commands that produced it.

**Flatten arithmetic check.** With `padding="valid"` and 64×64 input the spatial
dims contract 64 → 31 → 15 → 7, so `Flatten` produces `7×7×128 = 6272` features into
`Dense(128)` — that is 802,944 parameters in a single layer. Combined with the
`Dense(30)` head this is why a 3-block CNN costs 8.1 MB. It also means the model has
no global pooling, so it is **not translation-invariant** and is highly sensitive to
where the hand sits inside the 64×64 frame. This is the root cause of the accuracy
problem documented in §5.1.

---

## 3. Reuse assessment (required deliverable)

| Component | Required action | Decision and justification |
|---|---|---|
| **CNN model** (`sign_language_model.h5`) | Inspect performance and compatibility; reuse if justified | **REUSED.** Loads and runs correctly under the pinned Keras 3 / TF runtime. Its *architecture* is acceptable; its *input framing assumption* is not. We keep the weights and fix the framing around it (§5.1). Replacing it would discard a real trained artefact without evidence that a replacement is better. |
| **Image prediction API** (`app.py`) | Refactor and retain useful functionality | **REFACTORED.** The preprocessing contract (`RGB` → resize to 64² → `/255.0` → channels-last, batch of 1) is preserved byte-for-byte in semantics. Everything around it (routing, validation, error handling, lifecycle, logging, CORS) was rebuilt in FastAPI. See §4.3 for why the framework changed. |
| **MediaPipe integration** (`project.py`) | Reuse and improve | **REUSED AND EXTENDED.** The legacy code used `mp.solutions.hands` for live landmarks but never used landmarks for classification and never connected to the web product. We reuse the detector and add: handedness capture, multi-hand selection by score, ROI extraction with padding, and a segmentation-mask-based background normaliser. |
| **Gesture recognition logic** (`project.py::recognize_gesture`) | Audit, validate, and correct | **REJECTED, NOT REUSED.** See §4.2 — it is non-deterministic, has an unreachable branch, divides by a near-zero quantity, and cannot survive hand rotation. It is retained verbatim in `legacy/` for provenance only. |
| **Training scripts** (`train.py`, `split_data.py`) | Repair and modernise | **REPAIRED.** Two blocking defects fixed (test-set model selection, destructive horizontal flip) plus stratification, grouping, seeding, early stopping, TFLite export, and model-metadata emission. See §4.4 and `backend/training/`. |
| **Dataset pipeline** | Verify and redesign where necessary | **REDESIGNED.** The original split leaked near-duplicate frames across train/test. Replaced with a group-aware, duplicate-aware, stratified split that writes a manifest with content hashes. |
| **Existing frontend** (`frontend.html`) | Do not use as the final design | **REJECTED.** See §4.1. Not one line of its UI or logic is used. |
| **Existing branding** | Replace with the new product identity | **REPLACED.** The legacy UI brands itself "Neural Sign Translator v2.0" and "Cyberpunk/Neural" styling. The new product is **Signary**, with its own name, palette, type system and voice (`docs/BRAND.md`). |

---

## 4. Defect register

Severity: **S1** blocks the product claim · **S2** produces wrong results · **S3** quality/maintainability.

### 4.1 Live recognition in the shipped product is fabricated — S1

`frontend.html` lines 918–950:

```js
detectionInterval = setInterval(() => {
    if (isCameraActive && Math.random() > 0.3) {
        simulateSignDetection();
    }
}, getRandomInterval(2000, 4000));

function simulateSignDetection() {
    // TODO: Replace this with actual backend integration
    const detectedSign = getRandomSign();
    const confidence = (Math.random() * 0.4 + 0.6) * 100;
```

`getUserMedia()` is used only to paint a preview into a `<video>` element. **No camera
frame is ever encoded, transmitted, or classified.** The "detection history", the
speech synthesis, and the confidence percentages are all driven by `Math.random()`.

The only genuine inference path in the entire repository is the file-upload form, which
`POST`s to `/predict` and receives a real CNN softmax result.

**Impact:** the headline claim of the original product — live ASL recognition — did not
exist. This is precisely the failure mode the rebuild must eliminate.

**Resolution:** the recognition application (`/app`) sends real throttled frames to
`POST /api/v1/predict/frame`, which runs MediaPipe + the CNN and returns a real
prediction with real rejection metadata. Verified end to end; see `TESTING_REPORT.md`.

### 4.2 `recognize_gesture` is non-deterministic and logically unsound — S1/S2

**(a) Random semantics.** In `main()`:

```python
meaning = random.choice(gesture_meanings.get(gesture_name, ["Unrecognized"]))
```

`Thumbs Up` is documented as one of four meanings. The same physical gesture therefore
produces a different word on different frames. A gesture→meaning mapping must be a
function, not a distribution.

**(b) Unreachable branch.** Both of these guards are character-for-character identical:

```python
if idx_ext and mid_ext and ring_cur and pky_cur:   # -> "Gun Shape"
    ...
if idx_ext and mid_ext and ring_cur and pky_cur:   # -> "Crossed Fingers"
```

The first always fires, so **"Crossed Fingers" can never be returned**. The documented
vocabulary advertises a gesture the code cannot produce.

**(c) Rotation fragility.** `is_extended()` is `tip[1] < pip[1]` — a pure vertical
comparison in image space. A hand held sideways, or a fist with the palm horizontal,
inverts every finger verdict. There is no rotation normalisation anywhere.

**(d) Division by near-zero.**

```python
thumb_height_ratio = (wrist[1] - thumb_tip[1]) / (wrist[1] - thumb_mcp[1])
```

When the thumb points horizontally, `wrist.y ≈ thumb_mcp.y` and this raises
`ZeroDivisionError`, killing the frame loop.

**(e) Confidence is not a probability and can be negative.**
`1.0 - ((x_dist/0.02) + (y_dist/0.04))/2.0` is unbounded below. The UI renders it as a
percentage bar.

**(f) Magic thresholds in normalised space** (`0.02`, `0.03`, `0.04`, `0.05`, `0.08`,
`0.12`) with no calibration, no validation data, and no stated derivation. They are
scale-dependent: `x`/`y` are normalised by image *width* and *height* respectively, so a
non-square frame distorts every horizontal comparison.

**(g) Unbounded vocabulary collision.** `"No"` appears as a meaning of both
`Thumbs Down` and `Closed Fist`; `"OK"` of both `Thumbs Up` and `OK Sign`; `"Greeting"`
of both palms. Ambiguous by construction.

**Resolution:** the legacy rule ladder is not ported. Gesture identity now comes from a
trained classifier with a documented, one-to-one vocabulary (`backend/app/vocabulary.py`),
so a gesture always maps to exactly one meaning.

### 4.3 API hardening gaps in `app.py` — S1/S3

| # | Defect | Evidence | Fix |
|---|---|---|---|
| 1 | No upload size limit | no `MAX_CONTENT_LENGTH` anywhere | `MAX_UPLOAD_BYTES` enforced before read, plus a streamed read guard |
| 2 | No content-type allowlist | `Image.open(file.stream)` on anything | allowlist of `image/png,jpeg,webp,bmp` + magic-byte sniff |
| 3 | Decompression-bomb exposure | no dimension cap on decoded image | `PIL` pixel budget + `Image.MAX_IMAGE_PIXELS` |
| 4 | Internal error text leaked to clients | `{"error": "Cannot open image", "detail": str(e)}` | opaque client error codes; full trace only in server logs |
| 5 | Wildcard CORS | `CORS(app)` | explicit origin allowlist from config |
| 6 | Debug server | `app.run(debug=True)` | ASGI server; debug off unless `SIGNARY_DEBUG=1` |
| 7 | Base64 path unbounded | `base64.b64decode(img_base64)` on arbitrary length | same size budget applied pre-decode |
| 8 | No rejection logic | `argmax` always returned with its softmax value | confidence + margin rejection with calibrated thresholds |
| 9 | Model loaded at import | `MODEL = TFModelWrapper()` at module scope | FastAPI lifespan; failure surfaces as `health: degraded` |
| 10 | No structured logs, no request correlation | `print()` only | JSON logs with `request_id` |
| 11 | Unversioned routes (`/predict`) | — | `/api/v1/...` |
| 12 | No `predict` validation of empty/corrupt payloads beyond a bare `except` | — | typed request validation returning `422`/`415`/`413` |

**Why FastAPI rather than a refactored Flask.** The prompt permits migration when
justified. Justification is concrete, not stylistic:

1. Every item in the table above is a *response contract* concern. Pydantic models give
   those contracts declaratively and generate the OpenAPI document that
   `API_DOCUMENTATION.md` is derived from — one source of truth instead of two.
2. Camera inference needs non-blocking I/O around a CPU-bound step. FastAPI + a bounded
   thread pool for inference gives back-pressure control per request; Flask's WSGI
   worker model would need a separate process-per-worker model with duplicated 8 MB
   models in RAM.
3. `lifespan` gives a deterministic place to load/validate the model and to expose a
   degraded health state, which the old module-scope global could not.
4. Serving the built SPA from the same origin removes the wildcard-CORS requirement.

The CNN preprocessing semantics are preserved exactly; only the transport layer changed.
`legacy/app.py` is kept so the port can be diffed against the original.

### 4.4 Training pipeline defects — S1/S2

**(a) Model selection on the test set.**

```python
history = model.fit(train_gen, validation_data=test_gen, epochs=EPOCHS,
                    callbacks=[checkpoint])   # monitor="val_accuracy"
```

`test_gen` *is* the held-out test split. Selecting the checkpoint with the best
`val_accuracy` optimises directly against the evaluation set, so any accuracy reported
from that split is optimistically biased and unusable as a generalisation estimate.

**(b) Destructive augmentation.**

```python
ImageDataGenerator(..., horizontal_flip=True)
```

For ASL fingerspelling, a horizontal mirror converts a right hand into a left hand and
changes the identity of orientation-bearing letters. This augmentation teaches the model
that a letter and its mirror are the same class — which is false for the task — while
also erasing the handedness cue. It is a *label-noise injector*, not a regulariser.

**(c) The `val/` split created by `split_data.py` is never used** — `train.py` reads only
`dataset/train` and `dataset/test`.

**(d) Random splitting leaks near-duplicates.** The source dataset consists of many
near-identical consecutive frames of one hand position. `train_test_split(files, ...)` is
uniform over filenames, so adjacent frames from the same burst land in both train and
test. Test accuracy then measures memorisation of a burst, not generalisation.

**(e) No reproducibility:** no seed for weight init or augmentation, no pinned versions,
no recorded class order alongside the artefact, no model hash, no dataset hash.

**(f) `labels.json` contains a duplicate class.** Index `0 = "A"`, index `1 = "A_aug"`.
`A_aug` is a 30th directory created by an augmentation step, so `A` occupies two of the
30 output units while the other 28 labels get one each. The model therefore spends 2/30
of its output budget on a distinction that is invisible at inference time (both are the
letter A). Correct handling is to **merge `A_aug` into `A` post-hoc** by summing their
probabilities, which is exactly what `backend/app/vocabulary.py` does — no retraining
required to fix the semantics.

**(g) `requirements.txt` is unpinned and incomplete.** No versions; missing
`opencv-python`, `mediapipe`, `pyttsx3` and `scikit-learn`, all of which the repository's
own scripts import. Installation from it cannot reproduce the recorded environment.

**(h) `ML.py` cannot run.** It references a global `MODEL` that is never defined and
falls back to `labels = ["A","B","C","D","E"]`. It is dead code and duplicates
`app.py`'s preprocessing with an incompatible signature.

**(i) README contradicts the licence** — it states "MIT License (All Rights Reserved)",
which is self-contradictory. The `LICENSE` file itself is a plain MIT grant and governs.

---

## 5. Root-cause analysis of the accuracy problem

### 5.1 The framing defect (the most important finding)

`app.py` resizes the **entire uploaded photograph** to 64×64:

```python
img = pil_img.convert("RGB").resize((img_size, img_size))
```

The CNN was trained on the Kaggle "ASL Alphabet" corpus, whose images are individually
framed: one hand, centred, on a uniform light background, filling most of the frame. At
inference time the same model receives a whole webcam frame — desk, wall, face, torso —
with the hand occupying perhaps 10–15 % of the pixels. After a 64×64 downscale the hand
is a few dozen pixels wide, sitting off-centre, on a background the model has never seen.

Because the architecture ends in `Flatten → Dense` with **no global pooling**, it has no
translation invariance to fall back on. A shifted hand is, numerically, a different input.

This is a *preprocessing* failure, not a *model* failure, and it is the single largest
contributor to the legacy product feeling inaccurate.

**The fix** (implemented in `backend/app/vision/pipeline.py`) is a domain-alignment stage
between detection and classification:

1. Detect the hand with MediaPipe → 21 landmarks + handedness + confidence.
2. Compute the hand's bounding box from the landmarks (not the whole frame).
3. Expand it to a square with configurable padding, clamped to the frame, so the
   hand-to-frame ratio resembles the training distribution.
4. (Optional, measured) Replace the background using MediaPipe's hand segmentation
   mask against a neutral fill, removing distribution shift from real-world rooms.
5. Resize to 64×64, `/255.0`, channels-last, batch 1 — the original contract, unchanged.

Each stage is switchable, and the effect of each is measured rather than asserted. See
`AI_MODEL_CARD.md` §5.

### 5.2 No rejection mechanism

`argmax(softmax)` over 30 classes always yields a class, so an empty room, a coffee mug,
or an unsupported gesture is confidently labelled. The softmax temperature of a
`Dropout(0.5)`-regularised CNN trained to convergence is typically very high, so raw
confidence is a poor correctness estimate — exactly the trap the prompt warns about.
Signary adds absolute-confidence **and** top-1/top-2 **margin** rejection, with
thresholds selected on validation data (`backend/app/vision/rejection.py`).

### 5.3 No hand presence signal in the web path

The browser sent arbitrary images; nothing checked that a hand existed. `project.py` had
MediaPipe but was never reachable from the web app. Signary makes hand presence a
first-class pipeline output (`no_hand`), distinct from `unknown` and from `error`.

---

## 6. Technical debt carried forward vs. retired

| Item | Status |
|---|---|
| Unpinned, incomplete dependencies | **Retired** — pinned, hashed-lock requirements |
| Module-scope model load | **Retired** — lifespan-managed registry |
| Global mutable state / no config layer | **Retired** — `Settings` from env |
| `print()` logging | **Retired** — structured JSON logs |
| Dead code (`ML.py`) | **Retired from build path**, preserved in `legacy/` |
| Fabricated UI inference | **Retired** |
| Random gesture semantics | **Retired** |
| Rule-ladder geometry | **Retired from the shipped path**, preserved in `legacy/` |
| CNN weights | **Carried forward**, wrapped in corrected preprocessing |
| MediaPipe detector | **Carried forward**, extended |
| `/predict` preprocessing semantics | **Carried forward** |
| 30-class label map | **Carried forward**, with `A_aug`→`A` merge |
| MIT notice | **Carried forward**, in `LICENSE` and `THIRD_PARTY_NOTICES.md` |
| No tests / no CI | **Retired** — see `TESTING_REPORT.md` |

---

## 7. Attribution statement

The following were created by the original author (`314Harsh`, MIT, 2025) and are used
under that licence:

* `sign_language_model.h5` — the trained weights, unmodified.
* `labels.json` — the class map, corrected at load time, file retained unmodified in
  `legacy/`.
* The preprocessing contract of `app.py` (resize 64², scale 1/255, channels-last).
* The MediaPipe detector configuration of `project.py` (thresholds 0.7/0.6, single hand).

Everything else in Signary — the pipeline design, the rejection logic, the vocabulary
model, the API, the recognition application, the landing site, the 3D scene, the design
system, the training and evaluation tooling, the dataset tooling, and all documentation —
was written for this project. The legacy files are preserved verbatim under `legacy/`
with their original headers so the boundary between reused and original work is auditable.
