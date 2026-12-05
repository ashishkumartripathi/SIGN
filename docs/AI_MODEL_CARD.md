# AI MODEL CARD — Signary CNN v1

**Status: PRE-RELEASE. This model fails its evaluation and must not be presented as a
working recogniser.** See §3. This card documents a measured failure rather than a
claimed success, because the alternative would be a product that lies.

---

## 1. Model identity

| Field | Value |
|---|---|
| Registry id | `signary-cnn-v1` |
| Version | 1.0.0 |
| Display name | Signary CNN v1 (inherited weights, corrected framing) |
| Origin | Weights inherited unmodified from `github.com/314Harsh/Sign-Language-Translator` (MIT, © 2025 314Harsh) |
| Artefact | `backend/models/signary-cnn-v1/model.h5` |
| SHA-256 | `271becca6c79222a7b4dea08e6bfe5f81a8f8895193cba65ced76abdbc571d5c` |
| Framework | Keras 3.16 / TensorFlow 2.22 (saved under Keras 3.11.3) |
| Input | 64 × 64 × 3 RGB, scaled to [0, 1], channels-last, batch 1 |
| Output | 30-way softmax → **29 semantic gestures** (`A` and `A_aug` merged) |
| Parameters | 807,978 |

## 2. Architecture

```
Input(64,64,3)
Conv2D(32,3x3,relu,padding=valid) → MaxPool(2,2)     -> 31x31x32
Conv2D(64,3x3,relu)               → MaxPool(2,2)     -> 14x14x64
Conv2D(128,3x3,relu)              → MaxPool(2,2)     -> 6x6x128
Flatten()                                            -> 4608
Dense(128, relu) → Dropout(0.5)
Dense(30, softmax)
```

Two structural properties matter and are the root cause of §3:

1. **No global pooling.** `Flatten → Dense(4608×128)` is translation-sensitive: a
   shifted hand is a numerically different input. There is no mechanism to recover
   from imperfect framing.
2. **No normalisation layers.** No BatchNorm, no augmentation during training
   beyond the (harmful) horizontal flip, so the features are tied tightly to the
   training distribution.

## 3. Measured performance — the failure

**Top-1 accuracy: 3.85%** on 26 external corpus images (one per letter).
Chance for 26 balanced classes is 3.85%. **The model performs at chance.**

That number is not a framing artefact. The pipeline crops to the detected hand
before classification (§4), and a preprocessing sweep was run to rule out an input
contract error:

| Variant | Crop padding | Correct / 26 |
|---|---|---|
| RGB, /255 (shipped contract) | 0.00 / 0.28 / 0.60 | 1 / 1 / 1 |
| BGR, /255 | 0.00 / 0.28 / 0.60 | 0 / 0 / 0 |
| RGB, [-1, 1] | 0.00 / 0.28 / 0.60 | 2 / 1 / 0 |
| BGR, [-1, 1] | 0.00 / 0.28 / 0.60 | 2 / 2 / 2 |
| RGB, 0–255 raw | 0.00 / 0.28 / 0.60 | 0 / 0 / 0 |
| RGB, grayscale | 0.00 / 0.28 / 0.60 | 0 / 1 / 0 |

No variant recovers signal, so the defect is in the weights, not the framing. The
predictions are also degenerate in a diagnostic way: they collapse onto a handful
of classes (J, P, O, F) with very high confidence — 1.000 on some inputs. A trained
convolutional network that merely transferred poorly would spread its errors; a
collapsed, overconfident head indicates the saved weights do not correspond to a
successfully trained classifier for this task.

The NumPy and Keras backends agree to within 1e-3 on random inputs
(`backend/tests/test_numpy_cnn.py`), which rules out the inference implementation as
the cause.

The same run also measured the **legacy full-frame preprocessing** (whole photograph
resized to 64×64, argmax, no rejection) for comparison: **7.69%** versus the product
pipeline's 3.85%. That is 2 correct out of 26 against 1 out of 26.

**This is not evidence that the legacy framing is better.** With n = 26 a one-image
difference is noise, and the legacy path has no rejection at all — it names a letter
for every input, including the three frames where no hand was present. It is reported
because it happened, not because it means anything. A comparison of the two framings
requires a model with signal; that is part of the v2 evaluation.

**Conclusion: the inherited weights are unusable. They were not reused on merit;
they were reused by default, and the default was wrong.**

## 4. What was corrected around the broken model

The framing defect documented in `ENGINEERING_AUDIT.md` §5.1 is real and is fixed in
the shipped pipeline regardless of which weights are loaded:

1. MediaPipe detects the hand and returns 21 landmarks.
2. The landmark extent is expanded by 28% and squared, clamped to the frame.
3. That crop — not the whole photograph — is resized to 64 × 64.

The legacy path resized the entire photograph, so on a 1280×720 webcam frame the
hand occupied a few dozen pixels. This fix could not be *validated* against v1
because v1 has no signal to improve; it is implemented, unit-tested for geometry,
and will be validated against v2.

## 5. Rejection policy

Applied after classification, independent of model quality:

| Gate | Default | Purpose |
|---|---|---|
| `confidence_threshold` | 0.55 | Absolute top-1 gate |
| `margin_threshold` | 0.20 | Top-1 minus top-2 separation |
| `unknown_floor` | 0.33 | Below this, report `unknown` rather than `uncertain` |
| `min hand bbox` | 40 px | Crop too small to carry finger detail |

Status vocabulary: `no_hand`, `rest`, `unknown`, `uncertain`, `recognized`. A
recognised result requires both gates. Thresholds are configurable
(`SIGNARY_CONFIDENCE_THRESHOLD`, `SIGNARY_MARGIN_THRESHOLD`).

**These thresholds have not been calibrated against real validation data**, because
there is no model whose score distribution is worth calibrating. `training/calibrate.py`
is the intended procedure and is not yet run.

Note the honest consequence for v1: because the model is *overconfident and wrong*,
the confidence gate does not filter its errors. A broken model with sharp softmax
output passes any threshold. This is exactly why softmax values must not be treated
as calibrated probabilities.

## 6. Intended use

**Not currently fit for any use.** Intended use once v2 lands:

- Recognising static ASL fingerspelling handshapes from a single frame.
- Single hand, roughly frontal, well lit.
- As a communication aid and demonstration tool — not an assistive or medical device.

**Out of scope, permanently:** full sign-language translation, grammar, motion
(J and Z are recognised as static approximations and flagged low-reliability),
two-handed signs, non-manual markers, other sign languages' alphabets.

## 7. Datasets

The inherited artefact records **no dataset, no split, no metrics and no training
date**. `lables.json` implies a 29-class corpus plus an augmented duplicate of `A`,
consistent with the public Kaggle "ASL Alphabet" collection, but this is inference,
not evidence.

Evaluation used `Marxulia/asl_sign_languages_alphabets_v03` (10,873 images, 26
classes) — see `DATASET_DOCUMENTATION.md`. **That corpus declares no licence**, which
blocks commercial distribution of any weights trained on it until resolved.

## 8. Known limitations

1. Performance at chance (this is the headline).
2. Static frames only; no temporal model.
3. One hand; the highest-scoring detection wins.
4. 64×64 input caps fine detail (M/N, X).
5. Confidence is a softmax score, not a calibrated probability.
6. Domain shift: a studio-style training corpus does not represent real rooms.

## 9. Remediation plan (implemented, not completed)

The pipeline is written and ready; it was blocked by API rate limits on the corpus
mirror (HTTP 429) partway through acquisition, leaving 6 of 26 classes.

1. `training/prepare_corpus.py` — fetch a 26-class corpus in contiguous
   train/val/test segments (no adjacent-frame leakage).
2. `training/train_cnn.py` — retrain with BatchNorm and **GlobalAveragePooling**
   replacing `Flatten`, removing the translation sensitivity in §2.1.
3. `training/calibrate.py` — sweep thresholds on the validation split.
4. `training/evaluate.py` — re-measure with the harness that produced §3.
5. Register as `signary-cnn-v2`; only then flip the registry's `active` pointer.
   v1 stays in the registry with its measured metrics, so the improvement is
   auditable rather than asserted.

Deployment of v2 must not happen automatically: the registry is a reviewed file,
not a build artefact.
