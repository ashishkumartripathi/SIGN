# MODEL VALIDATION REPORT

Review date: 2026-12-05 · Baseline `77031ac` · Branch `feature/engineering-review`

This report separates **measured** facts from **inferred** ones. Nothing here is
extrapolated from training logs, and no figure is reproduced from the model registry's
own claims without a measurement behind it.

---

## 1. What ships

| Mode | Implementation | Artifact | Status |
|---|---|---|---|
| `landmark_core` (**default**) | Deterministic geometry over 21 normalised landmarks, 12 gestures | none | Untested on real images |
| `landmark_ml` | sklearn pipeline, `pickle`, 79-dim feature vector | none registered | **Inactive** |
| `asl_cnn` | Keras CNN, 64×64, 30 outputs | `sign_language_model.h5`, `sha256 271becca…` | **Broken** |

---

## 2. Measured: the CNN is at chance

Command (executed from the repository root with the backend environment):

```python
app = create_app(); eng = app.extensions["signscribe"]["engine"]
rgb = np.asarray(Image.open(path).convert("RGB"))
eng.predict_rgb(rgb, mode="asl_cnn")
```

Five real photographs, each labelled by its directory name in a public fingerspelling
corpus. One frame per class.

| Truth | Predicted | Confidence | Latency |
|---|---|---|---|
| A | `F` | 0.728 | 1711 ms |
| M | `J` | 0.958 | 1080 ms |
| S | `J` | **1.000** | 1120 ms |
| B | `P` | 0.959 | 1142 ms |
| L | `P` | 0.997 | 1080 ms |

**0 / 5 correct.** Confidence on the wrong answers ranges 0.728–1.000.

Two conclusions, both important:

1. **The weights are degenerate**, not merely domain-shifted. Errors collapse onto two
   classes (`J`, `P`) and the softmax is saturated. A model that had learned *anything*
   transferable would spread its mistakes.
2. **The rejection gates cannot save it.** With `cnn_min_confidence = 0.60` and
   `cnn_min_margin = 0.18`, every one of these wrong answers passes both gates and is
   returned as `recognized`. Sharp softmax output from a broken model defeats any
   confidence threshold. This is the concrete reason softmax scores must not be treated
   as calibrated probabilities.

### Provenance of the failure

`backend/models/legacy_asl_cnn/sign_language_model.h5` was hashed in this review:

```
$ Get-FileHash backend\models\legacy_asl_cnn\sign_language_model.h5 -Algorithm SHA256
271becca6c79222a7b4dea08e6bfe5f81a8f8895193cba65ced76abdbc571d5c
```

That digest also matches the value stored in `backend/models/registry.json`, so the
registry is internally consistent with the artefact it ships.

**What is *not* established: identity with the benchmark system's artefact.** The
benchmark figures supplied for that system (3.85% top-1 over 26 images) carried no
digest, and that repository is off-limits for inspection. A prior session is remembered
as having recorded the same digest there, but that memory cannot be re-verified now and
must not be presented as evidence. **Artifact identity is therefore unconfirmed.**

What stands on its own is the local measurement in §2: 0/5 correct at confidences up to
1.000. That is sufficient to condemn the local artefact without reference to any other
system, which is the only sound way to reach this conclusion.

**Recommendation: `asl_cnn` must not be presented as a letter recogniser.** Either
disable the mode in the UI or label it explicitly as unvalidated.

---

## 3. Measured: `landmark_core` is fast and anatomically coherent

Same five images, `landmark_core`:

| Truth (letter) | Predicted (handshape) | Confidence | Latency |
|---|---|---|---|
| A | `thumbs_up` | 0.971 | 17987 ms * |
| M | `closed_fist` | 0.848 | 160 ms |
| S | `closed_fist` | 0.697 | 184 ms |
| B | `four_fingers` | 0.961 | 184 ms |
| L | `l_sign` | 0.971 | 155 ms |

\* first call in the process: MediaPipe graph creation dominates. Subsequent calls are
155–184 ms.

**Reading this correctly.** `landmark_core` recognises *handshapes*, not letters, so
letter truth is not its metric. What matters is whether the handshape call is
anatomically defensible:

- **M** (fist, three fingers over thumb) → `closed_fist` — correct grouping.
- **S** (fist, thumb over fingers) → `closed_fist` — correct grouping.
- **B** (flat hand, fingers together) → `four_fingers` — correct grouping.
- **L** (thumb + index extended) → `l_sign` — exact.
- **A** (fist, thumb alongside) → `thumbs_up` — **wrong**; thumb extension is
  over-read. This is a real false positive at confidence 0.971.

So: 4 of 5 groupings are correct, 1 is wrong, and the confidence is uniformly high.
The classifier is functioning; it is **not calibrated** and it is **not validated at
scale**.

> **Do not quote "80% accuracy" from this table.** n=5, one image per class, chosen
> opportunistically. It is a sanity probe, not an evaluation.

---

## 4. Latency

| Mode | Cold (first call) | Steady state |
|---|---|---|
| `landmark_core` | ~18 s | 155–184 ms |
| `asl_cnn` | ~1.7 s (after warm-up) | 1.08–1.14 s |

Separately, the supplied benchmark for the other system reported ≈1.07 s p50 on its CNN
path. SIGN's CNN lands in the same band. That similarity is *consistent with* — not
proof of — shared weights or a shared 64×64 pipeline; the two figures were produced by
different harnesses on different hardware and are not directly comparable.

**The 18 s cold start is a genuine deployment problem.** There is no warm-up in
`create_app`; the first user to open the app pays for MediaPipe graph construction and,
in CNN mode, TensorFlow initialisation. Fix: run one inference per active mode during
startup.

**`landmark_core` is ~6× faster than the CNN** and needs no model. This is a strong
argument for making it the primary path rather than a fallback.

---

## 5. Dataset integrity

### Splits (landmark path) — sound

`split_feature_records` uses `GroupShuffleSplit` on `subject_id::session_id` when three
or more groups exist, with a stratified fallback and an explicit `strategy` field
(`group_shuffle_split`, `group_plus_stratified_fallback`,
`stratified_sample_fallback_single_group`). Verified by
`test_group_split_prevents_subject_session_leakage`.

Residual risk: with fewer than three groups the fallback is a plain stratified split,
which *does* leak within a session. The strategy string makes this visible, which is the
right compromise, but a caller must read it.

### Splits (image path) — leaky

`split_image_directory` permutes each class's file list with `default_rng(seed)` and
slices it. For sequential frames from one recording this puts near-identical images on
both sides. The `.endswith("_aug")` filter correctly excludes the upstream augmentation
directory, but nothing addresses frame adjacency.

### Duplicates and label mapping

- Exact duplicates: SHA-256 per sample, enforced at capture.
- Near-duplicates: canonical landmark distance < 0.025 for the same label, rejected.
- `A_aug` is folded into `A` in the CNN wrapper (`aggregated` dict) — correct.
- `nothing` is mapped to a rejection (`background_nothing_class`) rather than a letter —
  correct.
- Registry `classes` for the CNN is built by de-duplicating `A_aug` and **dropping
  `nothing`**, giving 28 entries against a 30-unit output layer. Harmless for mapping
  (the wrapper indexes `labels.json`, not the registry list), but the registry's class
  list is not a faithful description of the output head. Minor documentation defect.

### Licensing — unresolved and blocking

No dataset is distributed with this repository; the CNN's training corpus is
"unknown provenance" by the registry's own admission
(`dataset_version: "upstream-asl-alphabet-unknown-provenance"`). The corpus used for
the probe above declares **no licence**. Therefore:

- No claim of cleared commercial use can be made for any weights trained on such data.
- Any retraining must begin by selecting a corpus with an explicit, compatible licence.

---

## 6. Calibration and rejection

Not established. The thresholds in `config.py` are plausible defaults with no recorded
derivation:

| Threshold | Value | Derived from |
|---|---|---|
| `landmark_min_confidence` | 0.62 | not recorded |
| `landmark_min_margin` | 0.14 | not recorded |
| `cnn_min_confidence` | 0.60 | not recorded |
| `cnn_min_margin` | 0.18 | not recorded |

The `A → thumbs_up` case (§3) is direct evidence that these gates admit false positives
at 0.971 confidence. A calibration step — sweep confidence × margin on a labelled
validation split, pick the operating point that bounds the false-accept rate — is the
single highest-value modelling task available, because it does not require retraining.

---

## 7. What this report does **not** establish

- No accuracy, precision, recall or F1 for any mode. n=5 is a probe.
- No confusion matrix.
- No robustness results for lighting, background, distance or orientation.
- No false-accept rate on hand-free images.
- No evaluation of `landmark_ml` (never registered).
- No cross-signer evidence. The CNN's own training data may include the probe images'
  corpus, so even a good score would have been suspect.

## 8. Acceptance criteria for promoting a replacement model

A model may replace `asl_cnn` only when all of the following are recorded in the
registry entry:

1. ≥ 300 held-out images across ≥ 20 classes, from signers not in training.
2. Group-aware split, strategy string recorded, no shared content hash across splits.
3. Macro-F1 ≥ 0.85 **and** per-class recall ≥ 0.70 for every shipped class.
4. False-accept rate ≤ 2% on hand-free and unsupported-gesture sets.
5. Thresholds calibrated on validation data; the operating point recorded.
6. p95 end-to-end latency ≤ 250 ms on the reference machine.
7. Dataset licence recorded and compatible with the intended distribution.

Until then, `landmark_core` remains the default and `asl_cnn` stays marked unvalidated.
