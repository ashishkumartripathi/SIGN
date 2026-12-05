# DATASET DOCUMENTATION

## 1. What data the shipped model was trained on

**Unknown.** The inherited artefact (`sign_language_model.h5`) contains weights and a
Keras config, and nothing else: no dataset name, no split, no class counts, no
training date, no seed. `labels.json` lists 30 classes
(`A`, `A_aug`, `B`–`Z`, `del`, `nothing`, `space`), which is consistent with the
public Kaggle "ASL Alphabet" collection plus an augmented duplicate of `A` — but
consistency is not evidence.

This is the single most serious provenance gap in the project, and it is why
`AI_MODEL_CARD.md` reports a measured failure rather than a claim.

## 2. Class layout

| Index | Label | Semantic gesture |
|---:|---|---|
| 0 | `A` | letter A |
| 1 | `A_aug` | letter A (duplicate directory) |
| 2–26 | `B` … `Z` | letters |
| 27 | `del` | delete control |
| 28 | `nothing` | rest |
| 29 | `space` | space control |

`A_aug` occupies an output unit but has no distinct meaning. Both units are summed
into `A` at inference (`vocabulary.build_mapping` + `rejection.merge_aliases`), which
fixes the semantics without retraining.

## 3. Evaluation corpus

| Field | Value |
|---|---|
| Name | `Marxulia/asl_sign_languages_alphabets_v03` |
| Source | HuggingFace Datasets (public mirror) |
| Size | 10,873 rows |
| Classes | 26 (A–Z) — no `del`, `nothing`, `space` |
| Image size | ~447 × 407, variable |
| Licence | **Not declared** |

### Licence status — blocking

The dataset card declares no licence. Under most jurisdictions an undeclared licence
means "all rights reserved by default", so:

- using it to **measure** a model is a research/evaluation act;
- training a **shipped** model on it, and redistributing the resulting weights, is
  **not cleared**.

Any v2 model trained on this corpus must be treated as a research artefact until a
licensed corpus replaces it. Candidates to evaluate: Kaggle "ASL Alphabet"
(CC BY-SA 4.0 per its card), or a corpus captured in-house with explicit consent.
This is recorded as a release blocker in `TESTING_REPORT.md` and
`THIRD_PARTY_NOTICES.md` §5.

### Known limitations of this corpus

1. Same signers and lighting across the whole mirror, so a within-corpus split is an
   **upper bound**, not a claim about unseen signers.
2. Only 26 classes — the control gestures are not represented at all.
3. Unknown collection protocol; image quality varies.

## 4. Splitting policy (`training/split_dataset.py`)

The legacy splitter had two defects that invalidated its evaluation:

1. It split **files** at random, so near-duplicate consecutive frames landed in both
   train and test.
2. It never checked for duplicate files.

The replacement splits **groups**, not files:

- A group is one capture session. Supplied via `groups.json`; otherwise inferred from
  the filename prefix before the first digit run, which is a conservative guess and is
  labelled as such in the manifest.
- Every image is hashed (SHA-256). Byte-identical duplicates are dropped before
  splitting.
- The function asserts that **no content hash appears in more than one split** before
  writing. If that assert fires, the split is not produced.

For the external corpus, where filenames are sequential and groups are unavailable,
`training/prepare_corpus.py` uses **contiguous segments** per class
(0–60% train, 60–75% val, 75–100% test). Consecutive frames therefore stay together,
which is the best available approximation of a session boundary.

## 5. Labelling

Evaluation labels come from the corpus (`label` column, a `ClassLabel` feature).
No manual relabelling was performed, so any label noise in the source is inherited
and uncorrected.

## 6. Consent and privacy

The evaluation corpus is public. No user camera data was collected, stored or used.
The product has no data-collection endpoint (`SECURITY_AND_PRIVACY.md` §1).

## 7. Reproducing the evaluation set

```powershell
cd backend
..\.venv\Scripts\python.exe -m training.prepare_corpus --per-class 150 --out data/corpus
```

Note: the metadata API rate-limits aggressively (HTTP 429). The first attempt in this
build retrieved 6 of 26 classes before being throttled, which is why retraining was
not completed. `prepare_corpus.py` needs retry/backoff before it can run unattended —
a known defect, recorded rather than hidden.

## 8. Manifest

`training/evaluate.py` writes `corpus_manifest.json` next to its report, listing the
dataset name, the classes, and every sample file with its row index, so a reported
number can be traced to specific inputs.
