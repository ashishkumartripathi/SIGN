# IMPLEMENTATION ROADMAP

## Status at this milestone

| Phase | Scope | State |
|---|---|---|
| 0 | Repository audit | **complete** (`ENGINEERING_AUDIT.md`) |
| 1 | Product definition, identity, vocabulary, acceptance criteria | **complete** |
| 2 | Recognition engine (detect → crop → classify → decide) | **complete** |
| 3 | Backend API, validation, errors, logging | **complete** |
| 4 | Application interface (camera, upload, transcript, states) | **complete, not browser-verified** |
| 5 | Landing site with 3D and live demo | **complete, not visually reviewed** |
| 6 | Dataset + training pipeline | **tooling complete; retraining blocked** |
| 7 | Product validation | **partial** — tests pass, model fails, no end-to-end run |
| 8 | Release readiness | **blocked** on Phases 6–7 |

## Phase 6 — the blocker, in detail

**Goal:** a model that beats chance, measured and versioned.

Done:
- `training/corpus.py` — corpus acquisition
- `training/prepare_corpus.py` — contiguous train/val/test segmentation
- `training/split_dataset.py` — grouped, hash-deduplicated splitting with an invariant assert
- `training/evaluate.py` — four experiments + false-accept + latency
- `app/vision/numpy_cnn.py` — dependency-light inference, verified against Keras

Not done:
- `training/train_cnn.py` — **not written**
- `training/calibrate.py` — **not written**
- `training/train_landmarks.py` — **not written**
- Corpus acquisition stalled at 6 of 26 classes on HTTP 429

**Why:** the corpus metadata API rate-limits after roughly 150 requests. The
downloader needs retry-with-backoff and a resumable cursor. That is a ~30-line change,
but it was not made before this milestone closed.

### Resume plan (ordered, each step independently verifiable)

1. **Harden the downloader.** Exponential backoff on 429, resume from the manifest,
   sleep between metadata calls. Verify: 26/26 classes, ≥ 100 train images each.
2. **Write `train_cnn.py`.** Same conv trunk depth as v1 but with BatchNorm and
   `GlobalAveragePooling2D` replacing `Flatten→Dense(4608×128)`; augmentation limited
   to rotation/zoom/brightness (**never** horizontal flip); early stopping on val
   loss; `ModelCheckpoint` on **val**, never test; export `.h5` + `.tflite` + metrics
   + config. Verify: training log, val accuracy curve, no test-set access.
3. **Write `calibrate.py`.** Sweep confidence × margin on the validation split;
   choose the pair maximising F1 subject to false-accept on unsupported inputs.
   Verify: threshold table with the operating point chosen.
4. **Re-run `evaluate.py`** with `--per-class 12`. Verify: top-1 ≥ 85%, per-class
   table, confusion matrix, latency percentiles, false-accept rate.
5. **Register v2.** New `artifactDir`, new SHA-256, `active` flipped only after the
   numbers are in `AI_MODEL_CARD.md`. v1's entry keeps its measured 3.85% so the
   improvement is auditable.
6. **Then** Phase 7.

## Phase 7 — validation still owed

1. Drive the real flow in Chromium: landing → `/app` → enable camera → sign → commit
   → transcript. Record it.
2. Same for upload.
3. Trigger and capture every error branch: permission denied, no camera, camera busy,
   insecure context, API offline, oversized file, corrupt file.
4. Lighting/background/orientation sweep with a photographed protocol.
5. Measure N1/N2/N3 from `PRODUCT_REQUIREMENTS.md` §6.
6. Render the 3D hero and its fallback; screenshot both; confirm no layout shove and
   no console errors.

## Phase 8 — release readiness

Documentation set is present. Outstanding:

- Resolve the corpus licence (blocking commercial distribution).
- Clear the "Signary" name before any public launch.
- Independent security review.
- Remove the unused `@react-three/drei` dependency.
- Add a CI workflow running `pytest`, `tsc`, `vitest` and `vite build` on push.
- Decide whether `space`/`del`/`nothing` return as gesture classes (requires a corpus
  that contains them) or remain UI-only controls. The current 26-class direction makes
  them UI-only, which is honest but reduces the gesture vocabulary below the product
  copy on the landing page — **that copy must be revised when v2 lands.**

## Explicitly deferred

| Item | Reason |
|---|---|
| Landmark classifier (Approach 2) | Cannot be fairly compared until a working image model exists |
| Dataset capture endpoints | Requires a consent design first; shipping the flag without the workflow would be worse |
| User accounts, persistence | Out of scope |
| Multiple sign languages | Out of scope |

## Milestone discipline

Each step above is committed separately with its verification evidence, so a failed
attempt can be reverted without losing the last known good state. Do not flip the
registry `active` pointer and the docs in the same commit — the pointer change should
be reviewable on its own.
