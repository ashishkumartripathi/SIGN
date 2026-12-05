# MAIN RECONCILIATION REPORT

Reconciling the engineering review's fixes onto current `main`.

Review date: 2026-12-05
Reconciliation branch: `feature/reconcile-engineering-hardening`
Base: `7abc31d` (current `main`)

### Provenance legend

| Tag | Meaning |
|---|---|
| **Measured here** | Command executed against this repository during this task; output quoted. |
| **Benchmark (supplied)** | A figure about another system, supplied by the owner. Not re-measured. |
| **Unverified** | Not checkable here. Never used to support a conclusion. |

---

## 1. Commit graph and merge base

**Measured here** (`git log --oneline --graph --decorate --all`):

```
* d9e3719 (feature/engineering-review) docs: correct provenance labelling
* 342660c docs: add engineering assessment, model validation, roadmap, progress
* 2616747 fix(security,integrity): harden API errors, promotion gate, ...
| * 7abc31d (origin/main) Reconcile feature/signary-initial into main as canonical Signary baseline
|/|
| * af1d7a8 (origin/feature/signary-initial) docs: record measured latency
| * 1d0f72e feat: initial Signary implementation
* 77031ac (main) feat: initialize SignScribe flagship gesture recognition baseline
```

- Merge base of `feature/engineering-review` and `main`: **`77031ac`**
- Divergence at review time: 3 commits each side
- `main` is `7abc31d`, a **merge** that replaced the SignScribe working tree with the
  Signary implementation, then grafted the SignScribe dataset layer onto it

The review branch was cut from `77031ac` and therefore targeted a **Flask** codebase
that no longer exists on `main`.

## 2. Current architecture

**Measured here** (`backend/requirements.txt`, `backend/app/`):

| Concern | Current `main` | Review baseline `77031ac` |
|---|---|---|
| Framework | **FastAPI 0.165.1** + uvicorn | Flask 3.x + flask-cors |
| Contracts | Pydantic v2 models, `extra="forbid"` | manual dict parsing |
| Error model | `ApiError` dataclass with `internal` field (logged, never serialised) | Flask error handlers |
| Routing | `routes.py`, `dataset_routes.py` | one `api/v1.py` blueprint |
| Operators | `require_operator_access` — loopback allowlist **or** bearer token via `hmac.compare_digest` | none |
| Model registry | `model_registry.py` (16.1 kB), `verify_hashes=True` | `dataset/registry.py` (8.3 kB), no verification |
| Inference | engine pool, `numpy`/`keras` backends | single global lock |
| Vocabularies | `VOCABULARY` (29 gestures) + `CORE_LANDMARK_VOCABULARY` (12) | `ASL_CNN_MAP` / `LANDMARK_CORE_MAP` |
| Tests | run from `backend/` (`pythonpath = .`) | run from repo root (`backend.app.*`) |

**Two corrections to the earlier assessment's framing.** The review's
`docs/COMPARATIVE_ENGINEERING_ASSESSMENT.md` describes Flask, a missing auth layer,
unpinned dependencies and absent frontend tests. Each of those is true of `77031ac`
and **false of current `main`**: auth exists, dependencies are pinned, and the frontend
declares `vitest` plus `@testing-library/*` with a `test` script.

## 3. The six original defects — current status

| # | Defect | Status on `main` | Action |
|---|---|---|---|
| D1 | Runtime errors disclosing filesystem paths | **Still present** — 3 sites pass `str(exc)` as the client message | **Ported (adapted)** |
| D2 | Inconsistent supported-mode validation | **Obsolete** — the `mode` query parameter no longer exists anywhere in the API | Not ported |
| D3 | Unsafe model promotion thresholds | **Already fixed** — `min_test_f1: float = Field(default=0.70, ge=0.1, le=1.0)` | Not ported |
| D4 | Capture accepting unsupported labels | **Still present** — `validate_safe_identifier` only checks the regex | **Ported** |
| D5 | Missing dataset erasure | **Still present** — no DELETE route, no `delete_dataset` | **Ported** |
| D6 | Registry digest not verified before unpickling | **Already fixed, better than the review branch** — `verify_hashes=True`, checks both `pickle` and `keras` digests on load | Not ported |

Evidence per row:

- D1: `dataset_routes.py:176,192,208` contained `raise InvalidRequest(str(exc))`.
- D2: `grep -E '\bmode\b' backend/app/routes.py backend/app/services.py` → no matches.
- D3: `dataset_routes.py:68` bounds the field; Pydantic rejects `0.0` with 422.
- D4: `store.py` validated `safe_label` by regex and wrote to `ds_dir / safe_label`.
- D5: `grep 'def ' store.py` → no deletion function; routes were GET/POST only.
- D6: `model_registry.py:164` and `:199` compute and compare digests when
  `verify_hashes` is set.

## 4. Fixes ported

### D1 — error disclosure (adapted, not copied)

The Flask fix used a module-local helper. On FastAPI the boundary is `errors.py`, which
already documents that `internal` is "logged, never serialised". So:

- Added `errors.safe_detail(exc, fallback)` — returns the message when it is short and
  free of drive/UNC/POSIX paths, otherwise a generic fallback.
- The three call sites now pass `safe_detail(exc)` as the message **and** `internal=str(exc)`,
  so the operator still sees the real cause in the log while the client does not see a path.
- Deliberately **not** copied: the Flask `_public_runtime_message` name and its regex
  placement in `api/v1.py`, which does not exist here.

Actionable messages are preserved, e.g. "Model 'x' is not validated and cannot be
promoted" survives; `"Artifact missing at C:\secret\models\x.pkl"` becomes
"The request could not be completed."

### D4 — label allowlist

`DatasetStore.add_sample` now checks the label against `ALLOWED_LABELS` **before** any
detector call or filesystem write.

`ALLOWED_LABELS` is derived, not hard-coded:

```python
frozenset({g.label for g in VOCABULARY.values()} | set(CORE_LANDMARK_MAP))
```

**Measured here:** 41 labels = 26 letters + `space`/`del`/`nothing` + 12 core gestures.
Because it is derived from the shipped vocabularies it cannot drift from what the app
can actually predict.

Deviation from the review branch: that version imported `ASL_CNN_MAP` and
`LANDMARK_CORE_MAP`, which do not exist on `main`. Names were re-derived rather than
translated mechanically.

### D5 — dataset erasure

- `DatasetStore.delete_dataset()` — refuses the raw root, refuses anything outside it,
  returns `{deleted, files_removed}`.
- `DELETE /api/v1/dataset/{dataset_id}` — operator-gated, requires `?confirm=<dataset_id>`,
  maps `DatasetError` to the existing envelope.

Deviation: the review branch's `shutil.rmtree` guard used `is_relative_to` only; here the
explicit `target == self.raw_root` check is added as well, because deleting the raw root
would erase every dataset at once.

## 5. Fixes already resolved on `main` (not ported)

**D3.** The original defect was an *unbounded* gate that accepted `0.0`. Pydantic now
bounds it at `ge=0.1`. The residual — that `0.1` is a very weak floor for
auto-promotion — is a **policy question, not a defect**, and changing a validated schema
bound without owner sign-off would be scope creep. Recommendation: raise the floor to
`0.5` if auto-promotion is ever enabled in production.

**D6.** `main` verifies both the pickle and Keras digests at load time, which is stronger
than the review branch's `verify_artifact` (pickle only). Porting would have been a
regression.

**D2.** Obsolete. The architecture removed the `mode` concept; there is no whitelist to
make consistent.

## 6. Additional defect found and fixed during reconciliation

**Model-id collision in training.** `train_landmark.py` built ids from a
second-resolution timestamp:

```python
model_id = f"signary-landmark-ml-{dataset_id}-{stamp}"   # %Y%m%d-%H%M%S
```

Two runs starting within the same second produce the same id, and
`ModelRegistry.register_landmark_ml` rejects duplicates — so the second run fails with
"Model id already exists" instead of returning a model. This is **not test-only**: a
retry, a batch job, or two operators training concurrently hits it.

**Measured here:** the failure appeared as
`RegistryError: Model id 'signary-landmark-ml-bench_ds-20261205-091914' already exists`
on the first run of the suite against `main`, i.e. `main` was shipping a flaky test.

Fixed by appending `uuid.uuid4().hex[:6]` to the generated id.

## 7. New tests

`backend/tests/test_reconcile_hardening.py` — 20 cases:

| Class | Cases | Covers |
|---|---:|---|
| `TestSafeDetail` | 6 | Windows, POSIX and UNC redaction; actionable text preserved; length bound; empty message |
| `TestPromotionErrorDisclosure` | 2 | `/models/{id}/promote` and `/models/rollback` never return a path |
| `TestLabelAllowlist` | 4 | 41-label derivation; store rejects `banana`; no directory created on rejection; gate reachable over HTTP |
| `TestDatasetErasure` | 5 | confirmation required; wrong confirmation refused; erase + file count; 404 for missing; traversal identifiers refused |

The HTTP-level tests use a small `_Service` stub carrying a real `DatasetStore` and a
registry whose `promote()` raises a path-shaped `RegistryError`, so the disclosure path
is exercised end to end without loading MediaPipe.

## 8. Verification results

**Measured here**, using SIGN's own `.venv` (created from `backend/requirements.txt`):

```
$ cd backend && ..\.venv\Scripts\python.exe -m pytest -q -p no:warnings
........................................................................ [ 69%]
................................                                         [100%]
104 passed
run1 exit=0
```

Re-run immediately afterwards to prove the collision fix removed the flakiness:

```
104 passed
run2 exit=0
```

Compilation and import checks:

```
$ ..\.venv\Scripts\python.exe -m compileall -q backend\app     -> compile exit=0
$ ..\.venv\Scripts\python.exe -c "from app.main import create_app; from app.dataset.store import ALLOWED_LABELS"
imports OK; allowed labels: 41
```

**Frontend build: NOT executed.** `frontend/node_modules` is absent in this clone, so
`npm run build` was not run and no claim is made about it. The frontend declares
`vitest` with `test` → `vitest run`, but the test files were not enumerated or executed.

## 9. Remaining risks

| # | Risk | Severity | State |
|---|---|---|---|
| 1 | `asl_cnn` artefact still shipped; registry marks it `failed_evaluation` | High | Disclosed by the registry — good — but the mode is still selectable |
| 2 | Training runs synchronously inside the HTTP request | Medium | Open; no job queue |
| 3 | Per-sample erasure absent (dataset-level only) | Medium | Open |
| 4 | `split_image_directory` splits by random permutation → adjacent-frame leakage | Medium | Open; landmark path is group-aware |
| 5 | Thresholds uncalibrated | Medium | Open |
| 6 | `train_dataset` sync call can be used to occupy a worker | Medium | Open |
| 7 | No browser/webcam end-to-end verification | High (product claim) | Open |
| 8 | Dataset licensing unresolved | High (legal) | Open |
| 9 | `min_test_f1` floor of 0.1 is weak | Low | Documented, not changed |

Ranked by severity × feasibility: items 2/6 are one change (job queue) but architectural;
3 and 4 are small and self-contained; 5 needs labelled data; 7 needs a browser; 8 is
legal. Items 3 and 4 are the best next incremental targets — both are contained, testable
without hardware, and improve data integrity.

## 10. Recommended next milestone

1. **Per-sample erasure + `split_image_directory` de-leaking.** Small, testable, no
   hardware. Closes risks 3 and 4.
2. **Move training off the request thread** with a job record
   (`queued|running|succeeded|failed`) returning `202`. Closes 2 and 6 together.
3. **Browser end-to-end verification** of `/app` on a real webcam, then a transcript of
   the run. Until this exists the camera path is assumed, not verified.
4. **Reconcile the review branch's documentation.** `COMPARATIVE_ENGINEERING_ASSESSMENT.md`
   and `MODEL_VALIDATION_REPORT.md` describe the retired Flask baseline. Their model
   findings remain valid for the shared artefact; their architecture findings do not
   apply to `main` and must be marked superseded.

## 11. Preservation of the review branch

`feature/engineering-review` was **not** rewritten, reset, force-pushed, or merged. It
remains at `d9e3719` as historical evidence of the Flask-era review, and is deliberately
left divergent from `main`.
