# MISSION 04 — Human Validation Report

Date: 2026-12-05 · Base commit: `e085823` · Branch: `mission-04/human-validation`

## 1. Headline

**No human validation was performed. Zero participants. Zero consented samples were
collected.** This is stated first because it is the most important fact in the report,
and because the mission explicitly forbids the alternatives.

| Target | Actual |
|---|---|
| 3 participants | **0** |
| 19 signs × 5 repetitions × 3 participants = 285 samples | **0** |
| Two lighting conditions | **0** |
| Two distances | **0** |
| Negative + no-hand samples | **0 human** (a no-hand path was exercised separately, §6) |
| Human-reported accuracy / P / R / F1 | **Not computed — there is no data to compute them from** |

I cannot recruit, cannot record, and will not invent. Any accuracy figure attributed to
human signers in this mission would be fabricated. Mission 03 reached the same
conclusion (`RECOGNITION_RELIABILITY_REPORT.md` §1: *"Real-world accuracy … Not
validated (Outstanding)… Zero recorded multi-participant human corpus exists"*), and
nothing in this mission changed that.

## 2. What *was* measured, and with what provenance

Everything below is from **public-corpus photographs already cached on this machine**,
not from recruited participants. They are single frames of ASL *letters*, not of the 19
target words.

- Source: `Marxulia/asl_sign_languages_alphabets_v03` (HuggingFace), 26 images, one per
  letter, downloaded during earlier work and cached locally.
- **Not** consented human pilot data for this project. **Not** the 19 vocabulary items.
- Licence: **not declared** by the dataset (`DATASET_DOCUMENTATION.md` §3).

Path exercised: `POST /api/v1/predict/frame` on the real FastAPI app with the real
`landmark_core` engine, warm-up excluded. Raw rows:
`docs/mission04_raw/latency_probe.json`.

### 2.1 Result

| Status | Count | Share |
|---|---:|---:|
| `recognized` | 16 | 61.5% |
| `uncertain` | 5 | 19.2% |
| `unknown` | 2 | 7.7% |
| `no_hand` | 3 | 11.5% |

Emitted words: `STOP` ×5, `HELLO` ×2, `YES` ×2, `FOUR`, `OK`, `THREE`, `ATTENTION`
(7 word classes), plus 3 space-control outputs and 7 non-emissions.

### 2.2 The finding that matters

These are photographs of **letters A–Z**. The engine answered with **words**:

| Image | Truth | Emitted | Confidence |
|---|---|---|---|
| `A_000041.jpg` | letter A | **YES** | 0.965 |
| `E_001713.jpg` | letter E | **STOP** | 0.977 |
| `C_000877.jpg` | letter C | **HELLO** | 0.977 |
| `B_000459.jpg` | letter B | **FOUR** | 0.978 |
| `F_002131.jpg` | letter F | **OK** | 0.980 |

A closed fist is a fist; ASL `A`, `E`, `M`, `S`, `T` are all fists, and the engine
emits `STOP` for each. The classifier is measuring finger-extension geometry. The word
is a label attached to a handshape, not a recognition of a sign.

**Implication for the 19-sign mission:** high confidence here means "this handshape
matches the `closed_fist` rule well", **not** "the user signed STOP". Reporting 61.5%
`recognized` as accuracy would be actively misleading, so no accuracy figure is
reported.

### 2.3 Detector reliability

3 of 26 photographs (N, R, Z) produced `no_hand`: a real hand was present and MediaPipe
returned no landmarks. That is an **11.5% detector miss** on real images and is a
ceiling on everything downstream — a sign that is never detected can never be
classified. Not corrected here: adjusting detection confidence to chase these three
images would be arbitrary tuning, which the mission forbids.

### 2.4 Hand-present latency

**Measured here.** Mission 03 measured empty-frame detection; this is the hand-present
path.

| Metric | Value |
|---|---|
| Samples | 26 (hand present in 23, absent in 3) |
| p50 | **175.1 ms** |
| p95 | **216.8 ms** |
| min / max | 95.8 / 226.2 ms |
| `no_hand` frames (3) | 95.8–116.5 ms |

Scope: in-process `TestClient`, so it includes JSON parse, base64 decode, MediaPipe
detection, feature extraction, classification and response serialisation. It **excludes**
browser JPEG encode, TCP, and rendering. Treat it as a floor, not the user-perceived
number.

Against the 4 fps client loop (250 ms budget), p95 of 216.8 ms leaves almost no
headroom once network and encode are added — a genuine scheduling risk, not a
theoretical one.

## 3. Why the pilot cannot run in this session

| Requirement | Blocker |
|---|---|
| Consenting participants | None available; no human in the environment |
| Webcam | No camera device attached to this session |
| Signer for definition review | None engaged |

The mission's own rule applies: *"If three participants are unavailable, execute the
protocol with the participants who genuinely consent and clearly report the shortfall."*
Zero consent → zero execution → this report.

## 4. What is ready for a human session

Existing and verified (Mission 03): consented capture (`DatasetStore`, 403 without
consent), manifest with `subject_id`/`session_id`/`image_sha256`, duplicate detection,
and `python -m training.evaluate_landmarks` computing P/R/F1, confusion matrix,
rejection and false-accept rates, consecutive stability, and p50/p95 latency
(`backend/tests/test_evaluation_workflow.py`).

**One gap blocks the 19-sign pilot specifically:** the evaluator expects labels that
exist in the vocabulary. Only `i_love_you` of the 19 is a current class. Running the
pilot as specified would produce 18 classes with zero genuine samples — which the
mission correctly forbids aggregating. The evaluator must first be able to record
"target sign attempted" **separately from** "classifier class", so that misses against
unsupported signs are counted as misses rather than dropped.

## 5. Procedure to execute when humans are available

1. **Consent first.** Written, per-participant, revocable; capture returns 403 without
   `consent_granted=true`. Record participant id, session id, date, lighting, distance.
2. **Fix the vocabulary question before capturing.** Obtain a qualified signer's written
   production description for each of the 19 signs. Do not capture against unverified
   definitions — it would produce a corpus that cannot be evaluated.
3. Capture 19 signs × 5 repetitions × ≥3 participants, both hands where the sign
   permits, ≥2 lighting conditions, ≥2 distances, plus negative and no-hand samples.
4. Run:
   ```
   cd backend
   ..\.venv\Scripts\python.exe -m training.evaluate_landmarks --dataset-dir <path>
   ```
5. Report per-class P/R/F1, confusion, rejection rate, false-accept rate, stability and
   latency, **stratified by participant, lighting and distance**.
6. Publish no aggregate accuracy unless every reported class has ≥ 1 genuine sample;
   state the count per class.

## 6. Separation of evidence (mandatory)

| Category | Present in this mission? |
|---|---|
| Synthetic unit tests | Yes — the 98-test suite; landmark builders are synthetic |
| Public-corpus photographs (letters) | Yes — §2, provenance stated |
| Consented human pilot for the 19 signs | **No** |
| Unverified/inferred statements | Yes — all sign definitions (`MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md` §0) |

Nothing in §2 may be presented as human validation of the 19-sign vocabulary.
