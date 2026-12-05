# RECOGNITION ARCHITECTURE GAP ANALYSIS

Date: 2026-12-05 · Base commit: `e085823`

Question: can the current architecture support the 19-sign target vocabulary, and if
not, what is the minimum honest extension?

Evidence tags: **Code-verified** (read from the named file) · **Measured here**
(command run in this repo) · **Reference (unverified)** (ASL production as commonly
described; not signer-confirmed).

---

## 1. What the architecture actually is

```
Browser camera (4 fps, ≤640 px JPEG)
      │  POST /api/v1/predict/frame   { image: dataURI }        ← one frame, no history
      ▼
FastAPI  routes.py → RecognitionService → EnginePool (2 engines)
      ▼
decode_rgb → HandDetector.detect (MediaPipe Tasks, IMAGE mode)
      │            max_hands=2, but `chosen = hands[best_idx]` ← ONE hand kept
      ▼
extract_landmark_features  (21 landmarks → normalised feature vector, palm-anchored)
      ▼
LandmarkCoreClassifier  (12 deterministic geometric rules; conf 0.62 / margin 0.14)
      ▼
{status, gesture{id,display}, confidence, margin, alternatives, hand{landmarks}} 
      ▼
Transcript stabilizer (3-frame window, 1.1 s cooldown, word-hold lock)
```

**Code-verified facts that bound what is possible:**

| Fact | Location |
|---|---|
| Request carries exactly one image | `schemas.py:19` (`FrameRequest`), `:51` (`ImageUrlRequest`) |
| No timestamp, no frame id, no previous-landmark field | `schemas.py` |
| Detector is told it may see 2 hands | `config.py:88` `max_hands: int = 2` |
| …but only the largest hand is kept; the other is dropped before features | `hand_detector.py:204-213` |
| Only 21 hand landmarks are extracted — no pose, no face | `landmark_features.py` |
| Classifier is a rule table, not a model | `landmark_classifier.py` |
| Rejection is confidence + margin, both static | `config.py`, `landmark_classifier.py` |

So the pipeline is: **one hand, one frame, handshape only**.

## 2. Gap per requirement class

| Requirement | Needed input | Present? | Gap size |
|---|---|---|---|
| Motion / trajectory | ≥5 consecutive frames with timestamps | **No** | Medium — client buffering + API sequence field + motion features |
| Two hands | Both hands' 21 landmarks + handedness | **No** (detected, then discarded) | Small–medium — stop discarding; extend features and rules |
| Body context (face, chest) | Pose landmarks or a face/chest anchor | **No** | Large — second model, wider framing, recalibration |
| Palm orientation | Signed normal vector / rotation relative to camera | **Partial** — `z` exists on 21 landmarks and features are palm-normalised, but the rules do not consume palm-facing direction | Small for some signs, large for STOP vs HELLO disambiguation |
| Signer-verified definitions | An authoritative production description per sign | **No** | Non-technical blocker; gates all data collection |

## 3. Why two hands are currently impossible (concrete)

`hand_detector.detect()` scores candidate hands and keeps one:

```python
best_idx, best_score = 0, -1.0
...
chosen = hands[best_idx]
```

The second hand's landmarks never reach `extract_landmark_features`, so **no two-handed
sign can be represented at all** — not with low confidence, not as `uncertain`. The
output schema has one `hand` object with one landmark list. This is a structural limit,
not a tuning problem.

## 4. Why motion is currently impossible (concrete)

There is no state between requests. Each call is stateless by design (Mission 03 chose
IMAGE mode deliberately for camera/upload parity). The client sends a fresh JPEG every
~250 ms and receives an independent verdict. `transcript.ts` stabilises *decisions*, not
*motion*: it counts how many consecutive frames agree, which is exactly the opposite of
what a moving sign needs (a moving sign deliberately does not agree frame to frame).

**A word-gesture lock makes this worse for dynamic signs:** `requireReleaseForWords`
holds a word until the hand leaves the frame, so a sign that moves would either lock
prematurely or never commit.

## 5. What must NOT be done

- Do not add the 19 words as `landmark_core` classes keyed on handshape. That is what
  produced the current situation: `HELLO` on any open palm, `STOP` on any fist.
- Do not "fix" 17 signs by widening confidence gates. The failure is missing
  information, not a conservative threshold.
- Do not promote `signary-cnn-v1`. It remains at chance (`AI_MODEL_CARD.md` §3).
- Do not claim temporal recognition until a sequence model exists and has been
  evaluated on consented data.

## 6. Minimum viable extension (proposal, not implemented)

Sequenced so each step is independently verifiable and useful on its own.

**E1 — Two-hand support (smallest real win).**
Keep both hands. Extend the output to `hands: [...]`, features to a fixed
left/right slot pair (zero-filled when absent), and rules to consume inter-hand
distance and relative angle. Two-handed signs then fail *closed* (explicit
`needs_second_hand`) instead of silently mis-firing on one hand.
Effort: ~1–2 days. Unlocks: S06, S11, S14, S16, S19 (with E2).

**E2 — Temporal window.**
Client keeps a 15-frame ring buffer of landmarks (≈1 s at 15 fps capture, or ~4 s at
4 fps — capture rate must rise). New endpoint `POST /api/v1/predict/sequence`.
Features: displacement, direction histogram, periodicity (autocorrelation peak),
start/end handshape. Classifier: start with a small decision tree over motion features
before any deep model — it is debuggable and needs little data.
Effort: ~3–5 days. Unlocks: S01, S03, S04, S05, S15, S17, S18.

**E3 — Body anchor.**
Add MediaPipe Pose (or Face Mesh) for nose/mouth/shoulder positions; express the hand
relative to those anchors instead of the frame. Requires a framing guide in the UI
("shoulders in view").
Effort: ~3–5 days. Unlocks: S08, S09, S12, S13 and improves S01/S03.

**E4 — Vocabulary contract.**
A versioned, signer-reviewed definition file: id, production description, hands,
motion, orientation, anchor, one reference photo/video per sign. Everything in E1–E3
depends on it, because a corpus captured against unverified definitions cannot be
evaluated.

**E5 — Calibration.**
Only after E1–E4 and a consented corpus: sweep confidence × margin on validation data
and record the operating point. Do not touch thresholds before this.

## 7. Recommendation

**C — a temporal and multi-hand architecture is necessary for meaningful support of the
19-sign vocabulary.**

Evidence:

1. **17 of 19** targets require motion, two hands, or body context
   (`MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md` §4). Only S07 is genuinely static.
2. The current API cannot carry a sequence and the detector discards the second hand
   (§3, §4) — so those 17 cannot be represented at any confidence.
3. The engine's existing word labels are handshape aliases. Measured on 26 real
   photographs, a fist emits `STOP` and a thumb-up emits `YES`
   (`MISSION_04_HUMAN_VALIDATION_REPORT.md` §2.2). Adding more words to the same rule
   table would multiply the same error, not fix it.

Qualification — the mission offers option **A** ("reliably support a defined subset").
That is defensible **only** for the subset {S07} and, with an orientation feature, S10.
A product claiming "Signary recognises I LOVE YOU" is honest; one claiming four of the
19 on handshape aliases is not.

So: **A for a 1-sign advertised subset today; C to make the remaining 18 real.**

## 8. Ranked next tasks

| Rank | Task | Feasibility | Impact | Depends on |
|---:|---|---|---|---|
| 1 | Signer-reviewed 19-sign definition file (E4) | High (non-technical) | Unblocks everything; prevents wasted corpus | — |
| 2 | Consented pilot of S07 + S10 only, evaluated with `evaluate_landmarks` | High — 2 classes, existing tooling | First real human accuracy figure | E4 (partial) |
| 3 | E1 two-hand support | Medium | Makes 5 two-handed signs representable | E4 |
| 4 | E2 temporal window + motion features | Medium | Makes 7 dynamic signs representable | E1 recommended first |
| 5 | Threshold calibration on consented data | Medium | Turns "recognised" into a meaningful claim | #2 |
| 6 | E3 body anchors | Low–medium | 4 face/chest signs | E4 |

Do **not** start with E2/E3 before #1: capturing against unverified definitions produces
a corpus that must be thrown away, which is the single most expensive mistake available
here.
