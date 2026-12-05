# MISSION 04 — 19-Sign Vocabulary Feasibility Matrix

Date: 2026-12-05 · Base commit: `e085823` · Branch: `mission-04/human-validation`

## 0. Evidence labels

| Tag | Meaning |
|---|---|
| **Measured here** | Command executed against this repository; output quoted. |
| **Code-verified** | Read directly from the named file; no runtime claim. |
| **Reference (unverified)** | Standard ASL production as commonly described. **Not** confirmed by a qualified signer, and **not** confirmed against the project's reference image, which is absent (§1). |
| **Unverified** | Not checkable here. |

## 1. Two blocking gaps in the mission inputs

**1.1 The reference image is not present.** A workspace-wide search for image files
returns nothing:

```
$ Get-ChildItem -Recurse -File -Include *.png,*.jpg,*.jpeg,*.webp | (excluding node_modules, .venv, .git)
(no results)
```

Every sign definition below therefore rests on general ASL knowledge, not on the
project's own reference. If the intended vocabulary is **ISL (Indian Sign Language)**,
several definitions differ and every row must be re-reviewed by a qualified ISL signer.
**No row in this matrix should be treated as a verified sign definition.**

**1.2 "19 words" is not a handshape inventory.** The 12 shipped `landmark_core`
classes are generic handshapes with English words attached
(`backend/app/vocabulary.py:305-426`, code-verified):

| Class id | Shipped label | `display` (emitted text) |
|---|---|---|
| `open_palm` | Open Palm | **HELLO** |
| `closed_fist` | Closed Fist | **STOP** |
| `thumbs_up` | Thumbs Up | **YES** |
| `thumbs_down` | Thumbs Down | **NO** |
| `ok_sign` | OK Sign | **OK** |
| `peace_sign` | Peace / Two | **PEACE** |
| `pointing_index` | Pointing Index | **ATTENTION** |
| `three_fingers` | Three Fingers | **THREE** |
| `four_fingers` | Four Fingers | **FOUR** |
| `i_love_you` | ILY Sign | **I LOVE YOU** |
| `call_me` | Call / Shaka | **CALL** |
| `l_sign` | L Shape | (space) |

So `HELLO` is emitted for *any* open palm, `STOP` for *any* fist, `YES` for *any*
thumb-up. These are handshape aliases wearing word labels. **They are not the ASL/ISL
signs of the same name**, and 4 of the 12 (`OK`, `PEACE`, `THREE`, `FOUR`) are not
among the 19 targets at all.

**Measured here** — a letter-A photograph (closed fist, thumb alongside) is emitted as
`YES` at confidence 0.965, and letters E/J/M/S/T (all fists) are emitted as `STOP`
(`docs/mission04_raw/latency_probe.json`, 26 real photographs). The engine is
classifying finger-extension geometry and printing an unrelated English word.

## 2. Feasibility categories

`FS` FEASIBLE_STATIC · `T` REQUIRES_TEMPORAL · `2H` REQUIRES_TWO_HANDS ·
`BC` REQUIRES_BODY_CONTEXT · `SV` REQUIRES_SIGNER_VERIFICATION ·
`NF` NOT_FEASIBLE_CURRENT_PIPELINE (given the requirements also listed)

A sign carries multiple requirements. `SV` is applied to **all 19** because the
reference image is missing; it is omitted from the per-row list only to keep the table
readable, and it is stated once here.

## 3. The matrix

Latency figures in the "pipeline" column are **measured here**: hand-present p50
175.1 ms / p95 216.8 ms over 26 real photographs (`latency_probe.json`).

| ID | Target | Handshape vs dynamic | Hands | Key requirement | Verdict | Shipped class that would fire | Consequence today |
|---|---|---|---|---|---|---|---|
| S01 | hello | **Dynamic** — flat hand from temple outward | 1 | Palm near face, outward motion, palm orientation inward | `T BC NF` | `open_palm` → **"HELLO"** | Static approximation only. A resting open palm also emits HELLO. Motion and temple anchor are not observable. |
| S02 | my_name_is | **Multi-sign phrase** (MY + NAME + IS) | 2 | Chest contact, two-hand double tap, sequence of ≥3 units | `T 2H BC NF` | none | Not representable. The engine emits one word per frame; a phrase requires segmentation and sequencing that do not exist. |
| S03 | thank_you | **Dynamic** — fingertips from chin, outward/down | 1 | Chin anchor, motion away from face | `T BC NF` | none | Not representable. |
| S04 | yes | **Dynamic** — fist articulates at the wrist | 1 | Small rotational motion of a fist | `T NF` | `closed_fist` → "STOP"; `thumbs_up` → **"YES"** | The label `YES` fires on a *thumb-up*, which is not the ASL sign. Fist nod is invisible to a single frame. |
| S05 | no | **Dynamic** — index+middle tap the thumb | 1 | Small closing motion | `T NF` | `thumbs_down` → **"NO"** | `NO` fires on a *thumb-down*, which is not the ASL sign. |
| S06 | help | **Two-handed** — fist on flat palm, both rise | 2 | Both hands, contact, upward motion | `T 2H NF` | none | Second hand is discarded before classification (§4.1), so the sign cannot form. |
| S07 | i_love_you | **Static** — thumb, index, pinky extended | 1 | Handshape only; palm orientation tolerant | **`FS`** | `i_love_you` → "I LOVE YOU" | **The only target whose production is genuinely static.** Label and handshape agree. |
| S08 | please | **Dynamic** — flat palm circles on chest | 1 | Chest contact, circular motion | `T BC NF` | `open_palm` → "HELLO" | Fires HELLO for any flat palm; motion absent. |
| S09 | sorry | **Dynamic** — A-fist circles on chest | 1 | Chest contact, circular motion | `T BC NF` | `closed_fist` → "STOP" | Fires STOP for any fist. |
| S10 | stop | **Static-leaning** — flat palm, fingers up, facing away | 1 | Palm *facing away* from signer; often one hand raised | `FS` (orientation caveat) | `open_palm` → "HELLO" | Same handshape as HELLO-as-shipped; palm-facing direction is not a discriminating feature. Emitting "HELLO" for STOP is a **wrong-word** outcome, not just a miss. |
| S11 | pain | **Two-handed** — both index fingers point at each other, twist | 2 | Both hands, proximity, twisting | `T 2H NF` | none | Not representable. |
| S12 | eat | **Dynamic** — flattened-O to mouth, repeated | 1 | Mouth anchor, repeated motion | `T BC NF` | `ok_sign` → "OK" | A static pinch emits OK; the mouth anchor and repetition are missing. |
| S13 | drink | **Dynamic** — C-hand to mouth, tilt | 1 | Mouth anchor, orientation change | `T BC NF` | none | Not representable. |
| S14 | more | **Two-handed** — both flattened-O hands tap together | 2 | Both hands, symmetric contact | `T 2H NF` | none | Not representable. |
| S15 | bathroom | **Dynamic** — initialized/shaking hand | 1 | Oscillation | `T SV NF` | none | Not representable. Definition also varies by region; needs signer confirmation. |
| S16 | how | **Two-handed** — back-to-back hands roll outward | 2 | Both hands, contact, orientation change | `T 2H NF` | none | Not representable. |
| S17 | what | **Dynamic** — open palms up, side to side | 1–2 | Orientation (palms up), lateral motion | `T NF` | `open_palm` → "HELLO" | Fires HELLO for any flat palm. |
| S18 | where | **Dynamic** — index raised, wags side to side | 1 | Lateral oscillation | `T NF` | `pointing_index` → "ATTENTION" | Fires ATTENTION for any point. |
| S19 | when | **Two-handed** — index circles the other index | 2 | Both hands, circular motion | `T 2H NF` | none | Not representable. |

## 4. Tally

| Verdict | Count | Signs |
|---|---:|---|
| `FEASIBLE_STATIC` (handshape genuinely conveys the sign) | **1** | S07 |
| `FEASIBLE_STATIC` with a real caveat (orientation not modelled) | 1 | S10 |
| Requires temporal / two-handed / body context | **17** | S01–S06, S08–S09, S11–S19 |

**Of the 19 targets, 1 is genuinely supported by the current pipeline (S07
`i_love_you`), 1 is arguable (S10 `stop`, same handshape as the shipped `HELLO`), and
17 need architecture that does not exist.**

## 5. Why each requirement fails today

| Requirement | Mechanism | Status |
|---|---|---|
| Motion | `FrameRequest` and `ImageUrlRequest` carry **one** image; no sequence, no timestamp, no prior-frame state (`schemas.py:19,51`, code-verified) | Absent |
| Two hands | Detector is configured `max_hands=2` but **selects one** (`hand_detector.py:213 chosen = hands[best_idx]`); the other hand's landmarks are discarded before features are computed | Absent |
| Body context | No pose/face landmarks are extracted; only 21 hand landmarks exist | Absent |
| Signer verification | Reference image absent; no signer engaged | Absent |

## 6. What must not be claimed

- That Signary recognises 19 signs. It recognises **12 handshape classes**, one of
  which corresponds to a target sign.
- That `HELLO`/`STOP`/`YES`/`NO` output is ASL recognition. It is a handshape alias.
- That the 19 labels are a verified ISL vocabulary. They are the *project's reference
  list* and remain unverified against any authoritative source.

## 7. Minimum work per requirement class

| Class | Minimum extension |
|---|---|
| `T` (motion) | Client keeps a short landmark ring buffer (10–15 frames ≈ 1–1.5 s), server accepts a sequence, motion features (trajectory direction, displacement, periodicity) are added. |
| `2H` | Detector returns **both** hands; features concatenate left+right with handedness; rules gain inter-hand distance/angle; a two-hand sign fails closed when only one hand is visible. |
| `BC` | Add pose landmarks (shoulders, nose, mouth) to locate the hand relative to face/chest; requires a second MediaPipe task and a wider framing guide. |
| `SV` | A qualified signer reviews each of the 19 definitions and records production descriptions; store as a versioned vocabulary artifact. |

See `docs/RECOGNITION_ARCHITECTURE_GAP_ANALYSIS.md` for effort and sequencing.
