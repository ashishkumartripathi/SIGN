# Mission 04 — 19-Sign Vocabulary Feasibility Matrix

- **Branch**: `feature/mission-04-vocabulary-readiness` (base commit `e085823`)
- **Last updated**: 2026-12-05
- **Code Anchor**: [`REFERENCE_VOCABULARY_19`](../backend/app/vocabulary.py), [`CORE_LANDMARK_VOCABULARY`](../backend/app/vocabulary.py), exposed at `GET /api/v1/gestures?engine=landmark_core` (`referenceVocabulary19`).

---

## 1. Two Critical Scope Realities (Verified Before Assessing Labels)

1. **No authoritative reference media bundle exists in the repository**: No reference videos or photographs accompany the 19 target words (`Get-ChildItem` scan across `e085823` found zero dataset media). Each sign assessment below uses standard ASL citation production as an analytical baseline and therefore carries `SV = Signer Verification Required` until a qualified signer confirms whether ASL, ISL, or a regional dialect is intended.
2. **Shipped `landmark_core` classes are generic handshapes wearing English word aliases**: [`CORE_LANDMARK_VOCABULARY`](../backend/app/vocabulary.py) classifies `12` static finger-extension poses (`open_palm` → `HELLO`, `closed_fist` → `STOP`, `thumbs_up` → `YES`, `thumbs_down` → `NO`, `ok_sign` → `OK`, `pointing_index` → `ATTENTION`, etc.). Those handshape aliases are **not** genuine ASL/ISL signs for those concepts, and 4 of the 12 (`OK`, `PEACE`, `THREE`, `FOUR`) plus space control (`l_sign`) are outside the 19-target set.

---

## 2. Classification Legend

- **`Static`**: Identifiable from a single canonical frame of hand landmarks without motion.
- **`T` (Temporal)**: Requires trajectory, wrist articulation, oscillation, or multi-step sequence over time (`t0..tn`).
- **`2H` (Two Hands)**: Requires simultaneous extraction and relational geometry of both left and right hands.
- **`BC` (Body Context)**: Requires location/contact relative to face, chin, temple, mouth, or torso/chest anchors.
- **`PO` (Palm Orientation)**: Handshape alone is ambiguous without palm facing normal (e.g., inward vs outward vs palm-up).
- **`SV` (Signer Verification)**: Regional/dialect production confirmation required (`true` for all 19).

---

## 3. Complete 19-Sign Feasibility Matrix

| # | Reference ID | Target | Production Class | `T` | `2H` | `BC` | `PO` | `SV` | Shipped `landmark_core` Alias & Collision | Feasibility Verdict Today |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | `hello` | HELLO | Dynamic single-hand salute outward from temple | Yes | No | Yes | Yes | Yes | `open_palm` → `"HELLO"` | **Unsupported** (fires on any open palm; misses temple anchor & outward motion) |
| 02 | `my_name_is` | MY NAME IS | Multi-sign temporal phrase (chest tap + 2H H-tap) | Yes | Yes | Yes | Yes | Yes | None | **Unsupported** (needs sequence segmentation, torso anchor, two hands) |
| 03 | `thank_you` | THANK YOU | Dynamic flat hand forward/down from chin | Yes | No | Yes | Yes | Yes | `open_palm` (`stop`/`hello` overlap) | **Unsupported** (misses chin anchor and outward motion) |
| 04 | `yes` | YES | Dynamic S-fist nodding repeatedly at wrist | Yes | No | No | No | Yes | `thumbs_up` → `"YES"` (false alias!) | **Unsupported** (ASL uses nodding fist; `closed_fist` currently emits `STOP`, while `thumbs_up` emits `YES`) |
| 05 | `no` | NO | Dynamic index+middle snapping onto thumb | Yes | No | No | No | Yes | `thumbs_down` → `"NO"` (false alias!) | **Unsupported** (snap closure motion missing; `thumbs_down` emits `NO`) |
| 06 | `help` | HELP | Dynamic two-hand upward lift (fist on open palm) | Yes | Yes | No | Yes | Yes | None | **Unsupported** (`HandDetector` discards second hand; misses lift trajectory) |
| 07 | **`i_love_you`** | **I LOVE YOU** | **Static** single-hand (thumb + index + pinky extended) | **No** | **No** | **No** | **No** | Yes | **`i_love_you` → `"I LOVE YOU"`** | **Feasible Static** (only unambiguous static target; still requires human corpus validation) |
| 08 | `please` | PLEASE | Dynamic circular flat palm on chest | Yes | No | Yes | Yes | Yes | `open_palm` → `"HELLO"` | **Unsupported** (collides with `open_palm`; misses chest & circular motion) |
| 09 | `sorry` | SORRY | Dynamic circular S-fist on chest | Yes | No | Yes | Yes | Yes | `closed_fist` → `"STOP"` | **Unsupported** (collides with `closed_fist`; misses chest & circular motion) |
| 10 | `stop` | STOP | Static-leaning flat palm facing outward (or dynamic 2H chop) | Arguable / 2H variant | Optional | No | **Yes** | Yes | `open_palm` → **`"HELLO"`** | **Static w/ Orientation Caveat** (even static raised-palm `STOP` collides directly with `open_palm` emitting `"HELLO"`; 2H ASL chop is dynamic) |
| 11 | `pain` | PAIN | Dynamic two-hand twisting index fingers | Yes | Yes | Opt. | No | Yes | None | **Unsupported** (misses second hand & twist dynamics) |
| 12 | `eat` | EAT | Dynamic flattened-O tapping repeatedly to mouth | Yes | No | Yes | Yes | Yes | Partial pinch/fist overlap | **Unsupported** (misses mouth anchor & repeated inward tap) |
| 13 | `drink` | DRINK | Dynamic C-hand tilting toward mouth | Yes | No | Yes | Yes | Yes | None | **Unsupported** (misses C-hand shape model, mouth anchor, and tilt arc) |
| 14 | `more` | MORE | Dynamic two-hand flattened-O fingertips tapping | Yes | Yes | No | Yes | Yes | None | **Unsupported** (misses second hand & rhythmic contact detection) |
| 15 | `bathroom` | BATHROOM | Dynamic shaking initialized T-hand | Yes | No | No | No | Yes | None | **Unsupported** (misses T-hand distinction & oscillation dynamics) |
| 16 | `how` | HOW | Dynamic two-hand curved backs rotating outward | Yes | Yes | No | Yes | Yes | None | **Unsupported** (misses second hand & outward roll) |
| 17 | `what` | WHAT | Dynamic upturned open palms shaking laterally (1H/2H) | Yes | Yes (often) | No | Yes | Yes | `open_palm` → `"HELLO"` | **Unsupported** (misses palm-up orientation, lateral shake, second hand) |
| 18 | `where` | WHERE | Dynamic index finger wagging laterally | Yes | No | No | No | Yes | `pointing_index` → `"ATTENTION"` | **Unsupported** (fires `"ATTENTION"` on pointing; misses wag oscillation) |
| 19 | `when` | WHEN | Dynamic two-hand index circling other stationary index | Yes | Yes | No | No | Yes | None | **Unsupported** (misses second hand & circular orbit trajectory) |

---

## 4. Quantitative Readiness Tally

- **Unambiguously Feasible Static Today**: **`1 / 19`** (`i_love_you`)
- **Static-Leaning With Critical Collision / Orientation Caveat**: **`1 / 19`** (`stop` — collides with `open_palm`/`HELLO` and lacks 3D palm-normal or 2H chop support)
- **Unsupported by Current Single-Frame Single-Hand Architecture**: **`17 / 19`**
- **Requirement Breakdown Across All 19 Labels**:
  - Needs Temporal Sequence (`T`): **`17 / 19`** (`hello`, `my_name_is`, `thank_you`, `yes`, `no`, `help`, `please`, `sorry`, `pain`, `eat`, `drink`, `more`, `bathroom`, `how`, `what`, `where`, `when`)
  - Needs Two Hands (`2H`): **`7 / 19`** required or primary (`my_name_is`, `help`, `pain`, `more`, `how`, `what`, `when`; plus `stop` if two-handed chop variant)
  - Needs Body/Face Anchor Context (`BC`): **`6 / 19`** (`hello`, `my_name_is`, `thank_you`, `please`, `sorry`, `eat`, `drink` -> actually **`7 / 19`**! Look: `hello`, `my_name_is`, `thank_you`, `please`, `sorry`, `eat`, `drink` = **7**)
  - Needs Explicit Palm Orientation (`PO`): **`11 / 19`**
  - Needs Signer Verification (`SV`): **`19 / 19`**
