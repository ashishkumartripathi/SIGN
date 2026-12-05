# Mission 04 — Human Dataset Protocol (19-Sign & Static Baseline)

- **Branch**: `feature/mission-04-vocabulary-readiness` (base `e085823`)
- **Last updated**: 2026-12-05
- **Related tooling**: [`backend/app/dataset/store.py`](../backend/app/dataset/store.py), [`backend/training/split_dataset.py`](../backend/training/split_dataset.py), [`REAL_WORLD_EVALUATION_PROTOCOL.md`](REAL_WORLD_EVALUATION_PROTOCOL.md)

---

## 1. Consent, Privacy, and Governance (Non-Negotiable)

1. **Disabled by default**: Data capture endpoints (`/api/v1/dataset/*`) remain disabled (`SIGNARY_ENABLE_DATA_CAPTURE=false`) on standard app deployments and enforce `require_operator_access` (`SIGNARY_OPERATOR_TOKEN` bearer token when non-loopback).
2. **Explicit written/recorded consent per participant**: Every sample record in `manifest.jsonl` requires `consent_granted: true` (`403 consent_required` enforced server-side in `DatasetStore.add_sample()` and verified in `evaluate_consented_dataset()`).
3. **Revocation & local custody**: Participants receive an opaque pseudonymous `subject_id` (e.g., `p01`..`p20`), never real names or emails inside `manifest.jsonl`. Raw images and manifests live under git-ignored `backend/data/` and are never committed or pushed to GitHub.
4. **Sign Language Dialect Verification (`SV`)**: Prior to recording dynamic signs, a qualified signer reviews and signs off on a written + video reference specification (`ASL` vs `ISL` / regional dialect) for all 19 target labels.

---

## 2. Corpus Design & Minimum Collection Quotas

| Dimension | Minimum Pilot Target (Phase A — Feasibility Check) | Target Training/Validation Corpus (Phase B — Generalizable Models) |
|---|---|---|
| **Participants (`subject_id`)** | ≥ `5` diverse signers | ≥ `15–20` distinct signers (varied skin tones, hand proportions, ages) |
| **Handedness** | ≥ `35%` non-dominant / Left-hand samples per class | Balanced Left & Right dominant + explicit two-handed (`2H`) clips |
| **Lighting (`lighting`)** | `bright`, `indoor_mixed`, `low_light` | ≥ `4` conditions incl. mild backlight & warm indoor shadow |
| **Background (`background`)** | `plain`, `cluttered`, `skin_tone_backdrop` | Mixed domestic/office backgrounds (no chroma-key green screen) |
| **Camera Distance / Tilt (`distance_tag`)** | `near`, `medium`, `far`, `tilted_30deg` | Framed to keep torso + head/chin + hands visible (`~0.7m–1.4m` for `BC` signs) |
| **Out-of-Vocabulary Negatives** | `__unknown__` (relaxed rest, transitional waves, unsupported letters like `U`, `R`, fist-with-side-thumb) + `__no_hand__` | Continuous unscripted background signing / rest transitions (`≥ 20%` of total frames) |

---

## 3. Clip & Temporal Sequence Schema (Extending Existing Static Schema)

Static validation works cleanly on single frames for `i_love_you` using existing [`DatasetStore`](../backend/app/dataset/store.py) metadata (`sample_id`, `subject_id`, `session_id`, `handedness`, `consent_granted`, `lighting`, `background`, `distance_tag`, `aspect_ratio`). To support the **17 temporal signs**, capture tooling must evolve along one clean sequence schema:

```json
{
  "clip_id": "p04_sess2_thank_you_003",
  "subject_id": "p04",
  "session_id": "sess2",
  "consent_granted": true,
  "vocabulary_standard": "ASL_ref_v1_verified",
  "label": "thank_you",
  "dominant_hand": "Right",
  "hands_required": 1,
  "lighting": "indoor_mixed",
  "background": "cluttered",
  "distance_tag": "upper_torso_medium",
  "fps": 15,
  "frame_count": 24,
  "landmarks_sequence_path": "clips/thank_you/p04_sess2_thank_you_003.npz"
}
```

- **Framing guidance for Body-Anchored (`BC`) signs**: Unlike static fingerspelling (hand-only zoom), signs anchored at the temple (`hello`), chin (`thank_you`), mouth (`eat`, `drink`), or chest (`please`, `sorry`, `my_name_is`) must record the signer from waist/chest up (`16:9` horizontal framing centered cleanly on shoulders + head).
- **Duplicate defense**: Retain SHA-256 frame digest + sequence cosine/L2 similarity checks so static holds do not flood class counts with near-identical stills.

---

## 4. Participant-Independent Split Discipline

Implemented in [`backend/training/split_dataset.py`](../backend/training/split_dataset.py) (`group_by="subject"`):
- Splits are strictly grouped by **`subject_id`** whenever `>= 3` participants exist (`subject_group_shuffle_split`), ensuring a participant in `test` has **zero** frames or clips in `train` or `val`.
- Recommended ratio: **60% Train / 20% Validation / 20% Held-Out Test** (minimum `3–4` held-out unseen test participants in Phase B; Leave-One-Subject-Out CV on small Phase A pilots).
