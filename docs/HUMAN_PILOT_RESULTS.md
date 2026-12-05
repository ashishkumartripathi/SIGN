# HUMAN PILOT RESULTS

Date: 2026-12-05 · Base commit: `e085823`

## Status: NOT EXECUTED — zero participants, zero samples

This file is deliberately not empty: it records the *absence* of data, the reason, and
the exact schema to fill when consenting participants are available. An empty results
file invites someone to fill it in later with numbers of unknown provenance.

| Measure | Required | Achieved |
|---|---|---|
| Consenting participants | ≥ 3 | **0** |
| Signs captured | 19 | **0** |
| Repetitions per sign per participant | 5 | **0** |
| Genuine samples (3 × 19 × 5) | 285 | **0** |
| Lighting conditions | ≥ 2 | **0** |
| Camera distances | ≥ 2 | **0** |
| Negative (non-target) samples | required | **0** |
| No-hand frames | required | **0 human** |

## Why

- No human participants are available in this environment.
- No webcam device is attached to this session.
- No signer was engaged to verify the 19 definitions, so capturing now would produce a
  corpus labelled against unverified definitions — which cannot later be evaluated
  honestly (`MISSION_04_VOCABULARY_FEASIBILITY_MATRIX.md` §0).

The mission permits this outcome provided it is reported: *"If three participants are
unavailable, execute the protocol with the participants who genuinely consent and
clearly report the shortfall."* Zero consent → zero execution.

## What this file must never contain

A per-class precision/recall/F1 table filled from:
- the 26 public-corpus **letter** photographs,
- synthetic landmark builders,
- the failed CNN,
- or estimates.

Those inputs measure handshape geometry on unrelated images. Presenting them as
human pilot results for the 19 signs would be the exact fabrication the mission
prohibits.

## Separately measured, clearly different evidence

A **handshape probe** on 26 real photographs is reported in
`MISSION_04_HUMAN_VALIDATION_REPORT.md` §2. It is not a pilot: the images are public
corpus letter photographs, not consented recordings of the 19 signs. It is useful for
one conclusion only — that word labels fire on unrelated handshapes.

## Result schema — to be completed only with consented data

Once a pilot exists, fill this per class. Leave a row absent rather than estimated if
the class has no samples, and state the sample count next to every figure.

| Sign | n (genuine) | Correct | Incorrect | Precision | Recall | F1 | Top confusion | Rejection rate | False-recognition rate | Stability (consecutive) | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| S01 hello | — | — | — | — | — | — | — | — | — | — | — | — |
| S02 my_name_is | — | — | — | — | — | — | — | — | — | — | — | — |
| S03 thank_you | — | — | — | — | — | — | — | — | — | — | — | — |
| S04 yes | — | — | — | — | — | — | — | — | — | — | — | — |
| S05 no | — | — | — | — | — | — | — | — | — | — | — | — |
| S06 help | — | — | — | — | — | — | — | — | — | — | — | — |
| S07 i_love_you | — | — | — | — | — | — | — | — | — | — | — | — |
| S08 please | — | — | — | — | — | — | — | — | — | — | — | — |
| S09 sorry | — | — | — | — | — | — | — | — | — | — | — | — |
| S10 stop | — | — | — | — | — | — | — | — | — | — | — | — |
| S11 pain | — | — | — | — | — | — | — | — | — | — | — | — |
| S12 eat | — | — | — | — | — | — | — | — | — | — | — | — |
| S13 drink | — | — | — | — | — | — | — | — | — | — | — | — |
| S14 more | — | — | — | — | — | — | — | — | — | — | — | — |
| S15 bathroom | — | — | — | — | — | — | — | — | — | — | — | — |
| S16 how | — | — | — | — | — | — | — | — | — | — | — | — |
| S17 what | — | — | — | — | — | — | — | — | — | — | — | — |
| S18 where | — | — | — | — | — | — | — | — | — | — | — | — |
| S19 when | — | — | — | — | — | — | — | — | — | — | — | — |

Stratification required when filled: by participant, by lighting condition, by camera
distance, by hand (left/right where the sign permits), plus a separate negative-sample
and no-hand table.

## Aggregate accuracy

**Withheld.** Not zero — *not computable*. Publishing an aggregate over classes that
have no samples would violate the mission's own rule, and any number here would be
invented.

## Reproducible instructions for the human session

```powershell
# 1. Capture with consent (server returns 403 without consent_granted=true)
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
#    Open http://127.0.0.1:8000/app  →  Dataset Studio  →  grant consent per participant

# 2. Evaluate the consented manifest
cd backend
..\.venv\Scripts\python.exe -m training.evaluate_landmarks --dataset-dir <path-to-dataset>
```

The evaluator already enforces consent and refuses to run on an unconsented manifest
(`backend/training/evaluate_landmarks.py`, `require_consent=True`; covered by
`test_evaluation_workflow.py`).
