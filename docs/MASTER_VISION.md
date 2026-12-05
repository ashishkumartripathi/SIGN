# MASTER VISION — Signary

## Vision

Fingerspelling is the part of a signed language that is easiest to produce and
hardest to read. It fills the gaps — names, acronyms, technical terms — and it is
where hearing people most often fall out of a conversation.

Signary is a browser-based recogniser for static fingerspelling handshapes. It turns
a hand into a character, characters into editable text, and states its uncertainty
instead of hiding it.

## Mission

1. Recognise a **closed, documented vocabulary** of static handshapes reliably enough
   to be useful.
2. Be **honest about confidence** — refuse to answer rather than guess.
3. Run **entirely locally** on open-source components, with no paid API in the
   recognition path and no uploaded image retained.
4. Be a **product**, not a demo: one identity, one design system, one API, tests,
   provenance and documentation.

## What this is not

- Not a sign-language translator. No grammar, syntax, spatial reference, non-manual
  markers or motion. The output is a letter sequence.
- Not an assistive or medical device, and not certified for emergency use.
- Not a claim of completeness. 26 letters plus three controls.

## Target users

| User | Need |
|---|---|
| Deaf and hard-of-hearing signers | A quick way to render a fingerspelled name as text for someone who cannot read it |
| Hearing people learning ASL | Feedback on whether their handshape matches the letter, with a visible confidence |
| Developers and researchers | A clean reference implementation: real inference, measured metrics, honest model card |
| The project owner | A credible foundation for later commercialisation |

## Scope of the initial product

**In:** static A–Z fingerspelling; single hand; camera and image upload through one
pipeline; confidence and rejection; editable transcript; session history; a landing
site that explains the product and its limits.

**Out (deliberately):** motion letters as a temporal model, two-handed signs, word or
sentence-level translation, other sign languages' alphabets, cloud inference,
accounts, persistence of user text.

## Product principles

1. **Accessibility before gimmicks.** Every animation has a static fallback and a
   reduced-motion path.
2. **Actual recognition before visual simulation.** No scripted result may ever be
   rendered as a prediction. The original repository violated this; it is a
   non-negotiable here.
3. **Reliability before feature count.** A documented 26-letter vocabulary that works
   beats 100 gestures that half-work.
4. **Transparency about AI behaviour.** Confidence, margin, alternatives and rejection
   reasons are all visible.
5. **Measurable performance.** Claims come from `training/evaluate.py` output, not
   from optimism.

## Definition of done for the flagship release

- [x] Independent identity, design system, landing site, separate application route
- [x] Single recognition pipeline serving both camera and upload
- [x] Rejection semantics with five distinguishable states
- [x] Versioned API, typed validation, bounded uploads, structured logs
- [x] Repaired training/evaluation tooling with leakage-resistant splitting
- [x] Model registry with hash verification and provenance
- [x] 67 backend tests, 12 frontend tests, clean type check and build
- [ ] **A model that beats chance** ← current blocker
- [ ] Browser end-to-end verification on a real webcam
- [ ] Threshold calibration on validation data

The unchecked boxes are the honest state of the product. `AI_MODEL_CARD.md` §9 and
`TESTING_REPORT.md` §6 record them.

## Success measures

| Measure | Target | Current |
|---|---|---|
| Top-1 accuracy, held-out corpus | ≥ 85% | 3.85% |
| False acceptance on hand-free photographs | ≤ 2% | not measured |
| p95 round-trip latency | ≤ 250 ms | not measured |
| Rejection correctly reported | 100% of uncertain cases flagged | implemented, uncalibrated |
| Uptime of health endpoint under load | 100% | not measured |
