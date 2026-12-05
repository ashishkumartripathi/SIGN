# PRODUCT REQUIREMENTS

Status legend: **implemented** · **partial** · **blocked**

## 1. Functional — landing site (`/`)

| # | Requirement | Status |
|---|---|---|
| F1.1 | Distinctive hero with headline, description, primary CTA "Launch application", secondary CTA "Explore features" | implemented |
| F1.2 | 3D experience supporting the narrative, with graceful fallback | implemented (WebGL + SVG fallback; not visually reviewed) |
| F1.3 | Problem, solution, how-it-works, features, technology, limitations, final CTA, footer sections | implemented |
| F1.4 | Interactive demonstration using real functionality, labelled if illustrative | implemented (live API demo; the static transcript card is labelled "Illustration") |
| F1.5 | Navigation to the application through a configurable route | implemented (`/app`) |
| F1.6 | Light theme, responsive 360 px → 1440 px+, accessible contrast | implemented (contrast not formally audited) |
| F1.7 | Reduced-motion and no-WebGL fallbacks | implemented |
| F1.8 | No fabricated accuracy figures in marketing copy | implemented — the landing page quotes no metric |

## 2. Functional — recognition application (`/app`)

| # | Requirement | Status |
|---|---|---|
| F2.1 | Camera activation / deactivation with permission handling | implemented (branches not exercised on a real device) |
| F2.2 | Live preview with landmark overlay from server response | implemented |
| F2.3 | Real inference on throttled frames (no simulation) | implemented — 4 fps, one in-flight request |
| F2.4 | Image upload through the same pipeline | implemented |
| F2.5 | Recognised gesture, confidence, margin, alternatives | implemented |
| F2.6 | Distinguish no-camera / no-hand / detected / recognised / uncertain / unsupported / error | implemented (five recognition states + transport errors) |
| F2.7 | Text output, editable, clear, undo, copy, speak | implemented |
| F2.8 | Stability window and repeat suppression | implemented (3 frames, 1.1 s cooldown) |
| F2.9 | Session history of committed characters | implemented |
| F2.10 | Responsive layout | implemented |
| F2.11 | Keyboard accessible, screen-reader announcements for commits | implemented (sr-only live region) |

## 3. AI / computer vision

| # | Requirement | Status |
|---|---|---|
| A1 | MediaPipe hand detection with 21 landmarks | implemented (Tasks API; legacy fallback) |
| A2 | Handle no hand, multiple hands, invalid landmarks | implemented (highest-scoring hand used; malformed matrices discarded) |
| A3 | Landmark-driven crop before classification | implemented |
| A4 | Image-based classifier reused and measured | implemented — **measured at 3.85%, unusable** |
| A5 | Landmark-based classifier evaluated | **not implemented** (`training/train_landmarks.py` absent) |
| A6 | Documented vocabulary with per-gesture metadata | implemented |
| A7 | Rejection: confidence, margin, rest class, small hand | implemented |
| A8 | Threshold selection on validation data | **blocked** on a usable model; `calibrate.py` absent |
| A9 | Measured accuracy, per-class metrics, confusion matrix, latency | harness implemented; metrics computed for v1 (§`TESTING_REPORT.md`) |
| A10 | Leakage-resistant splits | implemented (grouped, hash-deduplicated, contiguous segments) |

## 4. Backend

| # | Requirement | Status |
|---|---|---|
| B1 | Versioned API with health, gestures, image, frame, model info | implemented |
| B2 | Input validation, size limits, format allowlist | implemented |
| B3 | Safe error handling without internal leakage | implemented + tested |
| B4 | Structured logging with request correlation | implemented |
| B5 | CORS allowlist, no wildcard | implemented |
| B6 | OpenAPI documentation generated from the app | implemented (`/api/docs`) |
| B7 | Model registry with versioning, provenance, hash verification | implemented |
| B8 | Dataset-management endpoints | **not implemented** — deliberately deferred until consent/security design exists |

## 5. Engineering

| # | Requirement | Status |
|---|---|---|
| E1 | Modular structure, typed frontend | implemented |
| E2 | Configuration via environment only | implemented |
| E3 | Pinned dependencies | implemented |
| E4 | Automated tests, backend and frontend | implemented (67 + 12) |
| E5 | Builds reproducibly | implemented |
| E6 | Third-party notices and licence compliance | implemented |
| E7 | Model versioning and rollback (registry pointer) | implemented |

## 6. Non-functional

| # | Requirement | Target | Status |
|---|---|---|---|
| N1 | Camera frame round-trip | ≤ 250 ms p95 | not measured (see `TESTING_REPORT.md` §5) |
| N2 | Upload round-trip | ≤ 800 ms for a 1 MP image | not measured |
| N3 | First contentful paint (landing) | ≤ 1.5 s on a mid-range laptop | not measured |
| N4 | three.js never blocks first paint | required | implemented (lazy + conditional) |
| N5 | No image persisted server-side | required | implemented |
| N6 | Works offline after install | required | implemented (fonts degrade gracefully) |
| N7 | Uptime under concurrent camera + upload | required | not load-tested |

## 7. Explicitly out of scope

Full sign-language translation; grammar or syntax modelling; motion letters as a
temporal model; two-handed signs; non-manual markers; other sign languages; user
accounts; cloud inference; any paid external AI API in the recognition path.

## 8. Acceptance criteria for release

1. A model with ≥ 85% top-1 on a held-out corpus, registered with measured metrics.
2. Thresholds calibrated on validation data, with false-accept rate on hand-free
   images ≤ 2%.
3. End-to-end browser verification on a real webcam, camera and upload paths.
4. Dataset licence resolved for any redistributed weights.
5. `TESTING_REPORT.md` §6 emptied — every unverified area closed.

**None of these five is met. The product is pre-release.**
