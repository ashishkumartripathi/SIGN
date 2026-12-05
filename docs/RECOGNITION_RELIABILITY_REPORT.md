# Signary — Recognition Reliability Report (Mission 03)

Last updated: **2026-12-05**. This report documents the pipeline audit, profiling measurements, implemented reliability improvements, verification evidence, and remaining limitations for Signary's `landmark_core` workflow.

---

## 1. Evidence Classification (Strict Separation)

| Claim / Improvement | Evidence Category | Details |
| --- | --- | --- |
| Isotropic aspect-ratio landmark normalization (`aspect_ratio = W / H`) across widescreen camera and portrait uploads | **Verified (code + regression tests)** | `extract_landmark_features` scales `(x, z)` by `aspect_ratio` while checking `[0, 1]` borders first (`backend/app/vision/landmark_features.py`). Proven invariant across `0.75`, `1.0`, `1.333`, `1.778` projections (`test_vision.py`). |
| Effective `landmark_core` threshold alignment (`0.62` confidence, `0.14` margin) & thread-safe per-call overrides | **Verified (code + API contract)** | `/api/v1/model/info` reports the live `LandmarkCoreClassifier` policy (`0.62 / 0.14`) instead of misreporting `0.55 / 0.20`, and `LandmarkMLClassifier.predict` no longer mutates shared instance thresholds (`routes.py`, `services.py`, `landmark_classifier.py`). |
| Aspect-accurate `LandmarkOverlay` mapping (`object-contain`) & camera `play()` hardening | **Verified (code + UI build/tests)** | `Stage.tsx` computes rendered content bounds from `frame.width / frame.height`; `useCamera.ts` safely wraps `Promise.resolve(video.play())`. |
| Pause/Resume control, in-flight request abort guards, human-readable `landmark_core` rejection copy | **Verified (Vitest + RTL)** | `RecognitionApp.tsx`, `useRecognition.ts`, and `status.ts` verified across 5 UI state tests (`RecognitionApp.test.tsx`). |
| Transient 1-frame flicker tolerance & held word-gesture spam lock (`requireReleaseForWords`) | **Verified (Vitest)** | Holding a `word` gesture past `repeatCooldownMs` never repeats until release (`no_hand`) or gesture switch (`transcript.test.ts`). |
| Repeat-capable consented human evaluation workflow (`evaluate_landmarks.py`) | **Verified (fixture tests)** | Consent-enforcing evaluation over `manifest.jsonl` computing P/R/F1, confusion matrix, rejection/false-accept rates, consecutive stability, and p50/p95 latency (`test_evaluation_workflow.py`). |
| Pipeline CPU profiling (`~14 ms` core server p50 vs `~2,226 ms` `localhost` IPv6 SYN stall) | **Verified (local profiler)** | Isolated root cause of >1 s latency on empty/fast requests vs `eval_smoke` Keras overhead (`928.6 ms`). |
| Boundary rule improvements (`closed_fist` tilted thumb, `open_palm` relaxed spread, `ok_sign` index-loop check, sideways thumb & ASL `'U'` OOD rejection, Left/Right parity) | **Synthetic tests ONLY** | Verified across 22 `test_vision.py` cases using synthetic 3D landmark generators; **not yet validated on real human webcam recordings**. |
| Real-world accuracy, precision/recall, false-accept rate across diverse human signers | **Not validated (Outstanding)** | Zero recorded multi-participant human corpus exists in the repo; human validation awaits consented data collection using [`REAL_WORLD_EVALUATION_PROTOCOL.md`](REAL_WORLD_EVALUATION_PROTOCOL.md). |
| Physical browser webcam stream & MediaPipe real-hand latency variance | **Not verified (Blocked in environment)** | Chrome DevTools MCP (`DevToolsActivePort` absent) and physical webcam hardware unavailable in this headless session. |

---

## 2. Pipeline Audit Findings & Fixes

Trace verified end-to-end: `Camera / Image -> decode_rgb -> HandDetector (IMAGE mode) -> extract_landmark_features -> LandmarkCoreClassifier -> RecognitionOutput -> Transcript Stabilizer`.

1. **Anisotropic Coordinates on Non-Square Frames (`landmark_features.py`)**:
   - *Before*: Normalized `[0, 1]` MediaPipe coordinates have physical ratio `W : H` (`1.778 : 1` on `640×360` camera vs `0.75 : 1` on portrait uploads). Calculating Euclidean distances and 2D rotations directly warped horizontal vs vertical finger extensions.
   - *Fix*: Added `aspect_ratio: float = 1.0` scaling `(x, z)` before palm normalization, passed by both `RecognitionService._run_landmark` and `DatasetStore.add_sample`.
2. **Threshold Policy Mismatch (`routes.py`, `services.py`, `RecognitionApp.tsx`)**:
   - *Before*: `LandmarkCoreClassifier` rejected below `0.62 / 0.14`, while `/api/v1/model/info` returned `0.55 / 0.20` (`settings`), causing the UI `gate` marker (`55%`) to disagree with the actual server decision boundary (`62%`). Shared `LandmarkMLClassifier` thresholds also mutated in-place on per-request overrides.
   - *Fix*: Both endpoints and default UI state now expose `0.62 / 0.14`, and `predict(..., min_confidence=..., min_margin=...)` accepts non-mutating overrides.
3. **Rule Overlap & OOD Gaps (`landmark_classifier.py`)**:
   - *Fixes*:
     - `closed_fist`: no longer penalized for upward-resting thumb angle when thumb extension `< 0.45`.
     - `open_palm` vs `four_fingers`: relaxed natural open-palm finger spread lower bound (`0.22` -> `0.18`) while requiring tucked thumb (`<= 0.52`) on `four_fingers`.
     - `ok_sign`: added index curvature constraint (`_range_score(i, 0.0, 0.72)`) so straight-finger pinches do not falsely pass as `ok_sign`.
4. **Word Hold Spam & Single-Frame Flicker (`transcript.ts`)**:
   - *Before*: On slow HTTP responses (`>1.1 s`), holding a word gesture like `HELLO` exceeded `repeatCooldownMs` (`1100 ms`) quickly and risked repeating whole words (`HELLO HELLO`); meanwhile, a single `uncertain` frame erased a `2/3` stability streak.
   - *Fix*: Whole-word gestures (`kind === 'word'`) now lock after commit until hand removal (`no_hand`) or gesture transition (`requireReleaseForWords: true`), while 1 transient `uncertain`/`unknown` frame pauses without wiping `pending` (`maxMissStreak: 1`). Letter repeat (`cooldown`) remains intact.
5. **Upload Overlay Alignment, Pause Control, Rejection Copy (`Stage.tsx`, `RecognitionApp.tsx`, `useRecognition.ts`, `status.ts`, `useCamera.ts`)**:
   - Mapped 21-landmark overlay coordinates into the `object-contain` rendered rectangle (`frame.width / frame.height`).
   - Added explicit **Pause / Resume** control, request generation/abort guards across engine/mode/upload changes, safe `Promise.resolve(video.play())`, and readable copy for `unsupported_or_low_confidence` and `ambiguous_margin`.

---

## 3. Profiling Investigation Summary

Profiled directly against `.venv` CPU runtime on `640×360` JPEG (`71.3 KB`):

| Stage / Transport Path | Measured Latency | Finding |
| --- | --- | --- |
| `extract_landmark_features` | `p50 = 0.123 ms`, `p95 = 0.448 ms` | Negligible CPU cost |
| `LandmarkCoreClassifier.predict` | `p50 = 0.101 ms`, `p95 = 0.304 ms` | Negligible CPU cost |
| `decode_rgb` (`640×360` JPEG) | `p50 = 1.93 ms` | Negligible |
| `HandDetector.detect` (`640×360` empty frame) | `p50 = 11.84 ms`, `p95 = 16.00 ms` | Fast when pooled (`2` workers, eager load) |
| Live Uvicorn `127.0.0.1` keep-alive (`httpx.Client`) | **`p50 = 18.63 ms`, `p95 = 44.49 ms`** | Real interactive baseline for pooled clients |
| Live Uvicorn `127.0.0.1` fresh TCP connection | `median = 192.54 ms` | TCP setup overhead |
| Live Uvicorn `localhost` fresh TCP connection | **`median = 2,226.01 ms`** | **Windows IPv6 `::1` SYN fallback stall** when server binds IPv4 `127.0.0.1` |
| Diagnostic `signary-cnn-v1` (`docs/eval_smoke/report.json`) | `detectP50 = 146.12 ms`, `classifyP50 = 928.60 ms`, `totalP50 = 1,073.97 ms` | Slow Keras CNN path (unusable model, not used by default) |

**Engineering Actions**:
- Preserved high-quality `HandLandmarker` `IMAGE` detection (stateless, identical between camera and uploads; no quality degradation).
- Updated [`scripts/run.ps1`](../scripts/run.ps1) URL output to explicit `http://127.0.0.1:8000` (matching Vite's proxy) to avoid IPv6 localhost stalls in scripts/CLI tools.
- Verified `useRecognition.ts` serializes in-flight requests (`busyRef`) + aborts stale requests cleanly so slower machines never queue overlapping frames.

---

## 4. Remaining Known Limitations

1. **No Real Human Corpus Evaluation Yet**: Geometric rules in `landmark_core` (`trained: false`, `calibrated: false`) are verified on synthetic 3D poses only; real-world accuracy, precision/recall, confusion rates, and skin-tone/lighting fairness remain unmeasured until multi-participant recordings are evaluated via [`backend/training/evaluate_landmarks.py`](../backend/training/evaluate_landmarks.py).
2. **Challenging 3D Out-of-Plane Poses**: Extreme foreshortening (hand pointing straight at camera along optical Z-axis) compresses normalized finger-tip distances and still triggers conservative `uncertain`/`unknown` rejection rather than guessing.
3. **CPU `HandLandmarker` Warm-Hand Cost**: While empty `640×360` detection takes `~12 ms`, full-resolution uploads (`>1080p`) and visible-hand landmark regression take `~100–250 ms` on CPU (and MediaPipe startup initializes two `HandDetector` workers in `~8 s`).
4. **Closed Static Scope**: Only 12 static single-hand gestures are supported on `landmark_core`; continuous signing, two-handed grammar, motion letters (`J`, `Z`), and ASL syntax remain outside scope. `signary-cnn-v1` remains permanently unusable (`3.85%`).
5. **Exact Next Engineering Priority**: Run a consented multi-participant webcam collection session using [`REAL_WORLD_EVALUATION_PROTOCOL.md`](REAL_WORLD_EVALUATION_PROTOCOL.md) and execute `python -m training.evaluate_landmarks` to measure true baseline human precision/recall/confusion and train/calibrate `landmark_ml` if rule recall lags on real hands.
