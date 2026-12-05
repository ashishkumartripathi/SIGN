# LIVE CAMERA ACCEPTANCE REPORT

Date: 2026-12-05 · Base commit: `e085823`

## Status: NOT EXECUTED — no camera device in this environment

**Nothing in this report is a pass.** Every item below is `NOT EXECUTED`. No browser was
driven against a physical webcam; no permission dialog was shown; no frame was captured
from a camera. Reporting any of these as verified would be a fabrication.

Mission 03 recorded the same blocker (`RECOGNITION_RELIABILITY_REPORT.md` §1:
*"Physical browser webcam stream & MediaPipe real-hand latency variance — Not verified
(Blocked in environment)"*, citing an absent `DevToolsActivePort` and no camera
hardware). Nothing in this session removed that blocker.

---

## 1. What was exercised instead (API level, real engine)

| Exercise | Method | Result |
|---|---|---|
| Hand-present inference over the real FastAPI app | `TestClient` `POST /api/v1/predict/frame`, 26 real photographs | 16 `recognized`, 5 `uncertain`, 2 `unknown`, 3 `no_hand` — **Measured here** |
| Hand-present latency | same, 26 samples, warm-up excluded | p50 **175.1 ms**, p95 **216.8 ms** — **Measured here** |
| No-hand path | same run, 3 photographs where MediaPipe found no hand | 95.8–116.5 ms, `no_hand`, no classification attempted |
| Request validation and rejection contract | Backend suite (`98 passed`) | Covered by existing tests |

This establishes the **server-side** pipeline on real hands. It does **not** establish
camera capture, browser encoding, permission handling, overlay alignment, or
user-perceived latency.

## 2. Acceptance checklist — all items NOT EXECUTED

| # | Item | Status | Reason |
|---|---|---|---|
| 1 | Camera permission granted | **NOT EXECUTED** | No device, no browser session |
| 2 | Camera permission denied → correct message | **NOT EXECUTED** | Requires a real permission dialog |
| 3 | Camera unavailable (no device) → correct message | **NOT EXECUTED** | Cannot simulate a device absence in a real browser here |
| 4 | Camera start / shutdown, track release | **NOT EXECUTED** | No device |
| 5 | Hand entering / leaving frame | **NOT EXECUTED** | No live stream |
| 6 | Recognition during continuous movement | **NOT EXECUTED** | No live stream |
| 7 | Switching between target signs | **NOT EXECUTED** | No live stream |
| 8 | Unknown gesture handling | **NOT EXECUTED** | Partial evidence only via `unknown` on 2 corpus images |
| 9 | Two-handed gestures | **NOT EXECUTED** | Structurally impossible: detector keeps one hand (§`RECOGNITION_ARCHITECTURE_GAP_ANALYSIS.md` §3) |
| 10 | Pause / resume | **NOT EXECUTED** | Unit-tested only (Mission 03 Vitest) |
| 11 | API interruption | **NOT EXECUTED** | — |
| 12 | Network interruption and recovery | **NOT EXECUTED** | — |
| 13 | Prevention of stale predictions | **NOT EXECUTED** | Code exists (`generationRef` / abort guards); unverified live |
| 14 | Transcript duplicate suppression | **NOT EXECUTED** | Unit-tested only (`transcript.test.ts`) |
| 15 | Correct rejection of invalid predictions | **NOT EXECUTED** | Server-side contract tested; UI behaviour unverified |
| 16 | Overlay alignment with the real hand | **NOT EXECUTED** | Requires rendered video |

Items 3, 10, 13, 14, 15 have **unit-level** coverage from Mission 03. Unit coverage is
not acceptance: it proves the state machine, not the browser.

## 3. Manual acceptance procedure (for a session with a camera)

Run in order; record pass/fail and a screenshot per step. Do not mark an item passed
from code reading.

1. **Serve**
   ```powershell
   cd backend
   ..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000/app` (127.0.0.1, **not** `localhost` — the IPv6 `::1`
   stall documented in Mission 03 adds ~2.2 s).
2. **Permission granted.** Click enable camera → grant. Expect live preview within
   ~1 s and a "hand detected" state when a hand enters.
3. **Permission denied.** Revoke in browser settings, reload, enable → expect an
   explicit denied message and a retry affordance; **no** silent "no hand" state.
4. **Camera unavailable.** Use a machine with no camera → expect an explicit
   unavailable message, not an infinite spinner.
5. **Start/stop.** Stop → confirm the device light goes out (tracks released). Start
   again → confirm recovery without reload.
6. **Hand in/out.** Enter → `hand detected`. Leave → `no_hand` within ~2 frames and
   **no** prediction added to the transcript.
7. **Continuous movement.** Wave the hand through a sign. Confirm no letter/word is
   committed while moving, and that a stable hold of ≥3 frames commits exactly once.
8. **Pause.** Pause mid-stream → confirm the transcript stops changing and the preview
   freezes or dims. Resume → confirm inference restarts.
9. **API interruption.** Stop the uvicorn process while the camera runs → expect a
   visible error state, a retry, and **no stale prediction** retained on screen.
10. **Network interruption.** Disable the interface briefly → expect recovery after
    re-enable without a page reload.
11. **Overlay alignment.** Hold a hand at the top-left, centre, and bottom-right.
    Landmark dots must sit on the fingertips at all three positions. If they drift
    with aspect ratio, the `object-contain` mapping in `Stage.tsx` is wrong for that
    resolution — record the resolution.
12. **Two hands.** Raise both hands. Expected today: **one** hand is tracked and the
    other is ignored (by design, §§2-4). Record this as a known limitation, not a
    defect.
13. **Unknown gesture.** Hold a non-vocabulary configuration → expect `unknown` or
    `uncertain`, never a confident wrong word.
14. **Hand-present latency.** In DevTools → Network, record the
    `POST /api/v1/predict/frame` duration over ≥50 sequential requests while a hand is
    visible. Compare against the server-side floor of p50 175.1 ms / p95 216.8 ms.
    Anything above ~250 ms at p95 breaks the 4 fps client budget.

## 4. Environment

| Item | Value |
|---|---|
| OS | Windows 11 |
| Python | 3.12.2 (`.venv`, from `backend/requirements.txt`) |
| Backend | FastAPI 0.165.1 / uvicorn |
| Detector | MediaPipe Tasks `HandLandmarker`, IMAGE mode, `max_hands=2` (one kept) |
| Engine mode | `landmark_core` (deterministic rules) |
| Camera | **None attached** |
| Browser automation | **Unavailable** (no DevTools port exposed) |

## 5. Conclusion

The camera path is **assumed, not verified**. The server-side pipeline behind it is
measured and works on real photographs. Until §3 is executed on hardware, no claim
about the live camera experience — including its latency, its error handling, or its
overlay accuracy — may be made.
