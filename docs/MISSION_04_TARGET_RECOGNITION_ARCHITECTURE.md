# Mission 04 — Target Recognition Architecture (Minimal Sound Design)

- **Branch**: `feature/mission-04-vocabulary-readiness` (base `e085823`)
- **Last updated**: 2026-12-05

---

## 1. Architecture Options Evaluated

| Option | Approach | Capabilities | Tradeoffs | Recommendation |
|---|---|---|---|---|
| **A — Static Subset Only (Immediate Honesty Gate)** | Keep single-frame `landmark_core` / `landmark_ml`; restrict word-vocabulary claims strictly to verified static signs (`i_love_you`, plus optional orientation-disambiguated `stop`) and rename/separate generic handshapes (`open_palm`, `closed_fist`, `thumbs_up`) cleanly from ASL word claims. | Zero new ML infra; preserves `~18.6 ms` keep-alive latency and strict privacy. | Cannot recognize `17/19` dynamic/two-hand/body-anchored signs. | **Interim production baseline** (until Stage 2 passes human validation) |
| **B — End-to-End Video CNN / Vision Transformer** | Feed raw RGB video clips (`16×224×224×3` or similar) to 3D-CNN / VideoMAE. | Learns pixels directly without hand detector dependency. | Requires thousands of consented video clips per class, high GPU memory/latency (`>500 ms` on CPU), fragile to background/clothing/lighting changes, high privacy bandwidth burden. | **Rejected** (disproportionate data/compute complexity and poor generalization on small participant counts) |
| **C — Multi-Landmark Temporal Pipeline (Recommended Target)** | Extract normalized **Dual-Hand (2×21) + Sparse Upper-Body Pose (nose, mouth, chin/jaw, shoulders, hips-ref)** landmarks per frame; buffer sliding window (`W = 16–24` frames at `15–20 Hz`) + compact temporal/spatial classifier (`BiGRU` / `1D-TCN` or engineered window statistics + calibrated `MLP`/Gradient-Boosted model) + explicit OOD/rest rejection. | Compact (`~150–250` floats/frame vs raw pixels); invariant to clothing/background; supports `T`, `2H`, `BC`, and `PO`; sub-`20 ms` temporal classifier CPU inference; preserves zero raw-video upload if landmarks are extracted cleanly. | Requires integrating `PoseLandmarker` (lightweight) and retaining both hands from `HandLandmarker`; requires ~`15–20` participants for temporal human generalization. | **Recommended smallest sound architecture** for the full 19-sign vocabulary |

---

## 2. Recommended Target Architecture (Option C + Staged Rollout)

```
Browser Camera (~15-20 Hz)
  │
  ├─► [Option C.1 Client or Edge MediaPipe Tasks: HandLandmarker (num_hands=2) + PoseLandmarker (upper-body)]
  │     or [Option C.2 Session WebSocket / Chunked Landmark Sequence API]
  ▼
Dual-Hand + Body Normalization (aspect-corrected, shoulder-width & torso-center invariant)
  ├── Hand 0 & Hand 1 sorted/tagged by anatomical Left/Right (present flags [0/1])
  ├── Palm normal vectors (cross(index_mcp - wrist, pinky_mcp - wrist)) per hand
  ├── Inter-hand distances (wrist-to-wrist, tip-to-palm, tip-to-tip)
  ├── Body-anchor distances (dominant wrist/tips relative to nose, mouth, chin, sternum)
  └── Temporal window [t - W + 1 .. t] (W = 16 frames @ ~15 Hz ≈ 1.07s):
        velocities (Δx, Δy, Δz), path length, wrist-nod / oscillation zero-crossings
  ▼
Temporal Sequence Classifier (1D-TCN / BiGRU or Windowed Feature GBDT/MLP) + Temperature Scaling
  ├── Explicit `rest / transition / unknown` rejection class + OOD entropy/margin gates
  └── Strict fail-closed on missing required hands (`2H` sign refuses single-hand input)
  ▼
Event-Based Transcript Committer (replaces static 3-identical-frame debouncer for dynamic clips)
  └── Transition-to-neutral cooldown + minimum segment confidence integral before emitting word token
```

### Why Option C is the Minimal Technically Sound Design
1. **No Raw Video Neural Network Bloat**: Operating over normalized coordinates (~150 floats/frame) instead of dense `224×224` video tensors cuts model parameters by >100×, reduces overfitting to background clutter, and keeps CPU inference interactive.
2. **Every 19-Sign Failure Mode Directly Addressed**:
   - **Temporal (`17/19`)**: Sliding window velocity, net displacement, wrist pitch oscillation (`yes`, `where`), finger aperture velocity (`no`), and periodic contact counts (`more`, `eat`) capture dynamics absent in single frames.
   - **Two-Handed (`7/19`)**: Keeping *both* `HandLandmarker` outputs (`max_hands=2`) with deterministic Left/Right slot canonicalization + inter-hand distances unlocks `help`, `more`, `pain`, `how`, `what`, `when`, and `my_name_is` segmentation.
   - **Body Anchors (`7/19`)**: Adding sparse upper-body `PoseLandmarker` keypoints (`nose`, `mouth_left/right`, `left/right_shoulder`) provides sternum, chin, and temple reference frames normalized by bi-acromial (shoulder) width — directly separating `please` vs `sorry` vs `hello` vs `thank_you` vs `eat` vs `drink`.
   - **Palm Orientation (`11/19`)**: Cross-product palm normal cleanly separates `open_palm` greeting vs `stop` (outward) vs `what` (palms-up) vs `drink` (sideways C-tilt).

---

## 3. Staged Engineering Delivery Path

- **Stage 0 (Current Mission 04)**: Do not claim 19-sign support; surface `referenceVocabulary19` readiness diagnostics transparently (`GET /api/v1/gestures`), enforce participant-level dataset splitting (`group_by="subject"`), and warn in UI when 2 hands are visible to the single-hand engine.
- **Stage 1 (Signer Verification & Protocol Pilot)**: Confirm regional sign definitions with a qualified signer; collect initial consented multi-participant clips under `MISSION_04_HUMAN_DATASET_PROTOCOL.md`.
- **Stage 2 (Multi-Hand + Body + Palm Normal Feature Upgrade)**: Retain both hands in `HandDetector`, add palm normal vectors, and integrate lightweight `PoseLandmarker` anchors.
- **Stage 3 (Temporal Sequence API + Event Committer)**: Add `POST /api/v1/predict/sequence` (sliding landmark window), replace static 3-frame exact match with segment-onset cooldown on `word` signs, calibrate probabilities, and gate promotion strictly on unseen-participant human benchmarks (`MISSION_04_EVALUATION_STRATEGY.md`).
