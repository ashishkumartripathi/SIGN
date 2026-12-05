# AI Model Card — SignScribe

## 1. Model Overview

SignScribe supports three modular recognition engines under a single inference contract:

| Engine ID | Architecture | Input Representation | Supported Classes | Intended Use |
|---|---|---|---|---|
| `landmark_core` *(Default)* | Scale-, rotation-, & handedness-normalized anatomical geometry + calibrated softmax/OOD residual | 21 3D landmarks from MediaPipe `HandLandmarker` | 12 static communication gestures | Zero-shot, lighting-resilient static gesture text composition |
| `landmark_ml` | Scikit-learn `ExtraTrees` / `RandomForest` / `RBF-SVM` selected on validation F1 | 79-dim normalized landmark + angle + distance feature vector | User-collected local dataset classes | Customizable gesture vocabularies trained via Dataset Studio |
| `asl_cnn` *(Audited Legacy)* | Upstream Keras Sequential CNN (`Conv2D 32->64->128 -> Dense 128 -> Dense 30`) | `64x64x3` RGB tight hand ROI cropped from MediaPipe landmarks | 28 active ASL classes (`A`–`Z`, `space`, `del`; `A_aug` folded to `A`, `nothing` rejected) | Static ASL fingerspelling evaluation |

---

## 2. Rejection & Uncertainty Calibration

- **No-Hand Gate**: Frames without a valid MediaPipe hand detection (`bbox_area >= 0.004`) never reach any classifier (`status: "no_hand"`).
- **Confidence & Margin Thresholds** (configurable via environment variables):
  - `landmark_core` / `landmark_ml`: `min_confidence = 0.62`, `min_margin = 0.14`
  - `asl_cnn`: `min_confidence = 0.60`, `min_margin = 0.18`
- Inputs failing either threshold return `status: "uncertain"` or `status: "unsupported"` rather than guessing.

---

## 3. Honest Performance & Limitations

- **Landmark Core (`landmark_core`)**: Verified across all 12 documented classes including 28° rotation, 0.65× scale, left/right hand mirroring, and unsupported pose rejection in automated unit tests; real-world accuracy depends on clear finger visibility without severe occlusion.
- **Legacy ASL CNN (`asl_cnn`)**: Upstream repository (`314Harsh/Sign-Language-Translator`) did not publish held-out test metrics or dataset split integrity. Consequently, SignScribe **does not claim a specific upstream accuracy percentage** for `asl_cnn` and marks `validated_on_local_holdout: false` in `backend/models/registry.json`.
- **Out-of-Scope Uses**: Not suitable for continuous sign-language translation, dynamic motion signs, multi-hand grammar, or safety-critical/medical decision-making.
