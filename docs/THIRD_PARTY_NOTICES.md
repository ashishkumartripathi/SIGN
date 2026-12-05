# THIRD-PARTY NOTICES

## 1. Reused source code

### `314Harsh/Sign-Language-Translator`

- **Licence:** MIT
- **Copyright:** © 2025 314Harsh
- **URL:** https://github.com/314Harsh/Sign-Language-Translator
- **Preserved verbatim in:** `legacy/`

Full MIT text is reproduced in `legacy/LICENSE` and applies to the files in
`legacy/`. The notice is also included in the root `LICENSE`.

**What was reused**

| Item | Extent of reuse |
|---|---|
| `sign_language_model.h5` | Weights copied **unmodified** to `backend/models/signary-cnn-v1/model.h5`. Architecture, layer names and tensors unchanged. |
| `labels.json` | Class map copied unmodified; used to derive the raw-class ordering. |
| `app.py` preprocessing | The contract — RGB, resize to 64×64, scale by 1/255, channels-last, batch 1 — is reproduced in `backend/app/vision/cnn.py::preprocess`. |
| `project.py` detector configuration | The 0.7/0.6 threshold pair informed the defaults for `hand_detection_confidence` / `hand_tracking_confidence`. |

**What was not reused**

| Item | Reason |
|---|---|
| `frontend.html` | Its live detection is `Math.random()`. See `ENGINEERING_AUDIT.md` §4.1. No line is used in the new UI. |
| `project.py::recognize_gesture` | Non-deterministic, unreachable branch, division by near-zero, rotation-fragile. §4.2. |
| `ML.py` | Does not run (undefined `MODEL`). Retained in `legacy/` for provenance only. |
| `train.py`, `split_data.py` logic | Contained test-set model selection and a destructive augmentation. Contract rebuilt, defects documented. §4.4. |

Everything else in this repository — pipeline, rejection policy, vocabulary model,
API, recognition application, landing site, 3D scene, design system, training and
evaluation tooling, documentation — was written for this project and is not derived
from the upstream code.

**No endorsement.** The original author has not reviewed or endorsed this product.

## 2. Python dependencies

Pinned in `backend/requirements.txt`. Licences as declared by each project.

| Package | Licence | Role |
|---|---|---|
| fastapi | MIT | HTTP framework |
| uvicorn | BSD-3-Clause | ASGI server |
| pydantic | MIT | request validation |
| python-multipart | Apache-2.0 | multipart parsing |
| numpy | BSD-3-Clause | array maths, NumPy inference backend |
| pillow | HPND (Pillow) | image decode/resize |
| opencv-contrib-python | Apache-2.0 | MediaPipe dependency |
| mediapipe | Apache-2.0 | hand detection |
| tensorflow | Apache-2.0 | Keras runtime (optional at inference) |
| keras | Apache-2.0 | model loading |
| h5py | BSD-3-Clause | weight access for the NumPy backend |
| scikit-learn | BSD-3-Clause | group-split & optional `landmark_ml` training pipeline |
| httpx | BSD-3-Clause | corpus acquisition in tooling & FastAPI `TestClient` transport |
| pytest | MIT | tests |

`opencv-contrib-python` is pulled in by MediaPipe. It is not imported directly.

## 3. JavaScript dependencies

Pinned in `frontend/package.json`.

| Package | Licence | Role |
|---|---|---|
| react, react-dom | MIT | UI |
| react-router-dom | MIT | routing (`/`, `/app`, `/dataset`) |
| vite | MIT | build |
| typescript | Apache-2.0 | types |
| tailwindcss | MIT | styling |
| framer-motion | MIT | entrance animation (respects reduced motion) |
| three | MIT | WebGL hero |
| @react-three/fiber | MIT | React renderer for three |
| @react-three/drei | MIT | installed; **not imported** in the final build |
| vitest, @testing-library/* | MIT | tests |

`@react-three/drei` is listed as a dependency but no module imports it. It should be
removed at the next dependency pass.

## 4. Model bundles

### MediaPipe Hand Landmarker

- File: `backend/models/mediapipe/hand_landmarker.task`
- SHA-256: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`
- Source: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
- Licence: Apache-2.0 (Google MediaPipe model card terms)
- Required by MediaPipe ≥ 1.0, which removed the legacy `mp.solutions` API.

### Signary CNN v1

- File: `backend/models/signary-cnn-v1/model.h5`
- SHA-256: `271becca6c79222a7b4dea08e6bfe5f81a8f8895193cba65ced76abdbc571d5c`
- Origin: MIT-licensed upstream repository (see §1).
- **Status:** Flagged `failed_evaluation` (`usable: false`, `3.85%` on external 26-image corpus); kept strictly for diagnostics/traceability and blocked from promotion.
- **Training data unknown** — the artefact records no dataset or split.

## 5. Datasets

### `Marxulia/asl_sign_languages_alphabets_v03` (evaluation only)

- 10,873 images, 26 classes (A–Z), used to evaluate the model.
- **Licence: not declared.** See `DATASET_DOCUMENTATION.md` §3.
- Not redistributed in this repository; only URLs and derived metrics appear.

### Kaggle "ASL Alphabet" (inferred, not verified)

The inherited class list is consistent with this corpus, but no dataset accompanied
the artefact. Treat as inference, not evidence.

## 6. Fonts

`Instrument Serif`, `Inter` and `JetBrains Mono` are loaded from Google Fonts under
the SIL Open Font License 1.1. They are fetched at page load; the application
degrades to the local font stack if the request fails.

## 7. Trademarks

"Signary" is a working product name chosen for this project. **No trademark search
has been performed and no claim of availability is made.** The name must be cleared
before any commercial launch. This repository does not use, and does not claim any
right to, the "Neural Sign Translator" name or branding of the upstream project.

## 8. Reporting

If you believe material here is misattributed or used without permission, open an
issue on the repository and it will be addressed before further releases.
