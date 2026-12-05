# Third-Party Notices & Attribution

This project (**SignScribe**) is an independently branded product built in part upon reusable foundations from an existing open-source repository, combined with original architecture, computer vision pipelines, backend APIs, user interface, 3D landing experience, and documentation.

---

## 1. Upstream Repository Attribution

Portions of the legacy CNN model artifact (`sign_language_model.h5`), initial class label mapping (`labels.json`), and architectural inspiration for image-based classification and MediaPipe landmark geometry were derived from:

- **Repository**: `https://github.com/314Harsh/Sign-Language-Translator`
- **Author / Copyright Holder**: `314Harsh`
- **License**: MIT License

### Preserved Upstream MIT License Notice

```text
MIT License

Copyright (c) 2025 314Harsh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Distinction Between Reused and Original Components

| Component | Origin | Notes |
|---|---|---|
| Legacy ASL CNN Weights (`sign_language_model.h5`) | Reused (Upstream `314Harsh/Sign-Language-Translator`) | Wrapped and audited in `backend/app/vision/cnn_classifier.py`; original weights preserved for benchmarking and ASL fingerspelling evaluation mode |
| Legacy Label Map (`labels.json`) | Reused & Audited | Preserved with explicit audit handling for the upstream `A_aug` training artifact class |
| Hand Landmark Normalization & Gesture Engine (`backend/app/vision/`) | Original (informed by defects in upstream `project.py`) | Scale-, translation-, and rotation-invariant 21-landmark normalizer, multi-feature geometric & ML classifier, explicit uncertainty/OOD rejection |
| FastAPI / Flask Backend & Versioned API (`backend/app/`) | Original (replacing upstream `app.py` / `ML.py`) | Strict validation, size limits, structured logging, dataset management, model registry & versioning |
| Training & Leakage-Resistant Splitting Pipeline (`backend/training/`) | Original (replacing upstream `train.py` / `split_data.py`) | Grouped/stratified splitting, calibration evaluation, confusion matrix & rejection metrics |
| Web Application & 3D Landing Experience (`frontend/`) | Original (replacing upstream `frontend.html`) | React, TypeScript, Tailwind CSS, Three.js / React Three Fiber 3D hand-landmark showcase, genuine webcam/upload inference |

---

## 3. Third-Party Open-Source Dependencies

### Backend (Python)
- **Flask** & **Flask-Cors** — BSD-3-Clause / MIT (web server & CORS middleware)
- **MediaPipe** — Apache-2.0 (Google hand detection & 21-landmark extraction; uses official Google Hand Landmarker task asset)
- **TensorFlow / Keras** — Apache-2.0 (neural network runtime for CNN inference and training)
- **OpenCV (`opencv-python`)** — Apache-2.0 (image decoding, color conversion, geometric transforms)
- **Scikit-learn** — BSD-3-Clause (landmark ML classifiers, preprocessing, evaluation metrics)
- **NumPy** — BSD-3-Clause (numerical array operations)
- **Pillow (PIL)** — HPND License (image I/O and format validation)
- **h5py** — BSD-3-Clause (HDF5 model inspection)
- **pytest** — MIT (automated testing)
- **gunicorn** — MIT (WSGI production server)

### Frontend (JavaScript / TypeScript)
- **React** & **React DOM** — MIT
- **React Router** — MIT
- **Three.js**, **@react-three/fiber**, **@react-three/drei** — MIT (interactive 3D landing experience)
- **Framer Motion** — MIT (UI transitions and accessible motion)
- **Lucide React** — ISC (UI iconography)
- **Tailwind CSS** — MIT (design tokens and responsive styling)
- **Vite** & **TypeScript** — MIT / Apache-2.0

---

## 4. Datasets & Pretrained Assets

- **MediaPipe Hand Landmarker Task Model (`hand_landmarker.task`)**: Published by Google MediaPipe under Apache-2.0.
- **Upstream `sign_language_model.h5`**: Trained upstream on an ASL alphabet image dataset (30 folders including `A`–`Z`, `A_aug`, `del`, `nothing`, `space`). Exact upstream dataset provenance/license was not recorded in the upstream repository and is flagged in `DATASET_DOCUMENTATION.md` and `ENGINEERING_AUDIT.md`.
- **User-Collected Local Samples**: Stored locally only with explicit user consent during controlled dataset collection; owned by the local operator.
