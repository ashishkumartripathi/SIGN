# ARCHITECTURE

## 1. Runtime shape

One origin, one process, two experiences.

```
                        Browser
   ┌───────────────────────────────┬──────────────────────────────┐
   │  /            landing (React) │  /app     recogniser (React)  │
   └───────────────┬───────────────┴───────────────┬──────────────┘
                   │  GET /api/v1/gestures         │  POST /api/v1/predict/frame
                   │  GET /api/v1/health           │  POST /api/v1/predict/image
                   └───────────────┬───────────────┘
                                   ▼
                    FastAPI (uvicorn, single origin)
                    ├── middleware: request id, timing, CORS, error envelope
                    ├── routes ──▶ RecognitionService
                    │                 ├── ModelRegistry  (hash-verified)
                    │                 ├── CnnClassifier  (keras | tflite | numpy)
                    │                 └── EnginePool ──┐
                    └── static: frontend_dist, /docs/*.md
                                                      ▼
                                        RecognitionEngine (N instances)
                                        ├── HandDetector (MediaPipe Tasks)
                                        └── pipeline: detect → crop → classify → decide
```

Serving both from one origin removes the wildcard CORS the legacy app required.

## 2. The recognition pipeline

`backend/app/vision/pipeline.py` is the only place a prediction is produced. Camera
frames and uploaded images take **the same path**; the only difference is the byte
budget.

| Stage | Module | Output |
|---|---|---|
| Ingest | `imageops.decode_rgb` | magic-byte sniff, EXIF orientation, pixel budget, RGB uint8 |
| Detect | `hand_detector.HandDetector` | 21 landmarks, handedness, score, bbox — or `no_hand` |
| Frame the hand | `pipeline.crop_hand` | padded square crop around the landmarks |
| Classify | `cnn.CnnClassifier` | 30-way softmax over the model's raw classes |
| Map | `rejection.merge_aliases` | ranked candidates over semantic gestures |
| Decide | `rejection.decide` | `recognized` / `uncertain` / `unknown` / `rest` / `no_hand` |

Ordering is deliberate: **detection precedes classification**, so an empty frame
costs one detector call and never reaches the CNN. `no_hand` is therefore an
observation, not a low-confidence class.

## 3. Module map

```
backend/
  app/
    main.py            ASGI factory, middleware, error handlers, static + docs hosting
    config.py          Settings from env, no hard-coded values
    errors.py          ApiError taxonomy → stable client codes
    logging_setup.py   JSON logs, request-id contextvar
    schemas.py         request contracts (bounded, extra="forbid")
    routes.py          /health /gestures /model/info /predict/{image,frame}
    services.py        lifecycle, engine pool leasing, recognition entry points
    model_registry.py  artefact resolution, hash verification, label→gesture mapping
    vocabulary.py      semantic gestures + per-model mapping (model-agnostic)
    vision/
      imageops.py      hardened decode
      hand_detector.py MediaPipe Tasks HandLandmarker (+ legacy fallback)
      cnn.py           backend selection, preprocessing contract
      numpy_cnn.py     dependency-light forward pass over the same weights
      rejection.py     confidence + margin policy
      pipeline.py      the pipeline, plus EnginePool
  models/
    registry.json      active model pointer, hashes, provenance, metrics
    signary-cnn-v1/    model.h5, labels.json
    mediapipe/         hand_landmarker.task
  training/            operators only: corpus, split, train, calibrate, evaluate
  tests/               67 tests
frontend/
  src/landing/         landing site + 3D hero + live demo
  src/app/             recognition application
  src/lib/             api client, transcript logic, camera + loop hooks, types
  src/components/      logo, reveal, status chip, section primitives
legacy/                original upstream source, untouched, MIT
docs/                  this documentation set
```

## 4. Concurrency model

MediaPipe graphs and Keras models hold internal state and are not safe to share
across threads. Two decisions follow:

1. **An engine pool.** `EnginePool` holds N `RecognitionEngine` instances (N =
   `SIGNARY_INFERENCE_WORKERS`, default 2). A request leases one; if none is free
   within `inference_queue_timeout` it fails fast with `inference_busy` (503) rather
   than queueing unboundedly. A throttled client can retry; a queue would just grow.
2. **Classification runs off the event loop.** Routes call
   `asyncio.to_thread(service.predict_bytes, ...)`, so a 30 ms inference never blocks
   another request's I/O.

## 5. Model registry

Identity was absent from the legacy project — no dataset, no split, no metrics, no
hash. Here an artefact is a **registry entry**:

```json
{ "active": "signary-cnn-v1",
  "models": [{ "id": "...", "version": "...", "artifactDir": "...",
               "rawClasses": [...], "sha256": {"keras": "..."},
               "provenance": {...}, "metrics": {...}, "decisionPolicy": {...} }] }
```

On load the registry verifies the SHA-256 of the weights and reconciles the class
list with the vocabulary. **A mismatch refuses to start.** Silent artefact
substitution is therefore impossible, which is what made the legacy project's
accuracy claims untestable.

Reconciliation is `vocabulary.build_mapping`: a model may emit 26 classes or 30
(with `A_aug`), and the mapping is derived per entry. An unmappable class raises
rather than shifting every subsequent letter.

## 6. Inference backends

| Backend | When | Why |
|---|---|---|
| `keras` | TensorFlow available (preferred in `auto`) | canonical implementation |
| `tflite` | a `.tflite` artefact exists and `prefer_tflite` | smaller, no session overhead |
| `numpy` | no TensorFlow | 600 MB dependency removed from the serving path |

`numpy_cnn.py` reads the same HDF5 tensors and reimplements the graph with im2col
convolutions. It is validated against Keras to < 1e-3 on random inputs
(`tests/test_numpy_cnn.py`), which is what makes it legitimate rather than an
approximation.

## 7. Frontend architecture

- **Two route chunks.** `/` (landing) and `/app` (recognition) are separately
  bundled; `RecognitionApp` is lazy. A reader who never opens the app never downloads
  it.
- **three.js is lazy and conditional.** `HandField` checks WebGL support and
  `prefers-reduced-motion` before fetching the 714 kB three chunk; otherwise it
  renders an SVG of the same 21-landmark graph.
- **The transcript is a pure function.** `lib/transcript.ts` owns the stability
  window and repeat cooldown and is unit-tested without React or a camera.
- **The recognition loop is a hook, not a component.** `useRecognition` chains
  `setTimeout` rather than `setInterval`, refuses to overlap requests, backs off on
  repeated failure, and pauses when the tab is hidden.
- **Thresholds come from the server.** `RecognitionPanel` reads
  `confidenceThreshold` from `/model/info`, so the "gate" marker in the UI cannot
  drift from the rule actually enforced.

## 8. Key architecture decisions

| Decision | Rationale |
|---|---|
| FastAPI over refactored Flask | typed request contracts + generated OpenAPI (one source of truth for API docs), lifespan-managed model loading, thread-pool inference with back-pressure. Preprocessing semantics preserved. |
| Model-agnostic vocabulary | allows replacing the artefact without touching the product's meaning model; lets `/gestures` report honest per-gesture support |
| Stateless detector (Tasks IMAGE mode) | a multi-client HTTP server cannot honour VIDEO mode's monotonic-timestamp contract; both input types now share one path |
| Rejection in the decision layer, not the model | a 30-way softmax always yields a winner; the gate must be outside it |
| Registry file, not auto-deploy | a newly trained model must never become live without review |

See `ENGINEERING_AUDIT.md` for the defects each decision addresses.
