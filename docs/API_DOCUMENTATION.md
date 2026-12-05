# API DOCUMENTATION — v1

Base path: `/api/v1` · Interactive schema: `/api/docs` · OpenAPI JSON: `/api/openapi.json`

A recognition that produced an answer returns **200** even when the answer is
`no_hand`, `unknown` or `uncertain`. Those are results, not transport failures — a
client that treats them as errors cannot render the states the product must show.

## Conventions

**Request id.** Send `X-Request-Id` (8–64 chars, alphanumeric plus `-`/`_`). Invalid
values are replaced with a server-generated id. The effective id is always returned
in `X-Request-Id` and inside error bodies, so a user-visible failure maps to exactly
one server log line.

**Timing.** `X-Response-Time-Ms` is returned on every response.

**Errors.**

```json
{ "error": { "code": "payload_too_large",
             "message": "Uploaded payload exceeds the 8.0 MB limit.",
             "requestId": "9f2c…" } }
```

| HTTP | `code` | Meaning |
|---:|---|---|
| 400 | `invalid_request` | missing field, wrong content type, unusable body |
| 404 | `not_found` | unknown path |
| 405 | `method_not_allowed` | wrong verb |
| 413 | `payload_too_large` | over the configured budget |
| 415 | `unsupported_media_type` | not PNG/JPEG/WebP/BMP, or animated GIF |
| 422 | `validation_error` | schema violation (`details[]` lists fields) |
| 422 | `image_decode_failed` | corrupt or undecodable image |
| 422 | `image_dimensions_too_large` | pixel budget exceeded |
| 500 | `inference_failed` | engine error (no internals leaked) |
| 500 | `internal_error` | unhandled (no internals leaked) |
| 503 | `model_unavailable` | registry/classifier/detector not loaded |
| 503 | `inference_busy` | pool saturated; retry |

---

## GET /api/v1/health

```json
{ "status": "ok",
  "version": "1.0.0",
  "uptimeSeconds": 41.2,
  "checks": { "registry": "ok", "classifier": "ok", "detector": "ok" },
  "model": { "id": "signary-cnn-v1", "version": "1.0.0", "loaded": true },
  "engines": 2 }
```

`status` is `ok` only when classifier, detector and at least one engine are ready.
A failed load leaves the process running as `degraded` so this endpoint can explain
itself instead of the container dying silently.

## GET /api/v1/gestures

The vocabulary, with honest per-gesture `modelSupport`.

```json
{ "schemaVersion": 1,
  "scope": { "summary": "…", "isFullLanguageTranslation": false,
             "supportsMotion": false, "supportsGrammar": false,
             "supportsFacialExpression": false, "notes": "…" },
  "counts": { "letters": 26, "controls": 3, "total": 29 },
  "motionLetters": ["j", "z"],
  "gestures": [
    { "id": "letter_a", "label": "A", "display": "A", "kind": "letter",
      "meaning": "Letter A",
      "handConfiguration": "Closed fist, thumb resting alongside the index finger.",
      "limitations": "Requires the full handshape to be visible; …",
      "modelSupport": { "supported": true, "rawClasses": ["A"],
                        "trainSamples": null, "trainSamplesKnown": false },
      "tags": ["fingerspelling"] }
  ] }
```

`trainSamples` is `null` because the inherited artefact recorded no per-class counts.
Inventing a number would be worse than admitting the gap.

## GET /api/v1/model/info

```json
{ "model": { "id": "signary-cnn-v1", "version": "1.0.0", "architecture": "…",
             "inputSize": 64, "classCount": 30, "rawClasses": ["A","A_aug","B", "…"],
             "sha256": { "keras": "271becc…" }, "provenance": { "…": "…" },
             "metrics": { "…": "…" }, "decisionPolicy": { "…": "…" } },
  "decisionPolicy": { "confidenceThreshold": 0.55, "marginThreshold": 0.2,
                      "handDetectionConfidence": 0.55, "cropPadding": 0.28,
                      "minHandFraction": 0.04 },
  "runtime": { "engines": 2, "registry": "ok", "classifier": "ok",
               "detector": "ok", "startupError": null } }
```

`metrics` is `{}` until a real evaluation has been registered. It is never populated
with estimates.

## POST /api/v1/predict/image

`multipart/form-data` with a `file` field (plus optional `includePreview`), **or**
`application/json` with `imageBase64`.

```bash
curl -X POST http://localhost:8000/api/v1/predict/image \
     -F "file=@hand.jpg"
```

Limits: 8 MB, 24 MP, PNG/JPEG/WebP/BMP. `Content-Length` is checked before the body
is buffered and the decoded length is re-checked, so a lying header cannot force an
unbounded allocation.

## POST /api/v1/predict/frame

```json
{ "image": "data:image/jpeg;base64,<...>",
  "includePreview": false,
  "confidenceThreshold": 0.55,
  "marginThreshold": 0.20 }
```

`image` is required (min 32 chars, max the base64 budget). Threshold overrides are
bounded to `[0.2, 0.99]` and `[0, 0.99]` so a client cannot disable rejection and
manufacture confident-looking output. Unknown fields are rejected (`extra="forbid"`).

## Prediction payload

```json
{ "status": "recognized",
  "gesture": { "id": "letter_a", "label": "A", "display": "A",
               "kind": "letter", "meaning": "Letter A", "limitations": "…" },
  "confidence": 0.9341,
  "margin": 0.8122,
  "rejection": { "reason": null, "confidenceAccepted": true },
  "alternatives": [ { "id": "letter_a", "label": "A", "display": "A",
                      "kind": "letter", "meaning": "Letter A",
                      "confidence": 0.9341 } ],
  "hand": { "detected": true, "count": 1, "handedness": "Right",
            "score": 0.99,
            "bbox": { "x": 0.31, "y": 0.22, "w": 0.52, "h": 0.52 },
            "tooSmall": false,
            "landmarks": [[0.412, 0.688], "… 21 pairs"] },
  "frame": { "width": 640, "height": 480 },
  "timing": { "detect": 28.4, "classify": 11.2, "total": 41.1 },
  "source": "frame",
  "model": { "id": "signary-cnn-v1", "version": "1.0.0" } }
```

| `status` | `gesture` | Meaning |
|---|---|---|
| `recognized` | present | passed both gates |
| `uncertain` | `null` | plausible, not safe — **do not insert** |
| `unknown` | `null` | nothing in the vocabulary explains it |
| `rest` | rest gesture | hand at rest, nothing to insert |
| `no_hand` | `null` | no hand in frame |

`alternatives` is the top five ranked candidates regardless of status, so a client
can show *why* a result was rejected. `landmarks` are 21 normalised `(x, y)` pairs in
the coordinate space of the submitted frame — the frontend draws them over the
preview.

`rejection.reason` ∈ `no_hand_detected`, `low_confidence`, `low_margin`,
`hand_too_small`, `rest_ambiguous`, `no_candidates`.

## Client contract notes

- Treat a non-200 as a transport/validation failure and a `status` field as the
  product answer. Do not retry 422 or 413.
- Retry 503 `inference_busy` with backoff; it means the pool is leased, not broken.
- Insert text only on `recognized`, and only after your own stability window.
- `confidence` is a softmax score, **not** a calibrated probability of correctness.

## Versioning

`/api/v1` is additive-only within a major version. A breaking change to the
prediction payload requires `/api/v2`. The frontend reads thresholds from
`/model/info` rather than hard-coding them, so server-side policy changes do not
silently desynchronise the UI.
