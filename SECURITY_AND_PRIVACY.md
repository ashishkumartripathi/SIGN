# Security & Privacy Controls — SignScribe

## 1. Privacy Principles
- **Local-First Inference**: All computer vision and ML classification run locally in the Python backend using open-source models (MediaPipe + Scikit-learn + TensorFlow/Keras). No camera frames or images are sent to third-party cloud AI APIs.
- **Zero Implicit Capture**: Live webcam frames processed by `/api/v1/predict/frame` are held only in memory for the duration of the request and immediately discarded. Nothing is written to disk.
- **Consent-Gated Dataset Collection**: Saving samples to `/api/v1/dataset/samples` requires an explicit `consent_granted: true` flag triggered by a visible user consent acknowledgment in the Dataset Studio UI.

## 2. Input Validation & Upload Hardening
- **Upload Size Limit**: `MAX_CONTENT_LENGTH` enforced at `5 MB` (configurable via `SIGNSCRIBE_MAX_UPLOAD_BYTES`).
- **Base64 Payload Guard**: Strips optional `data:image/<fmt>;base64,` prefixes safely, enforces maximum encoded string length before decoding, and catches malformed padding.
- **Image Format & Dimension Verification**: Uses Pillow `Image.verify()` + full decode check; restricts allowed formats to `JPEG`, `PNG`, `WEBP`, `BMP`; enforces min (`32×32`) and max (`4096×4096`) dimensions to prevent decompression bombs (`Image.MAX_IMAGE_PIXELS` bounded).
- **Path Traversal Prevention**: Dataset names, gesture IDs, and model version identifiers are validated against strict allowlist regexes (`^[a-zA-Z0-9_-]{1,64}$`) and resolved paths are verified to stay within configured root directories (`Path.resolve().is_relative_to(...)`).

## 3. API & Server Hardening
- **Production Server Mode**: `debug=False` by default; debug mode only enabled explicitly via environment variable (`SIGNSCRIBE_DEBUG=true`).
- **CORS Restriction**: Allowed origins configured via `SIGNSCRIBE_CORS_ORIGINS` (defaulting to local Vite/app origins `http://localhost:5173,http://127.0.0.1:5173,http://localhost:5000`), replacing upstream wildcard `CORS(app)`.
- **Sanitized Error Handling**: Internal exceptions and file system paths are logged server-side with structured request context and never returned in HTTP error responses (`{"error": {"code": ..., "message": ...}}`).
- **Security Headers**: Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: strict-origin-when-cross-origin`.
