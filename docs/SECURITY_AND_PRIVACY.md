# SECURITY AND PRIVACY

## 1. Privacy posture

**Images are processed in memory and discarded.** No frame, upload or crop is written
to disk by the serving path. The only persistence is:
- model artefacts in `backend/models/`, and
- the server's own log stream.

**Logs contain metadata, not pixels.** A prediction log line carries status, label,
confidence, source and timings — never the image, the base64 payload, or the crop.
`debugPreview` is returned to the client that asked for it and is not logged.

**No accounts, no analytics, no third-party calls in the recognition path.** The
landing page loads Google Fonts (see `THIRD_PARTY_NOTICES.md`); the application and
API make no outbound request.

**No paid external AI API.** The entire recognition path is local and open-source.

### Data collection

There is **no** sample-collection endpoint in this build. `SIGNARY_ENABLE_DATA_CAPTURE`
exists as a settings flag and defaults to `false`; nothing reads it yet. Adding a
capture path requires, at minimum: explicit per-session consent in the UI, local-only
storage, a visible record of what was stored, and a delete control. Shipping the flag
without the workflow would be worse than not having it.

## 2. Threat model

| Threat | Control |
|---|---|
| Oversized upload → memory exhaustion | `Content-Length` checked before buffering; decoded length re-checked; `MAX_CONTENT_LENGTH` equivalent at 8 MB |
| Decompression bomb | `Image.MAX_IMAGE_PIXELS` set to the pixel budget; `DecompressionBombError` mapped to `ImageTooLarge` |
| Code execution via image parser | Pillow only; format allowlisted by magic bytes before decode; animated GIF refused; no `eval`, no subprocess |
| Path traversal | `/docs/{filename}` rejects separators and leading dots, then resolves and requires containment. SPA catch-all resolves and requires containment. |
| Error-based information disclosure | Client gets a stable `code` and a generic message. Exception text, paths and stack frames go to logs only. Asserted by `test_internal_error_is_not_leaked`. |
| Log injection | `X-Request-Id` restricted to `[A-Za-z0-9_-]{8,64}`; anything else replaced |
| CSRF / cross-origin misuse | CORS allowlist from config (no wildcard); `allow_credentials=False`; both SPA and API share one origin in production |
| Model substitution | Registry verifies SHA-256 of the weights at startup; mismatch refuses to start |
| Malicious client disabling rejection | Threshold overrides bounded to `[0.2, 0.99]`; `extra="forbid"` rejects unknown fields |
| Inference flooding | Bounded engine pool; `inference_busy` 503 instead of an unbounded queue |
| Debug server exposure | `SIGNARY_DEBUG` defaults false; ASGI server, not `app.run(debug=True)` |

### Explicitly *not* addressed

- **No authentication or rate limiting.** This is a local-first tool; it binds to
  localhost. Exposing it to a network requires a reverse proxy with auth and per-IP
  rate limits first.
- **No TLS.** Terminate TLS at a proxy. `getUserMedia` requires a secure context, so
  a LAN deployment must use HTTPS or the camera will not open.
- **No audit trail of predictions.** Deliberate: an audit log of what a user signed
  would be a privacy liability.

## 3. Upload validation order

1. `Content-Length` vs budget (reject early, before buffering).
2. Magic-byte sniff → MIME. Nothing trusts the client's `Content-Type`.
3. Allowlist check; animated GIF refused.
4. Pixel budget enforced through Pillow's bomb guard.
5. Decode, EXIF-orient, convert to RGB.
6. Re-check decoded byte length.

Each step has a test. See `TESTING_REPORT.md` §2.

## 4. Deployment expectations

- Bind to `127.0.0.1` by default. `--host 0.0.0.0` is a deliberate operator decision
  and should be paired with a proxy.
- Run as an unprivileged user.
- `SIGNARY_CORS_ORIGINS` should list only the origins that actually serve the SPA.
- Never commit `.env`. `.gitignore` covers it; `.env.example` documents the keys.

## 5. Dependency and licence risk

`THIRD_PARTY_NOTICES.md` records every dependency, model bundle and dataset. One item
is unresolved and is a **release blocker for commercial use**: the evaluation corpus
declares no licence (`DATASET_DOCUMENTATION.md` §3).

## 6. Residual risks

1. **A wrong letter is not a security failure but is a harm.** The model currently
   performs at chance; the product must not be used for real communication until
   `AI_MODEL_CARD.md` §9 is complete.
2. **MediaPipe and TensorFlow are large, native-surface dependencies.** They are
   pinned, but supply-chain review before public deployment is advisable.
3. **No security review has been performed by an independent party.** This document
   describes controls designed and tested by the same author.
