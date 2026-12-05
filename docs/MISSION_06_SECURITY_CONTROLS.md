# Signary Mission 06 — Security Controls, Storage & Audit Architecture

This document records the exact verified security controls present in Signary after Mission 06, alongside honest architectural boundaries where host infrastructure or future work is required.

---

## 1. Access Control & Operator Boundary (`backend/app/dataset_routes.py`)

All dataset mutation, deletion, retention purge, training, audit inspection, and model registry administration routes pass through `Depends(require_operator_access)`:

1. **Default-Closed Capture Lock:** If `SIGNARY_ENABLE_DATA_CAPTURE` is `false` (the default), every dataset/consent/audit/model-admin endpoint immediately rejects with `HTTP 403` (`code="dataset_capture_disabled"`) and emits only a stdout structured warning — **creating zero directories or files inside `SIGNARY_DATA_DIR`**.
2. **Constant-Time Bearer Validation:** When `SIGNARY_OPERATOR_TOKEN` is configured, `Authorization: Bearer <token>` is compared using `hmac.compare_digest` (mitigating timing side-channels). Missing/invalid tokens return `403 operator_auth_required` and record a sanitized `denied_invalid_token` audit event (never storing the submitted token).
3. **Reverse-Proxy Loopback Anti-Spoofing (New in M06):** When `SIGNARY_OPERATOR_TOKEN` is unset (intended solely for direct local loopback development), any request containing `X-Forwarded-For` or `Forwarded` headers is **rejected (`403 operator_auth_required`)**, preventing a TLS/reverse proxy on `127.0.0.1` from inadvertently granting external callers loopback privileges. Non-loopback client IPs (`not in {"127.0.0.1", "::1", "localhost", "testclient"}`) are also rejected.

---

## 2. Transport Security & Browser Context

- **Browser Camera Restriction (`frontend/src/lib/useCamera.ts`):** Checks `window.isSecureContext`; refuses camera activation outside `localhost` or `HTTPS`.
- **Same-Origin Architecture:** Built frontend static assets are served directly from the FastAPI application (`frontend_dist/`), avoiding wildcard cross-origin API exposure; CORS (`backend/app/main.py`) allows only `http://localhost:5173` and `http://127.0.0.1:5173`.
- **Production TLS Boundary:** Uvicorn serves plain HTTP on localhost. Any multi-machine, LAN, or public deployment **MUST** terminate **TLS 1.2+** at a trusted reverse proxy (`Nginx`, `Caddy`, cloud load balancer) AND configure `SIGNARY_OPERATOR_TOKEN` so neither video frames nor Bearer credentials cross networks in cleartext.

---

## 3. HTTP Security Headers (`backend/app/main.py`)

Verified directly in `request_context` HTTP middleware:

| Header | Emitted by `main.py`? | Value / Notes |
|---|---|---|
| `X-Request-Id` | **Yes** | Validated caller ID (`^[A-Za-z0-9_-]{8,64}$`) or fresh UUID hex |
| `X-Response-Time-Ms` | **Yes** | Wall-clock request duration in ms |
| `X-Content-Type-Options` | **Yes** | `nosniff` |
| `X-Frame-Options` | **Yes** | `SAMEORIGIN` |
| `Referrer-Policy` | **Yes** | `strict-origin-when-cross-origin` |
| `Content-Security-Policy` | **No (Gap)** | **Not yet emitted by `main.py`.** Set `CSP` at the reverse proxy (`default-src 'self'`, `img-src 'self' data: blob:`, etc.) or add middleware CSP before internet exposure. |

---

## 4. Storage Security, Encryption & Permission Gaps

- **Current On-Disk Storage State:** When `SIGNARY_ENABLE_DATA_CAPTURE=true`, Signary stores raw PNG files (`data/raw/<dataset_id>/<label>/<sample_id>.png`), derived `79`-float feature vectors (`manifest.jsonl`), `consent_records.jsonl`, and `security_audit.jsonl` as **plaintext local files** under `SIGNARY_DATA_DIR`.
- **Key Management / Application-Layer Encryption Gap:** Signary does **not** currently implement native application-layer encryption-at-rest (e.g., envelope encryption with KMS / per-file AEAD keys). Confidentiality at rest currently relies on **OS full-disk encryption (BitLocker / LUKS / FileVault)** plus strict directory permissions.
- **Filesystem Permission Boundary:** `SecurityAuditLog` calls `os.chmod(self.log_path, 0o600)` after append when `os.name != "nt"`. On Windows hosts, `os.chmod` only controls read-only attributes and does **not** isolate NTFS ACLs across local OS users — operators on shared Windows workstations must restrict NTFS ACLs on `SIGNARY_DATA_DIR` explicitly.
- **Secret Hygiene:**
  - `SIGNARY_OPERATOR_TOKEN` is read exclusively from environment variables (`Settings`) and held in frontend React memory only (verified absent from `localStorage`/`sessionStorage`).
  - Operator tokens never appear in `SecurityAuditLog`, JSON logs, or `/api/v1/models` responses.
- **Artifact Integrity & Input Guards:**
  - Prebuilt `signary-cnn-v1` registry artifacts verify SHA-256 checksums on load (`app/model_registry.py`); `signary-cnn-v1` remains `failed_evaluation` / unusable.
  - All dataset identifiers (`dataset_id`, `label`, `subject_id`, `session_id`, `sample_id`) validate strictly against `^[a-zA-Z0-9_-]{1,64}$` and canonical `.resolve().is_relative_to(...)` path confinement.
  - All Pydantic operator schemas (`SampleCaptureRequest`, `ConsentWithdrawRequest`, `RetentionPurgeRequest`, `TrainRequest`, `RollbackRequest`, `SequenceRequest`) use `ConfigDict(extra="forbid")` or explicit bounds/regexes.

---

## 5. Sanitized Hash-Chained Security Audit Log (`backend/app/privacy_audit.py`)

When `SIGNARY_ENABLE_DATA_CAPTURE=true`, operator auth, dataset access, sample capture, consent grant/withdrawal, sample/subject deletion, retention purges, model training, promotion, and rollback write to `SIGNARY_DATA_DIR/audit/security_audit.jsonl`:

- **Sanitization & Redaction (`FORBIDDEN_AUDIT_KEYS`):** Recursively replaces values for `image`, `image_base64`, `imagebase64`, `frame`, `frames`, `feature_vector`, `landmarks`, `token`, `authorization`, `password`, `secret`, and `operator_token` with `"[REDACTED]"`. Strings `>256` chars are truncated; sequences `>16` items become `"[redacted_sequence len=N]"`.
- **SHA-256 Hash Chaining:** Each entry computes `entry_hash = SHA256(prev_hash + canonical_payload)` starting from `"0" * 64`. `SecurityAuditLog.verify_chain()` and `GET /api/v1/audit/events` (`chainIntact`, `totalEvents`) detect line edits, deletions, or insertions.
- **Honest Non-Repudiation Limit:** Hash chaining on a writable local host detects accidental corruption or partial tampering, **NOT** a privileged OS/root attacker who rewrites the entire file from line 1. Non-repudiation in production requires shipping stdout JSON logs / audit events to an external **append-only WORM bucket or SIEM**.
