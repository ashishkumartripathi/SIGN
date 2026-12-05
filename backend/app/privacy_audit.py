"""Sanitized, hash-chained security audit logger for dataset, consent, and operator events.

Note on tamper-resistance:
    This module writes append-only JSONL records under ``SIGNARY_DATA_DIR/audit/``
    with SHA-256 hash chaining (``prev_hash`` -> ``entry_hash``) so accidental
    corruption or post-hoc edits can be detected via :meth:`verify_chain`.
    However, local files on a writable host filesystem are NOT tamper-proof
    against a privileged OS adversary; production deployments requiring
    non-repudiation must forward audit events to an external WORM / SIEM sink.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .logging_setup import current_request_id

FORBIDDEN_AUDIT_KEYS = frozenset(
    {
        "image",
        "image_base64",
        "imagebase64",
        "frame",
        "frames",
        "feature_vector",
        "landmarks",
        "token",
        "authorization",
        "password",
        "secret",
        "operator_token",
    }
)


def _sanitize_details(details: dict[str, Any] | None) -> dict[str, Any]:
    if not details:
        return {}
    clean: dict[str, Any] = {}
    for k, v in details.items():
        key = str(k)
        if key.lower() in FORBIDDEN_AUDIT_KEYS:
            clean[key] = "[REDACTED]"
            continue
        if isinstance(v, str) and len(v) > 256:
            clean[key] = v[:256] + "...[truncated]"
            continue
        if isinstance(v, dict):
            clean[key] = _sanitize_details(v)
            continue
        if isinstance(v, (list, tuple)) and len(v) > 16:
            clean[key] = f"[redacted_sequence len={len(v)}]"
            continue
        clean[key] = v
    return clean


class SecurityAuditLog:
    """Thread-safe hash-chained JSONL writer stored lazily inside data_dir/audit."""

    def __init__(self, data_dir: Path) -> None:
        self.audit_dir = (Path(data_dir) / "audit").resolve()
        self.log_path = self.audit_dir / "security_audit.jsonl"
        self._lock = threading.Lock()

    def _last_hash(self) -> str:
        if not self.log_path.exists():
            return "0" * 64
        last_line = ""
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    last_line = stripped
        if not last_line:
            return "0" * 64
        try:
            rec = json.loads(last_line)
            return str(rec.get("entry_hash") or ("0" * 64))
        except json.JSONDecodeError:
            return "0" * 64

    def record(
        self,
        *,
        event_type: str,
        outcome: str,
        actor: str = "operator",
        client_host: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_details = _sanitize_details(details)
        with self._lock:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
            prev_hash = self._last_hash()
            body = {
                "event_id": uuid.uuid4().hex,
                "ts": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "outcome": outcome,
                "actor": actor,
                "client_host": client_host or "unknown",
                "request_id": current_request_id(),
                "details": safe_details,
                "prev_hash": prev_hash,
            }
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
            entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            record = {**body, "entry_hash": entry_hash}

            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            try:
                if os.name == "posix":
                    os.chmod(self.log_path, 0o600)
            except OSError:
                pass
            return record

    def read_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if not self.log_path.exists():
                return []
            rows: list[dict[str, Any]] = []
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        rows.append(json.loads(stripped))
            return rows[-max(1, min(limit, 500)) :][::-1]

    def verify_chain(self) -> tuple[bool, int]:
        """Verify SHA-256 hash chaining across all recorded audit events."""
        with self._lock:
            if not self.log_path.exists():
                return True, 0
            expected_prev = "0" * 64
            count = 0
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rec = json.loads(stripped)
                    if rec.get("prev_hash") != expected_prev:
                        return False, count
                    stored_hash = rec.get("entry_hash")
                    body = {k: v for k, v in rec.items() if k != "entry_hash"}
                    recomputed = hashlib.sha256(
                        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    if stored_hash != recomputed:
                        return False, count
                    expected_prev = str(stored_hash)
                    count += 1
            return True, count
