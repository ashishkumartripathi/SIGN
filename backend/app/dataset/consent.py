"""Purpose-specific, versioned consent ledger with revocation & collection gating."""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ALLOWED_PURPOSES = frozenset(
    {
        "landmark_training",
        "gesture_evaluation",
        "temporal_training",
    }
)

_SAFE_SLUG = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")


class ConsentError(ValueError):
    """Raised when consent validation fails or consent was previously withdrawn."""

    def __init__(self, code: str, message: str, status_code: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def validate_consent_purpose(purpose: str) -> str:
    if purpose not in ALLOWED_PURPOSES:
        raise ConsentError(
            "invalid_consent_purpose",
            f"Unsupported consent purpose {purpose!r}. Allowed: {sorted(ALLOWED_PURPOSES)}.",
            status_code=400,
        )
    return purpose


def validate_consent_version(version: str) -> str:
    if not isinstance(version, str) or not _SAFE_SLUG.match(version):
        raise ConsentError(
            "invalid_consent_version",
            "consent_version must match [a-zA-Z0-9_.-] (1..64 chars).",
            status_code=400,
        )
    return version


class ConsentLedger:
    """Append-only ledger tracking consent grants and revocations per subject."""

    def __init__(self, data_dir: Path) -> None:
        self.consent_dir = (Path(data_dir) / "consent").resolve()
        self.ledger_path = self.consent_dir / "consent_records.jsonl"
        self._lock = threading.Lock()

    def _load_events(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        return events

    def _append_event(self, event: dict[str, Any]) -> None:
        self.consent_dir.mkdir(parents=True, exist_ok=True)
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def get_subject_status(
        self,
        subject_id: str,
        *,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute current consent status for ``subject_id`` from ledger history."""
        with self._lock:
            events = self._load_events()

        relevant = [e for e in events if e.get("subject_id") == subject_id]
        if dataset_id is not None:
            relevant = [
                e for e in relevant if e.get("dataset_id") in (None, "*", dataset_id)
            ]

        withdrawn = False
        withdrawn_at: str | None = None
        last_reason: str | None = None
        active_purposes: set[str] = set()
        last_consent_id: str | None = None

        for ev in relevant:
            action = ev.get("action")
            if action == "withdraw":
                withdrawn = True
                withdrawn_at = ev.get("recorded_at")
                last_reason = ev.get("reason")
                active_purposes.clear()
            elif action == "grant":
                if not ev.get("reconsented", False) and withdrawn:
                    # Explicit grant event marked reconsented is required to reactivate
                    continue
                withdrawn = False
                withdrawn_at = None
                last_consent_id = ev.get("consent_id")
                if ev.get("purpose"):
                    active_purposes.add(str(ev["purpose"]))

        return {
            "subject_id": subject_id,
            "status": "withdrawn" if withdrawn else ("active" if relevant else "unrecorded"),
            "withdrawn": withdrawn,
            "withdrawn_at": withdrawn_at,
            "withdrawal_reason": last_reason,
            "active_purposes": sorted(active_purposes),
            "last_consent_id": last_consent_id,
            "event_count": len(relevant),
        }

    def verify_and_record_capture_consent(
        self,
        *,
        subject_id: str,
        dataset_id: str,
        consent_granted: bool,
        purpose: str = "landmark_training",
        consent_version: str = "1.0",
        allow_reconsent: bool = False,
    ) -> dict[str, Any]:
        """Enforce non-withdrawn consent and record purpose-bound capture authorization."""
        if not consent_granted:
            raise ConsentError(
                "consent_required",
                "Explicit user consent (consent_granted=true) is required before saving any sample locally.",
                status_code=403,
            )

        clean_purpose = validate_consent_purpose(purpose)
        clean_version = validate_consent_version(consent_version)

        with self._lock:
            events = self._load_events()
            subject_events = [
                e
                for e in events
                if e.get("subject_id") == subject_id
                and e.get("dataset_id") in (None, "*", dataset_id)
            ]
            currently_withdrawn = False
            for ev in subject_events:
                if ev.get("action") == "withdraw":
                    currently_withdrawn = True
                elif ev.get("action") == "grant" and ev.get("reconsented"):
                    currently_withdrawn = False

            if currently_withdrawn and not allow_reconsent:
                raise ConsentError(
                    "consent_withdrawn",
                    f"Consent for participant '{subject_id}' was withdrawn; further collection is blocked.",
                    status_code=403,
                )

            consent_id = f"cns_{uuid.uuid4().hex[:12]}"
            event = {
                "consent_id": consent_id,
                "action": "grant",
                "subject_id": subject_id,
                "dataset_id": dataset_id,
                "purpose": clean_purpose,
                "consent_version": clean_version,
                "reconsented": bool(allow_reconsent and currently_withdrawn),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_event(event)
            return event

    def withdraw_consent(
        self,
        *,
        subject_id: str,
        dataset_id: str | None = None,
        reason: str = "participant_request",
    ) -> dict[str, Any]:
        """Record an irrevocable withdrawal event blocking subsequent sample collection."""
        with self._lock:
            event = {
                "consent_id": f"wdr_{uuid.uuid4().hex[:12]}",
                "action": "withdraw",
                "subject_id": subject_id,
                "dataset_id": dataset_id or "*",
                "reason": str(reason)[:128],
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_event(event)
            return event
