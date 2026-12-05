"""Purpose-specific, versioned consent ledger & pseudonymous participant registry."""

from __future__ import annotations

import json
import os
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
        "research_sharing",
    }
)

_SAFE_SLUG = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")
_SAFE_PARTICIPANT_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_ALLOWED_PROFICIENCY = frozenset({"unknown", "beginner", "intermediate", "fluent", "native"})
_ALLOWED_DOMINANT_HAND = frozenset({"unknown", "right", "left", "ambidextrous"})


class ConsentError(ValueError):
    """Raised when consent validation, enrollment, or revocation checks fail."""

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


def validate_pseudonymous_id(participant_id: str, field_name: str = "participant_id") -> str:
    """Validate that a participant ID is a non-PII pseudonymous slug."""
    if not isinstance(participant_id, str) or not _SAFE_PARTICIPANT_ID.match(participant_id):
        raise ConsentError(
            "invalid_participant_id",
            f"'{field_name}' must be a pseudonymous identifier matching [a-zA-Z0-9_-] (1..64 chars); names/emails are disallowed.",
            status_code=400,
        )
    return participant_id


class ConsentLedger:
    """Append-only consent ledger and separated pseudonymous participant store."""

    def __init__(self, data_dir: Path) -> None:
        self.consent_dir = (Path(data_dir) / "consent").resolve()
        self.ledger_path = self.consent_dir / "consent_records.jsonl"
        self.participants_path = self.consent_dir / "participants.jsonl"
        self._lock = threading.Lock()

    def _load_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    def _load_events(self) -> list[dict[str, Any]]:
        return self._load_jsonl(self.ledger_path)

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        self.consent_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _rewrite_jsonl_atomic(self, path: Path, records: list[dict[str, Any]]) -> None:
        if not path.exists() and not records:
            return
        self.consent_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp, path)

    def _append_event(self, event: dict[str, Any]) -> None:
        self._append_jsonl(self.ledger_path, event)

    # ------------------------------------------------------------------
    # Explicit pseudonymous participant enrollment (no PII, no auto-enroll)
    # ------------------------------------------------------------------
    def enroll_participant(
        self,
        *,
        participant_id: str,
        preferred_hand: str = "unknown",
        signer_proficiency: str = "unknown",
        language_experience: str = "unknown",
        protocol_version: str = "1.0",
    ) -> dict[str, Any]:
        """Explicitly enroll a pseudonymous participant without storing identity documents."""
        safe_pid = validate_pseudonymous_id(participant_id, "participant_id")
        hand = (preferred_hand or "unknown").lower()
        if hand not in _ALLOWED_DOMINANT_HAND:
            raise ConsentError(
                "invalid_participant_metadata",
                f"preferred_hand must be one of {sorted(_ALLOWED_DOMINANT_HAND)}.",
                status_code=400,
            )
        prof = (signer_proficiency or "unknown").lower()
        if prof not in _ALLOWED_PROFICIENCY:
            raise ConsentError(
                "invalid_participant_metadata",
                f"signer_proficiency must be one of {sorted(_ALLOWED_PROFICIENCY)}.",
                status_code=400,
            )
        safe_proto = validate_consent_version(protocol_version)
        clean_lang = str(language_experience or "unknown")[:64]

        with self._lock:
            existing = self._load_jsonl(self.participants_path)
            if any(p.get("participant_id") == safe_pid for p in existing):
                raise ConsentError(
                    "participant_already_enrolled",
                    f"Participant '{safe_pid}' is already enrolled.",
                    status_code=409,
                )
            record = {
                "participant_id": safe_pid,
                "preferred_hand": hand,
                "signer_proficiency": prof,
                "language_experience": clean_lang,
                "protocol_version": safe_proto,
                "enrolled_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_jsonl(self.participants_path, record)
            return record

    def get_participant(self, participant_id: str) -> dict[str, Any] | None:
        safe_pid = validate_pseudonymous_id(participant_id, "participant_id")
        with self._lock:
            rows = self._load_jsonl(self.participants_path)
        for row in rows:
            if row.get("participant_id") == safe_pid:
                return row
        return None

    def is_enrolled(self, participant_id: str) -> bool:
        return self.get_participant(participant_id) is not None

    def delete_participant_record(self, participant_id: str) -> bool:
        """Remove participant enrollment profile from participants.jsonl."""
        safe_pid = validate_pseudonymous_id(participant_id, "participant_id")
        with self._lock:
            if not self.participants_path.exists():
                return False
            rows = self._load_jsonl(self.participants_path)
            kept = [r for r in rows if r.get("participant_id") != safe_pid]
            if len(kept) == len(rows):
                return False
            self._rewrite_jsonl_atomic(self.participants_path, kept)
            return True

    # ------------------------------------------------------------------
    # Consent state evaluation (supports global and purpose-specific grants)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_status(
        events: list[dict[str, Any]],
        subject_id: str,
        *,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        relevant = [e for e in events if e.get("subject_id") == subject_id]
        if dataset_id is not None:
            relevant = [
                e for e in relevant if e.get("dataset_id") in (None, "*", dataset_id)
            ]

        global_withdrawn = False
        withdrawn_at: str | None = None
        last_reason: str | None = None
        # Maps purpose -> {"consent_id", "consent_version", "dataset_id", "recorded_at"}
        active_purpose_records: dict[str, dict[str, Any]] = {}
        withdrawn_purposes: set[str] = set()
        last_consent_id: str | None = None

        for ev in relevant:
            action = ev.get("action")
            ev_purpose = ev.get("purpose")
            if action == "withdraw":
                withdrawn_at = ev.get("recorded_at")
                last_reason = ev.get("reason")
                if ev_purpose:
                    p_str = str(ev_purpose)
                    withdrawn_purposes.add(p_str)
                    active_purpose_records.pop(p_str, None)
                else:
                    global_withdrawn = True
                    withdrawn_purposes.update(active_purpose_records.keys())
                    active_purpose_records.clear()
            elif action == "grant":
                p_str = str(ev_purpose) if ev_purpose else ""
                is_reconsent = bool(ev.get("reconsented", False))
                blocked_by_withdrawal = global_withdrawn or (p_str in withdrawn_purposes)
                if blocked_by_withdrawal and not is_reconsent:
                    continue
                if is_reconsent:
                    global_withdrawn = False
                    if p_str:
                        withdrawn_purposes.discard(p_str)
                last_consent_id = ev.get("consent_id")
                if p_str:
                    active_purpose_records[p_str] = {
                        "consent_id": ev.get("consent_id"),
                        "consent_version": ev.get("consent_version"),
                        "dataset_id": ev.get("dataset_id", "*"),
                        "recorded_at": ev.get("recorded_at"),
                    }

        any_withdrawn = global_withdrawn or (len(withdrawn_purposes) > 0 and not active_purpose_records)
        return {
            "subject_id": subject_id,
            "status": (
                "withdrawn"
                if any_withdrawn
                else ("active" if active_purpose_records else ("withdrawn" if withdrawn_purposes else ("active" if relevant else "unrecorded")))
            ),
            "withdrawn": global_withdrawn or bool(withdrawn_purposes and not active_purpose_records),
            "global_withdrawn": global_withdrawn,
            "withdrawn_purposes": sorted(withdrawn_purposes),
            "withdrawn_at": withdrawn_at,
            "withdrawal_reason": last_reason,
            "active_purposes": sorted(active_purpose_records.keys()),
            "active_purpose_records": active_purpose_records,
            "last_consent_id": last_consent_id,
            "event_count": len(relevant),
        }

    def get_subject_status(
        self,
        subject_id: str,
        *,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """Compute current consent status and active purpose map for ``subject_id``."""
        with self._lock:
            events = self._load_events()
        info = self._compute_status(events, subject_id, dataset_id=dataset_id)
        # Do not expose extra internal dict keys unnecessarily on public API summary while keeping active_purposes
        enrolled = self.get_participant(subject_id) is not None if _SAFE_PARTICIPANT_ID.match(str(subject_id)) else False
        return {
            "subject_id": info["subject_id"],
            "enrolled": enrolled,
            "status": info["status"],
            "withdrawn": info["withdrawn"],
            "global_withdrawn": info["global_withdrawn"],
            "withdrawn_purposes": info["withdrawn_purposes"],
            "withdrawn_at": info["withdrawn_at"],
            "withdrawal_reason": info["withdrawal_reason"],
            "active_purposes": info["active_purposes"],
            "last_consent_id": info["last_consent_id"],
            "event_count": info["event_count"],
        }

    def grant_consent(
        self,
        *,
        subject_id: str,
        purpose: str,
        consent_version: str = "1.0",
        dataset_id: str = "*",
        consent_granted: bool = True,
        allow_reconsent: bool = False,
        require_enrolled: bool = True,
    ) -> dict[str, Any]:
        """Explicitly record a purpose-specific, versioned consent grant."""
        safe_pid = validate_pseudonymous_id(subject_id, "subject_id")
        if not consent_granted:
            raise ConsentError(
                "consent_required",
                "Explicit user consent (consent_granted=true) is required.",
                status_code=403,
            )
        clean_purpose = validate_consent_purpose(purpose)
        clean_version = validate_consent_version(consent_version)

        with self._lock:
            if require_enrolled:
                participants = self._load_jsonl(self.participants_path)
                if not any(p.get("participant_id") == safe_pid for p in participants):
                    raise ConsentError(
                        "participant_not_enrolled",
                        f"Participant '{safe_pid}' must be explicitly enrolled before granting dataset consent.",
                        status_code=403,
                    )
            events = self._load_events()
            status_now = self._compute_status(events, safe_pid, dataset_id=dataset_id)
            purpose_blocked = status_now["global_withdrawn"] or (
                clean_purpose in status_now["withdrawn_purposes"]
            )
            if purpose_blocked and not allow_reconsent:
                raise ConsentError(
                    "consent_withdrawn",
                    f"Consent for participant '{safe_pid}' was withdrawn; pass allow_reconsent=true for explicit re-consent.",
                    status_code=403,
                )

            event = {
                "consent_id": f"cns_{uuid.uuid4().hex[:12]}",
                "action": "grant",
                "subject_id": safe_pid,
                "dataset_id": dataset_id or "*",
                "purpose": clean_purpose,
                "consent_version": clean_version,
                "reconsented": bool(allow_reconsent and purpose_blocked),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_event(event)
            return event

    def verify_active_purpose_consent(
        self,
        *,
        subject_id: str,
        purpose: str,
        dataset_id: str | None = None,
        require_enrolled: bool = True,
    ) -> dict[str, Any]:
        """Verify enrollment + non-withdrawn active consent specifically matching ``purpose``."""
        safe_pid = validate_pseudonymous_id(subject_id, "subject_id")
        clean_purpose = validate_consent_purpose(purpose)

        with self._lock:
            if require_enrolled:
                participants = self._load_jsonl(self.participants_path)
                if not any(p.get("participant_id") == safe_pid for p in participants):
                    raise ConsentError(
                        "participant_not_enrolled",
                        f"Participant '{safe_pid}' is not enrolled; automatic enrollment is forbidden.",
                        status_code=403,
                    )
            events = self._load_events()

        info = self._compute_status(events, safe_pid, dataset_id=dataset_id)
        if info["global_withdrawn"] or clean_purpose in info["withdrawn_purposes"]:
            raise ConsentError(
                "consent_withdrawn",
                f"Consent for participant '{safe_pid}' (purpose={clean_purpose!r}) was withdrawn; further collection is blocked.",
                status_code=403,
            )

        rec = info["active_purpose_records"].get(clean_purpose)
        if not rec:
            raise ConsentError(
                "consent_purpose_not_granted",
                f"Participant '{safe_pid}' lacks active consent specifically for purpose '{clean_purpose}'. Active purposes: {info['active_purposes']}.",
                status_code=403,
            )
        return {
            "consent_id": rec["consent_id"],
            "consent_purpose": clean_purpose,
            "consent_version": rec["consent_version"],
            "dataset_id": rec["dataset_id"],
            "recorded_at": rec["recorded_at"],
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
        """Enforce non-withdrawn consent and record purpose-bound capture authorization (M06 compat)."""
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
            status_now = self._compute_status(events, subject_id, dataset_id=dataset_id)
            blocked = status_now["global_withdrawn"] or (
                clean_purpose in status_now["withdrawn_purposes"]
            )
            if blocked and not allow_reconsent:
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
                "reconsented": bool(allow_reconsent and blocked),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_event(event)
            return event

    def withdraw_consent(
        self,
        *,
        subject_id: str,
        dataset_id: str | None = None,
        purpose: str | None = None,
        reason: str = "participant_request",
    ) -> dict[str, Any]:
        """Record a withdrawal event blocking future capture globally or for one purpose."""
        clean_purpose = validate_consent_purpose(purpose) if purpose else None
        with self._lock:
            event = {
                "consent_id": f"wdr_{uuid.uuid4().hex[:12]}",
                "action": "withdraw",
                "subject_id": subject_id,
                "dataset_id": dataset_id or "*",
                "purpose": clean_purpose,
                "reason": str(reason)[:128],
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            self._append_event(event)
            return event
