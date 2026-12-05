"""Configurable temporal dataset quality validation, vocabulary checks, and annotation state machine."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..vocabulary import CORE_LANDMARK_MAP, REFERENCE_VOCABULARY_19

QUALITY_CHECK_VERSION = "1.0.0"
ANNOTATION_PROTOCOL_VERSION = "1.0.0"

ALLOWED_SIGN_LANGUAGES = frozenset({"ASL", "ISL", "BSL", "AUSLAN", "LSF", "OTHER"})
ALLOWED_VOCABULARIES = frozenset({"signary_19_ref", "core_12", "custom"})

ANNOTATION_STATES = frozenset(
    {
        "unannotated",
        "pending_review",
        "annotated",
        "independently_verified",
        "accepted",
        "rejected",
    }
)

VALID_ANNOTATION_TRANSITIONS: dict[str, frozenset[str]] = {
    "unannotated": frozenset({"pending_review", "rejected"}),
    "pending_review": frozenset({"annotated", "rejected"}),
    "annotated": frozenset({"independently_verified", "pending_review", "rejected"}),
    "independently_verified": frozenset({"accepted", "annotated", "rejected"}),
    "accepted": frozenset(),  # Immutable once accepted; new sample/version required for changes
    "rejected": frozenset(),
}

_REFERENCE_19_MAP = {spec.id: spec for spec in REFERENCE_VOCABULARY_19}
_SAFE_SLUG = re.compile(r"^[a-zA-Z0-9_.-]{1,64}$")


class QualityError(ValueError):
    """Raised when structural, quality, vocabulary, or annotation invariants fail."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class QualityConfig:
    """Configurable thresholds for human temporal sign sequence validation."""

    min_frames: int = 8
    max_frames: int = 300
    min_duration_ms: float = 200.0
    max_duration_ms: float = 15000.0
    max_gap_ms: float = 900.0
    min_valid_hand_fraction: float = 0.60
    require_two_hands: bool = False
    min_two_hand_fraction: float = 0.40
    quality_check_version: str = QUALITY_CHECK_VERSION


@dataclass(slots=True)
class QualityIssue:
    code: str
    severity: str  # "error" | "review" | "warning"
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass(slots=True)
class QualityResult:
    status: str  # "accepted" | "rejected" | "needs_review"
    technically_valid: bool
    linguistically_verified: bool
    quality_check_version: str
    issues: list[QualityIssue] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "technically_valid": self.technically_valid,
            "linguistically_verified": self.linguistically_verified,
            "quality_note": (
                "Technical quality checks validate frame structure, timestamps, and landmark dimensions only; "
                "linguistic correctness requires qualified human signer annotation and independent verification."
            ),
            "quality_check_version": self.quality_check_version,
            "issues": [i.to_dict() for i in self.issues],
            "metrics": dict(self.metrics),
        }


def validate_vocabulary_reference(
    *,
    vocabulary_id: str,
    sign_id: str,
    sign_language: str,
) -> dict[str, Any]:
    """Validate sign language designation and vocabulary reference without conflating ASL & ISL."""
    lang = (sign_language or "").strip().upper()
    if lang not in ALLOWED_SIGN_LANGUAGES:
        raise QualityError(
            "invalid_sign_language",
            f"Unsupported sign_language {sign_language!r}. Specify explicit designation from {sorted(ALLOWED_SIGN_LANGUAGES)} (never conflate ASL and ISL).",
            status_code=422,
        )
    if vocabulary_id not in ALLOWED_VOCABULARIES:
        raise QualityError(
            "invalid_vocabulary_reference",
            f"Unsupported vocabulary_id {vocabulary_id!r}. Allowed: {sorted(ALLOWED_VOCABULARIES)}.",
            status_code=422,
        )
    if not isinstance(sign_id, str) or not _SAFE_SLUG.match(sign_id):
        raise QualityError(
            "invalid_vocabulary_reference",
            "sign_id must match [a-zA-Z0-9_.-] (1..64 chars).",
            status_code=422,
        )

    if vocabulary_id == "signary_19_ref":
        spec = _REFERENCE_19_MAP.get(sign_id)
        if spec is None:
            raise QualityError(
                "invalid_vocabulary_reference",
                f"sign_id {sign_id!r} is not in reference vocabulary 'signary_19_ref'.",
                status_code=422,
            )
        return {
            "vocabulary_id": vocabulary_id,
            "sign_id": sign_id,
            "sign_language": lang,
            "vocabulary_validated": False,  # Candidate reference vocabulary is NOT signer-validated
            "spec_requires_two_hands": spec.requires_two_hands,
            "spec_requires_temporal": spec.requires_temporal,
            "spec_requires_orientation": spec.requires_palm_orientation,
            "spec_requires_body_context": spec.requires_body_context,
        }

    if vocabulary_id == "core_12":
        if sign_id not in CORE_LANDMARK_MAP:
            raise QualityError(
                "invalid_vocabulary_reference",
                f"sign_id {sign_id!r} is not in baseline vocabulary 'core_12'.",
                status_code=422,
            )
        return {
            "vocabulary_id": vocabulary_id,
            "sign_id": sign_id,
            "sign_language": lang,
            "vocabulary_validated": False,
            "spec_requires_two_hands": False,
            "spec_requires_temporal": False,
            "spec_requires_orientation": False,
            "spec_requires_body_context": False,
        }

    return {
        "vocabulary_id": "custom",
        "sign_id": sign_id,
        "sign_language": lang,
        "vocabulary_validated": False,
        "spec_requires_two_hands": False,
        "spec_requires_temporal": True,
        "spec_requires_orientation": False,
        "spec_requires_body_context": False,
    }


def validate_landmark_points(points: Any, *, frame_idx: int, hand_idx: int) -> None:
    """Validate that landmarks are an exact (21, 3) grid of finite coordinates."""
    if not isinstance(points, (list, tuple)) or len(points) != 21:
        raise QualityError(
            "invalid_landmark_dimensions",
            f"Frame {frame_idx} hand {hand_idx}: expected 21 landmarks, got {len(points) if isinstance(points, (list, tuple)) else type(points).__name__}.",
            status_code=422,
        )
    for lm_idx, pt in enumerate(points):
        if not isinstance(pt, (list, tuple)) or len(pt) != 3:
            raise QualityError(
                "invalid_landmark_dimensions",
                f"Frame {frame_idx} hand {hand_idx} landmark {lm_idx}: expected (x, y, z) tuple of length 3.",
                status_code=422,
            )
        for coord in pt:
            val = float(coord)
            if not math.isfinite(val):
                raise QualityError(
                    "non_finite_coordinates",
                    f"Frame {frame_idx} hand {hand_idx} landmark {lm_idx}: non-finite coordinate detected.",
                    status_code=422,
                )


def validate_temporal_sample(
    *,
    frames: list[dict[str, Any]],
    sample_id: str,
    sequence_hash: str,
    existing_sample_ids: set[str],
    existing_sequence_hashes: set[str],
    vocab_info: dict[str, Any],
    consent_ref: dict[str, Any] | None,
    session_record: dict[str, Any] | None,
    participant_id: str,
    config: QualityConfig | None = None,
    two_hands_required: bool | None = None,
    allow_duplicate_sequence: bool = False,
) -> QualityResult:
    """Run all configured technical & relational quality checks on a temporal sequence sample."""
    cfg = config or QualityConfig()
    issues: list[QualityIssue] = []

    if sample_id in existing_sample_ids:
        issues.append(
            QualityIssue("duplicate_sample_id", "error", f"Sample ID '{sample_id}' already exists.")
        )
    if not allow_duplicate_sequence and sequence_hash in existing_sequence_hashes:
        issues.append(
            QualityIssue(
                "duplicate_sequence_hash",
                "error",
                "Identical temporal sequence hash already exists in this dataset.",
            )
        )
    if not consent_ref or not consent_ref.get("consent_id"):
        issues.append(
            QualityIssue(
                "missing_consent_reference",
                "error",
                "Sample lacks a verified active consent reference.",
            )
        )
    if session_record is None or session_record.get("participant_id") != participant_id:
        issues.append(
            QualityIssue(
                "invalid_participant_session",
                "error",
                "Session does not exist or belongs to a different participant.",
            )
        )

    if not frames:
        issues.append(QualityIssue("empty_sequence", "error", "Temporal sequence contains 0 frames."))
        return QualityResult(
            status="rejected",
            technically_valid=False,
            linguistically_verified=False,
            quality_check_version=cfg.quality_check_version,
            issues=issues,
            metrics={"frame_count": 0},
        )

    frame_count = len(frames)
    if frame_count < cfg.min_frames:
        issues.append(
            QualityIssue(
                "insufficient_frames",
                "error",
                f"Sequence has {frame_count} frames (< min_frames={cfg.min_frames}).",
            )
        )
    if frame_count > cfg.max_frames:
        issues.append(
            QualityIssue(
                "excessive_frames",
                "error",
                f"Sequence has {frame_count} frames (> max_frames={cfg.max_frames}).",
            )
        )

    timestamps: list[float] = []
    valid_hand_frames = 0
    two_hand_frames = 0
    no_hand_frames = 0

    for idx, frame in enumerate(frames):
        ts_raw = frame.get("timestamp_ms")
        try:
            ts = float(ts_raw)
        except (TypeError, ValueError):
            issues.append(
                QualityIssue("non_monotonic_timestamps", "error", f"Frame {idx} has invalid timestamp {ts_raw!r}.")
            )
            continue
        if not math.isfinite(ts) or ts < 0.0:
            issues.append(
                QualityIssue("non_finite_coordinates", "error", f"Frame {idx} timestamp is negative or non-finite.")
            )
        elif timestamps and ts <= timestamps[-1]:
            issues.append(
                QualityIssue(
                    "non_monotonic_timestamps",
                    "error",
                    f"Timestamps are non-monotonic at frame {idx} ({ts} <= {timestamps[-1]}).",
                )
            )
        timestamps.append(ts)

        hands = frame.get("hands", ())
        if not isinstance(hands, (list, tuple)):
            issues.append(
                QualityIssue("invalid_landmark_dimensions", "error", f"Frame {idx} 'hands' must be a sequence.")
            )
            continue
        if len(hands) == 0:
            no_hand_frames += 1
        else:
            valid_hands_in_frame = 0
            for h_idx, h in enumerate(hands):
                try:
                    validate_landmark_points(h.get("landmarks"), frame_idx=idx, hand_idx=h_idx)
                    valid_hands_in_frame += 1
                except QualityError as exc:
                    issues.append(QualityIssue(exc.code, "error", exc.message))
            if valid_hands_in_frame > 0:
                valid_hand_frames += 1
            if valid_hands_in_frame >= 2:
                two_hand_frames += 1

    duration_ms = (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
    step_gaps = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
    max_gap_ms = max(step_gaps) if step_gaps else 0.0

    if len(timestamps) >= 2 and duration_ms < cfg.min_duration_ms:
        issues.append(
            QualityIssue(
                "duration_too_short",
                "error",
                f"Sequence duration {duration_ms:.1f}ms < min_duration_ms={cfg.min_duration_ms}.",
            )
        )
    if duration_ms > cfg.max_duration_ms:
        issues.append(
            QualityIssue(
                "duration_too_long",
                "error",
                f"Sequence duration {duration_ms:.1f}ms > max_duration_ms={cfg.max_duration_ms}.",
            )
        )
    if max_gap_ms > cfg.max_gap_ms:
        issues.append(
            QualityIssue(
                "excessive_frame_gap",
                "error",
                f"Inter-frame gap {max_gap_ms:.1f}ms exceeds max_gap_ms={cfg.max_gap_ms}.",
            )
        )

    valid_hand_fraction = valid_hand_frames / max(1, frame_count)
    two_hand_fraction = two_hand_frames / max(1, frame_count)

    if valid_hand_frames == 0:
        issues.append(
            QualityIssue("no_hand_landmarks", "error", "Sequence contains zero frames with valid hand landmarks.")
        )
    elif valid_hand_fraction < cfg.min_valid_hand_fraction:
        issues.append(
            QualityIssue(
                "excessive_no_hand_dropout",
                "review",
                f"Valid hand fraction {valid_hand_fraction:.2f} < threshold {cfg.min_valid_hand_fraction:.2f}.",
            )
        )

    needs_two_hands = (
        two_hands_required
        if two_hands_required is not None
        else bool(cfg.require_two_hands or vocab_info.get("spec_requires_two_hands"))
    )
    if needs_two_hands and two_hand_fraction < cfg.min_two_hand_fraction:
        issues.append(
            QualityIssue(
                "incomplete_two_hand_sequence",
                "review",
                f"Two-hand sign candidate shows two hands in {two_hand_fraction:.2f} of frames (< {cfg.min_two_hand_fraction:.2f}).",
            )
        )

    has_error = any(i.severity == "error" for i in issues)
    has_review = any(i.severity == "review" for i in issues)

    if has_error:
        status = "rejected"
    elif has_review:
        status = "needs_review"
    else:
        status = "accepted"

    return QualityResult(
        status=status,
        technically_valid=not has_error,
        linguistically_verified=False,
        quality_check_version=cfg.quality_check_version,
        issues=issues,
        metrics={
            "frame_count": frame_count,
            "valid_hand_frames": valid_hand_frames,
            "no_hand_frames": no_hand_frames,
            "two_hand_frames": two_hand_frames,
            "valid_hand_fraction": round(valid_hand_fraction, 4),
            "two_hand_fraction": round(two_hand_fraction, 4),
            "duration_ms": round(duration_ms, 2),
            "max_gap_ms": round(max_gap_ms, 2),
        },
    )


def validate_annotation_transition(
    *,
    current_status: str,
    target_status: str,
    source: str,
    annotator_id: str | None,
    verifier_id: str | None,
    current_annotator_id: str | None,
    rejection_reason: str | None,
) -> None:
    """Enforce strict human-verified annotation lifecycle without auto-promoting model outputs."""
    if target_status not in ANNOTATION_STATES:
        raise QualityError(
            "invalid_annotation_state",
            f"Unsupported annotation status {target_status!r}. Allowed: {sorted(ANNOTATION_STATES)}.",
            status_code=400,
        )

    allowed_next = VALID_ANNOTATION_TRANSITIONS.get(current_status, frozenset())
    if target_status not in allowed_next:
        raise QualityError(
            "invalid_annotation_transition",
            f"Illegal annotation transition '{current_status}' -> '{target_status}'. Allowed next: {sorted(allowed_next)}.",
            status_code=409,
        )

    src_lower = (source or "human").strip().lower()
    if src_lower in {"machine", "machine_prediction", "model", "auto", "heuristic"} and target_status in {
        "annotated",
        "independently_verified",
        "accepted",
    }:
        raise QualityError(
            "machine_prediction_cannot_become_truth",
            "Machine-generated predictions must never automatically transition to human ground-truth states.",
            status_code=403,
        )

    if target_status == "rejected":
        if not (rejection_reason or "").strip():
            raise QualityError(
                "missing_rejection_reason",
                "Rejected samples must provide a non-empty rejection_reason.",
                status_code=400,
            )
        return

    if target_status in {"annotated", "independently_verified", "accepted"}:
        if not annotator_id and not current_annotator_id:
            raise QualityError(
                "missing_annotator_id",
                "A pseudonymous human annotator_id is required.",
                status_code=400,
            )

    if target_status in {"independently_verified", "accepted"}:
        eff_annotator = current_annotator_id or annotator_id
        if not verifier_id:
            raise QualityError(
                "missing_verifier_id",
                "Independent human verifier_id is required before marking a sample independently_verified or accepted.",
                status_code=400,
            )
        if verifier_id == eff_annotator:
            raise QualityError(
                "self_verification_forbidden",
                "Independent verification requires a verifier_id distinct from annotator_id.",
                status_code=403,
            )
