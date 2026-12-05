"""Versioned human temporal sign dataset store: sessions, multi-hand sequences, annotations & deletion."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..vision.hand_detector import DetectedHand
from ..vision.landmark_features import LandmarkValidationError, extract_landmark_features
from ..vision.temporal_features import (
    TemporalFrameSample,
    TemporalSequenceError,
    extract_window_kinematics,
)
from .consent import ConsentError, ConsentLedger, validate_pseudonymous_id
from .quality import (
    ANNOTATION_PROTOCOL_VERSION,
    QualityConfig,
    QualityError,
    validate_annotation_transition,
    validate_landmark_points,
    validate_temporal_sample,
    validate_vocabulary_reference,
)
from .store import SAFE_ID_RE, DatasetError, validate_safe_identifier

DATASET_TOOL_VERSION = "0.7.0"
DEFAULT_CAPTURE_PROTOCOL_VERSION = "1.0.0"


class HumanTemporalDatasetStore:
    """Consent-verified, privacy-isolated storage for human temporal sign samples."""

    def __init__(self, settings: Settings, consent_ledger: ConsentLedger | None = None) -> None:
        self.settings = settings
        self.root = (settings.data_dir / "temporal").resolve()
        self.sessions_dir = self.root / "sessions"
        self.samples_dir = self.root / "samples"
        self.sequences_dir = self.root / "sequences"
        self.consent = consent_ledger or ConsentLedger(settings.data_dir)
        self._lock = threading.Lock()

    def _sessions_path(self, dataset_id: str) -> Path:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        target = (self.sessions_dir / f"{safe_ds}.jsonl").resolve()
        if not target.is_relative_to(self.sessions_dir):
            raise DatasetError("invalid_path", "Unsafe session path rejected.", 400)
        return target

    def _samples_path(self, dataset_id: str) -> Path:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        target = (self.samples_dir / f"{safe_ds}.jsonl").resolve()
        if not target.is_relative_to(self.samples_dir):
            raise DatasetError("invalid_path", "Unsafe samples path rejected.", 400)
        return target

    def _sequence_path(self, dataset_id: str, sample_id: str) -> Path:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sample = validate_safe_identifier(sample_id, "sample_id")
        target = (self.sequences_dir / safe_ds / f"{safe_sample}.json").resolve()
        if not target.is_relative_to(self.sequences_dir):
            raise DatasetError("invalid_path", "Unsafe sequence path rejected.", 400)
        return target

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    @staticmethod
    def _rewrite_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        os.replace(tmp, path)

    @staticmethod
    def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def list_dataset_ids(self) -> list[str]:
        if not self.samples_dir.exists() and not self.sessions_dir.exists():
            return []
        ids: set[str] = set()
        for folder in (self.samples_dir, self.sessions_dir):
            if folder.exists():
                for p in folder.glob("*.jsonl"):
                    if SAFE_ID_RE.match(p.stem):
                        ids.add(p.stem)
        return sorted(ids)

    # ------------------------------------------------------------------
    # Recording Sessions
    # ------------------------------------------------------------------
    def create_session(
        self,
        *,
        dataset_id: str,
        participant_id: str,
        vocabulary_id: str = "signary_19_ref",
        sign_language: str = "ASL",
        language_variety: str | None = None,
        consent_purpose: str = "temporal_training",
        protocol_version: str = DEFAULT_CAPTURE_PROTOCOL_VERSION,
        recording_metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a consent-verified recording session for an enrolled participant."""
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_pid = validate_pseudonymous_id(participant_id, "participant_id")
        safe_sid = (
            validate_safe_identifier(session_id, "session_id")
            if session_id
            else f"ses_{uuid.uuid4().hex[:12]}"
        )
        lang = (sign_language or "").strip().upper()
        if not lang:
            raise DatasetError("invalid_sign_language", "sign_language designation is required.", 422)
        if vocabulary_id not in {"signary_19_ref", "core_12", "custom"}:
            raise DatasetError("invalid_vocabulary_reference", f"Unsupported vocabulary_id {vocabulary_id!r}.", 422)

        try:
            consent_ref = self.consent.verify_active_purpose_consent(
                subject_id=safe_pid,
                purpose=consent_purpose,
                dataset_id=safe_ds,
                require_enrolled=True,
            )
        except ConsentError as exc:
            raise DatasetError(exc.code, exc.message, exc.status_code) from exc

        safe_meta: dict[str, Any] = {}
        if recording_metadata:
            for k in ("lighting", "background", "distance_tag", "camera_fps", "device_class"):
                if k in recording_metadata and recording_metadata[k] is not None:
                    safe_meta[k] = str(recording_metadata[k])[:64]

        session = {
            "session_id": safe_sid,
            "dataset_id": safe_ds,
            "participant_id": safe_pid,
            "protocol_version": str(protocol_version)[:32],
            "vocabulary_id": vocabulary_id,
            "sign_language": lang,
            "language_variety": str(language_variety)[:64] if language_variety else None,
            "status": "active",
            "consent_id": consent_ref["consent_id"],
            "consent_purpose": consent_ref["consent_purpose"],
            "consent_version": consent_ref["consent_version"],
            "sample_count": 0,
            "quality_summary": {"accepted": 0, "needs_review": 0, "rejected": 0},
            "recording_metadata": safe_meta,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
        }

        s_path = self._sessions_path(safe_ds)
        with self._lock:
            existing = self._read_jsonl(s_path)
            if any(row.get("session_id") == safe_sid for row in existing):
                raise DatasetError("duplicate_session_id", f"Session '{safe_sid}' already exists in '{safe_ds}'.", 409)
            self._append_jsonl(s_path, session)
        return session

    def get_session(self, dataset_id: str, session_id: str) -> dict[str, Any] | None:
        safe_sid = validate_safe_identifier(session_id, "session_id")
        rows = self._read_jsonl(self._sessions_path(dataset_id))
        for row in rows:
            if row.get("session_id") == safe_sid:
                return row
        return None

    def find_session(self, session_id: str) -> dict[str, Any] | None:
        safe_sid = validate_safe_identifier(session_id, "session_id")
        for ds_id in self.list_dataset_ids():
            hit = self.get_session(ds_id, safe_sid)
            if hit is not None:
                return hit
        return None

    def complete_session(
        self,
        *,
        dataset_id: str,
        session_id: str,
        status: str = "completed",
    ) -> dict[str, Any]:
        if status not in {"completed", "aborted"}:
            raise DatasetError("invalid_session_status", "Session completion status must be 'completed' or 'aborted'.", 400)
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sid = validate_safe_identifier(session_id, "session_id")
        s_path = self._sessions_path(safe_ds)
        with self._lock:
            rows = self._read_jsonl(s_path)
            target = None
            for row in rows:
                if row.get("session_id") == safe_sid:
                    row["status"] = status
                    row["completed_at"] = datetime.now(timezone.utc).isoformat()
                    target = row
                    break
            if target is None:
                raise DatasetError("session_not_found", f"Session '{safe_sid}' not found in '{safe_ds}'.", 404)
            self._rewrite_jsonl_atomic(s_path, rows)
        return target

    # ------------------------------------------------------------------
    # Temporal Sign Samples (multi-hand + empty intervals + provenance)
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_frame_payload(frames: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        """Validate frame schemas, compute palm orientation when missing, and hash canonically."""
        normalized: list[dict[str, Any]] = []
        for idx, frame in enumerate(frames):
            ts = float(frame["timestamp_ms"])
            fw = int(frame.get("frame_width", 640))
            fh = int(frame.get("frame_height", 480))
            aspect_ratio = float(fw) / float(max(1, fh))
            raw_hands = frame.get("hands") or []
            norm_hands: list[dict[str, Any]] = []

            for h_idx, h in enumerate(raw_hands[:2]):
                validate_landmark_points(h.get("landmarks"), frame_idx=idx, hand_idx=h_idx)
                lm_arr = np.asarray(h["landmarks"], dtype=np.float32)
                handedness = h.get("handedness") or "Right"
                palm_normal = h.get("palm_normal")
                if palm_normal is None:
                    try:
                        feats = extract_landmark_features(
                            lm_arr,
                            handedness=handedness,
                            aspect_ratio=aspect_ratio,
                        )
                        palm_normal = [round(float(v), 6) for v in feats.palm_normal]
                    except LandmarkValidationError:
                        palm_normal = [0.0, 0.0, 0.0]
                else:
                    palm_normal = [round(float(v), 6) for v in palm_normal[:3]]

                norm_hands.append(
                    {
                        "handedness": str(handedness),
                        "score": round(float(h.get("score", 1.0)), 4),
                        "landmarks": [[round(float(c), 6) for c in pt] for pt in lm_arr.tolist()],
                        "palm_normal": palm_normal,
                    }
                )

            normalized.append(
                {
                    "timestamp_ms": round(ts, 4),
                    "frame_width": fw,
                    "frame_height": fh,
                    "hands": norm_hands,
                }
            )

        canonical_json = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
        seq_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        return normalized, seq_sha256

    @staticmethod
    def _to_temporal_samples(frames: list[dict[str, Any]]) -> list[TemporalFrameSample]:
        out: list[TemporalFrameSample] = []
        for frame in frames:
            fw = int(frame["frame_width"])
            fh = int(frame["frame_height"])
            detected: list[DetectedHand] = []
            for h in frame.get("hands", []):
                arr = np.asarray(h["landmarks"], dtype=np.float32)
                px = np.column_stack([arr[:, 0] * fw, arr[:, 1] * fh]).astype(np.float32)
                detected.append(
                    DetectedHand(
                        landmarks=arr,
                        landmarks_px=px,
                        handedness=h.get("handedness"),
                        score=float(h.get("score", 1.0)),
                    )
                )
            out.append(
                TemporalFrameSample(
                    timestamp_ms=float(frame["timestamp_ms"]),
                    frame_width=fw,
                    frame_height=fh,
                    hands=tuple(detected),
                )
            )
        return out

    def add_temporal_sample(
        self,
        *,
        dataset_id: str,
        session_id: str,
        participant_id: str,
        sign_id: str,
        frames: list[dict[str, Any]],
        vocabulary_id: str = "signary_19_ref",
        sign_language: str = "ASL",
        language_variety: str | None = None,
        consent_purpose: str = "temporal_training",
        capture_protocol_version: str = DEFAULT_CAPTURE_PROTOCOL_VERSION,
        sample_id: str | None = None,
        quality_config: QualityConfig | None = None,
        two_hands_required: bool | None = None,
        allow_duplicate_sequence: bool = False,
        recording_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate consent, session, vocabulary, frame invariants & persist one temporal sample."""
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sid = validate_safe_identifier(session_id, "session_id")
        safe_pid = validate_pseudonymous_id(participant_id, "participant_id")
        safe_sample_id = (
            validate_safe_identifier(sample_id, "sample_id")
            if sample_id
            else f"{validate_safe_identifier(sign_id, 'sign_id')}_{uuid.uuid4().hex[:12]}"
        )

        # 1. Verify participant enrollment & active purpose-specific consent
        try:
            consent_ref = self.consent.verify_active_purpose_consent(
                subject_id=safe_pid,
                purpose=consent_purpose,
                dataset_id=safe_ds,
                require_enrolled=True,
            )
        except ConsentError as exc:
            raise DatasetError(exc.code, exc.message, exc.status_code) from exc

        # 2. Verify vocabulary & explicit sign-language designation
        try:
            vocab_info = validate_vocabulary_reference(
                vocabulary_id=vocabulary_id,
                sign_id=sign_id,
                sign_language=sign_language,
            )
        except QualityError as exc:
            raise DatasetError(exc.code, exc.message, exc.status_code) from exc

        # 3. Verify recording session belongs to participant & is active
        session = self.get_session(safe_ds, safe_sid)
        if session is None:
            raise DatasetError("invalid_participant_session", f"Recording session '{safe_sid}' not found in '{safe_ds}'.", 404)
        if session.get("participant_id") != safe_pid:
            raise DatasetError("invalid_participant_session", "Session belongs to a different participant.", 403)
        if session.get("status") == "aborted":
            raise DatasetError("session_aborted", f"Session '{safe_sid}' was aborted and cannot accept samples.", 409)

        samples_path = self._samples_path(safe_ds)
        sessions_path = self._sessions_path(safe_ds)

        with self._lock:
            existing_samples = self._read_jsonl(samples_path)
            existing_ids = {row["sample_id"] for row in existing_samples}
            existing_hashes = {
                row.get("sequence_sha256")
                for row in existing_samples
                if row.get("sequence_sha256")
            }

            if not frames:
                q_res = validate_temporal_sample(
                    frames=[],
                    sample_id=safe_sample_id,
                    sequence_hash="",
                    existing_sample_ids=existing_ids,
                    existing_sequence_hashes=existing_hashes,
                    vocab_info=vocab_info,
                    consent_ref=consent_ref,
                    session_record=session,
                    participant_id=safe_pid,
                    config=quality_config,
                    two_hands_required=two_hands_required,
                    allow_duplicate_sequence=allow_duplicate_sequence,
                )
                self._increment_session_counter(sessions_path, safe_sid, "rejected", increment_total=False)
                raise DatasetError("quality_rejected", "Temporal sample rejected: empty_sequence.", 422)

            try:
                norm_frames, seq_sha256 = self._normalize_frame_payload(frames)
            except QualityError as exc:
                self._increment_session_counter(sessions_path, safe_sid, "rejected", increment_total=False)
                raise DatasetError(exc.code, exc.message, exc.status_code) from exc
            except (KeyError, TypeError, ValueError) as exc:
                self._increment_session_counter(sessions_path, safe_sid, "rejected", increment_total=False)
                raise DatasetError("malformed_sequence_frame", f"Malformed temporal frame payload: {exc}", 422) from exc

            q_res = validate_temporal_sample(
                frames=norm_frames,
                sample_id=safe_sample_id,
                sequence_hash=seq_sha256,
                existing_sample_ids=existing_ids,
                existing_sequence_hashes=existing_hashes,
                vocab_info=vocab_info,
                consent_ref=consent_ref,
                session_record=session,
                participant_id=safe_pid,
                config=quality_config,
                two_hands_required=two_hands_required,
                allow_duplicate_sequence=allow_duplicate_sequence,
            )

            if q_res.status == "rejected":
                self._increment_session_counter(sessions_path, safe_sid, "rejected", increment_total=False)
                reasons = "; ".join(f"{i.code}: {i.message}" for i in q_res.issues if i.severity == "error")
                raise DatasetError("quality_rejected", f"Temporal sample rejected by quality checks: {reasons}", 422)

            # Reuse Mission 05 kinematic extraction when valid timeline exists
            kin_summary: dict[str, Any] = {}
            try:
                tf_samples = self._to_temporal_samples(norm_frames)
                kin = extract_window_kinematics(
                    tf_samples,
                    max_gap_ms=(quality_config.max_gap_ms if quality_config else 1500.0),
                )
                kin_summary = kin.summary()
            except TemporalSequenceError:
                kin_summary = {}

            seq_path = self._sequence_path(safe_ds, safe_sample_id)
            seq_path.parent.mkdir(parents=True, exist_ok=True)
            timestamps = [float(f["timestamp_ms"]) for f in norm_frames]
            seq_payload = {
                "sample_id": safe_sample_id,
                "dataset_id": safe_ds,
                "participant_id": safe_pid,
                "session_id": safe_sid,
                "frame_count": len(norm_frames),
                "sequence_sha256": seq_sha256,
                "frames": norm_frames,
            }
            seq_path.write_text(json.dumps(seq_payload), encoding="utf-8")

            merged_meta = dict(session.get("recording_metadata") or {})
            if recording_metadata:
                for k, v in recording_metadata.items():
                    if v is not None:
                        merged_meta[str(k)[:32]] = str(v)[:64]

            created_at = datetime.now(timezone.utc).isoformat()
            q_dict = q_res.to_dict()
            q_dict["kinematic_summary"] = kin_summary

            sample_record = {
                "sample_id": safe_sample_id,
                "dataset_id": safe_ds,
                "participant_id": safe_pid,
                "session_id": safe_sid,
                "vocabulary_id": vocabulary_id,
                "sign_id": sign_id,
                "sign_language": vocab_info["sign_language"],
                "language_variety": language_variety or session.get("language_variety"),
                "sequence_path": str(seq_path.relative_to(self.root)).replace("\\", "/"),
                "sequence_sha256": seq_sha256,
                "sequence_timestamps": {
                    "frame_count": len(timestamps),
                    "start_ms": timestamps[0],
                    "end_ms": timestamps[-1],
                    "duration_ms": round(timestamps[-1] - timestamps[0], 4),
                    "values_ms": timestamps,
                },
                "capture_protocol_version": str(capture_protocol_version)[:32],
                "consent_id": consent_ref["consent_id"],
                "consent_purpose": consent_ref["consent_purpose"],
                "consent_version": consent_ref["consent_version"],
                "annotation": {
                    "status": "unannotated",
                    "target_sign_id": sign_id,
                    "sign_language": vocab_info["sign_language"],
                    "language_variety": language_variety or session.get("language_variety"),
                    "dominant_hand": None,
                    "handedness_mode": "two_hand" if vocab_info.get("spec_requires_two_hands") else "single_hand",
                    "movement_required": bool(vocab_info.get("spec_requires_temporal", True)),
                    "orientation_required": bool(vocab_info.get("spec_requires_orientation", False)),
                    "facial_body_context_required": bool(vocab_info.get("spec_requires_body_context", False)),
                    "start_frame": 0,
                    "end_frame": max(0, len(norm_frames) - 1),
                    "annotator_id": None,
                    "verifier_id": None,
                    "verification_status": "unverified",
                    "annotation_protocol_version": ANNOTATION_PROTOCOL_VERSION,
                    "rejection_reason": None,
                    "history": [
                        {
                            "status": "unannotated",
                            "at": created_at,
                            "actor": "capture_pipeline",
                            "note": "Initial capture awaiting human annotation.",
                        }
                    ],
                },
                "provenance": {
                    "dataset_id": safe_ds,
                    "tool_version": DATASET_TOOL_VERSION,
                    "vocabulary_validated": False,
                    "recording_metadata": merged_meta,
                    "created_at": created_at,
                },
                "quality": q_dict,
                "created_at": created_at,
            }
            self._append_jsonl(samples_path, sample_record)
            self._increment_session_counter(sessions_path, safe_sid, q_res.status, increment_total=True)

        return sample_record

    def _increment_session_counter(
        self,
        sessions_path: Path,
        session_id: str,
        quality_bucket: str,
        *,
        increment_total: bool,
    ) -> None:
        if not sessions_path.exists():
            return
        rows = self._read_jsonl(sessions_path)
        updated = False
        for row in rows:
            if row.get("session_id") == session_id:
                if increment_total:
                    row["sample_count"] = int(row.get("sample_count", 0)) + 1
                summary = row.setdefault("quality_summary", {"accepted": 0, "needs_review": 0, "rejected": 0})
                summary[quality_bucket] = int(summary.get(quality_bucket, 0)) + 1
                updated = True
                break
        if updated:
            self._rewrite_jsonl_atomic(sessions_path, rows)

    def load_samples(self, dataset_id: str) -> list[dict[str, Any]]:
        return self._read_jsonl(self._samples_path(dataset_id))

    def get_sample(self, dataset_id: str, sample_id: str, *, include_frames: bool = False) -> dict[str, Any]:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sample = validate_safe_identifier(sample_id, "sample_id")
        for row in self.load_samples(safe_ds):
            if row.get("sample_id") == safe_sample:
                if include_frames:
                    seq_path = self._sequence_path(safe_ds, safe_sample)
                    if seq_path.exists():
                        row = dict(row)
                        row["sequence"] = json.loads(seq_path.read_text(encoding="utf-8"))
                return row
        raise DatasetError("sample_not_found", f"Temporal sample '{safe_sample}' not found in '{safe_ds}'.", 404)

    # ------------------------------------------------------------------
    # Annotation & Ground-Truth Verification Workflow
    # ------------------------------------------------------------------
    def annotate_sample(
        self,
        *,
        dataset_id: str,
        sample_id: str,
        target_status: str,
        source: str = "human",
        annotator_id: str | None = None,
        verifier_id: str | None = None,
        target_sign_id: str | None = None,
        sign_language: str | None = None,
        language_variety: str | None = None,
        dominant_hand: str | None = None,
        handedness_mode: str | None = None,
        movement_required: bool | None = None,
        orientation_required: bool | None = None,
        facial_body_context_required: bool | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
        rejection_reason: str | None = None,
        annotation_protocol_version: str = ANNOTATION_PROTOCOL_VERSION,
    ) -> dict[str, Any]:
        """Advance sample annotation lifecycle cleanly without auto-promoting model outputs."""
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sample = validate_safe_identifier(sample_id, "sample_id")
        if annotator_id:
            validate_pseudonymous_id(annotator_id, "annotator_id")
        if verifier_id:
            validate_pseudonymous_id(verifier_id, "verifier_id")
        if dominant_hand is not None and dominant_hand not in {"left", "right", "both", "none"}:
            raise DatasetError("invalid_annotation", "dominant_hand must be left|right|both|none.", 400)
        if handedness_mode is not None and handedness_mode not in {"single_hand", "two_hand", "either"}:
            raise DatasetError("invalid_annotation", "handedness_mode must be single_hand|two_hand|either.", 400)

        samples_path = self._samples_path(safe_ds)
        with self._lock:
            rows = self._read_jsonl(samples_path)
            target_row = next((r for r in rows if r.get("sample_id") == safe_sample), None)
            if target_row is None:
                raise DatasetError("sample_not_found", f"Temporal sample '{safe_sample}' not found in '{safe_ds}'.", 404)

            ann = target_row["annotation"]
            frame_count = int(target_row["sequence_timestamps"]["frame_count"])
            s_frame = ann["start_frame"] if start_frame is None else int(start_frame)
            e_frame = ann["end_frame"] if end_frame is None else int(end_frame)
            if s_frame < 0 or e_frame >= frame_count or s_frame > e_frame:
                raise DatasetError(
                    "invalid_frame_span",
                    f"Frame boundaries [{s_frame}, {e_frame}] out of bounds for frame_count={frame_count}.",
                    422,
                )

            try:
                validate_annotation_transition(
                    current_status=ann["status"],
                    target_status=target_status,
                    source=source,
                    annotator_id=annotator_id,
                    verifier_id=verifier_id,
                    current_annotator_id=ann.get("annotator_id"),
                    rejection_reason=rejection_reason,
                )
            except QualityError as exc:
                raise DatasetError(exc.code, exc.message, exc.status_code) from exc

            now_iso = datetime.now(timezone.utc).isoformat()
            ann["status"] = target_status
            if target_sign_id is not None:
                # Validate against vocabulary if specified
                vocab_id = target_row.get("vocabulary_id", "signary_19_ref")
                eff_lang = sign_language or ann["sign_language"]
                try:
                    validate_vocabulary_reference(
                        vocabulary_id=vocab_id,
                        sign_id=target_sign_id,
                        sign_language=eff_lang,
                    )
                except QualityError as exc:
                    raise DatasetError(exc.code, exc.message, exc.status_code) from exc
                ann["target_sign_id"] = target_sign_id
            if sign_language is not None:
                ann["sign_language"] = sign_language.strip().upper()
            if language_variety is not None:
                ann["language_variety"] = str(language_variety)[:64]
            if dominant_hand is not None:
                ann["dominant_hand"] = dominant_hand
            if handedness_mode is not None:
                ann["handedness_mode"] = handedness_mode
            if movement_required is not None:
                ann["movement_required"] = bool(movement_required)
            if orientation_required is not None:
                ann["orientation_required"] = bool(orientation_required)
            if facial_body_context_required is not None:
                ann["facial_body_context_required"] = bool(facial_body_context_required)
            ann["start_frame"] = s_frame
            ann["end_frame"] = e_frame
            ann["annotation_protocol_version"] = str(annotation_protocol_version)[:32]

            if annotator_id:
                ann["annotator_id"] = annotator_id
            if verifier_id:
                ann["verifier_id"] = verifier_id
            if target_status == "rejected":
                ann["rejection_reason"] = str(rejection_reason).strip()[:256]
                ann["verification_status"] = "rejected"
            elif target_status == "independently_verified":
                ann["verification_status"] = "verified"
            elif target_status == "accepted":
                ann["verification_status"] = "accepted"
                target_row["quality"]["linguistically_verified"] = True

            ann.setdefault("history", []).append(
                {
                    "status": target_status,
                    "at": now_iso,
                    "actor": verifier_id or annotator_id or "human_reviewer",
                    "source": source,
                }
            )
            self._rewrite_jsonl_atomic(samples_path, rows)

        return target_row

    # ------------------------------------------------------------------
    # Atomic Deletion & Retention Cleanup
    # ------------------------------------------------------------------
    def _unlink_sequence_if_safe(self, dataset_id: str, sample_id: str) -> bool:
        seq_path = self._sequence_path(dataset_id, sample_id)
        if seq_path.is_file():
            seq_path.unlink()
            return True
        return False

    def delete_sample(self, dataset_id: str, sample_id: str) -> dict[str, Any]:
        safe_ds = validate_safe_identifier(dataset_id, "dataset_id")
        safe_sample = validate_safe_identifier(sample_id, "sample_id")
        samples_path = self._samples_path(safe_ds)
        if not samples_path.exists():
            raise DatasetError("dataset_not_found", f"Temporal dataset '{safe_ds}' not found.", 404)

        with self._lock:
            rows = self._read_jsonl(samples_path)
            kept = [r for r in rows if r.get("sample_id") != safe_sample]
            if len(kept) == len(rows):
                raise DatasetError("sample_not_found", f"Temporal sample '{safe_sample}' not found in '{safe_ds}'.", 404)
            seq_deleted = self._unlink_sequence_if_safe(safe_ds, safe_sample)
            self._rewrite_jsonl_atomic(samples_path, kept)

        return {
            "dataset_id": safe_ds,
            "sample_id": safe_sample,
            "deleted_samples": len(rows) - len(kept),
            "deleted_sequences": 1 if seq_deleted else 0,
            "remaining_samples": len(kept),
        }

    def delete_participant_data(
        self,
        participant_id: str,
        *,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """Remove all temporal sample metadata, landmark sequence payloads, and sessions for ``participant_id``."""
        safe_pid = validate_pseudonymous_id(participant_id, "participant_id")
        targets = (
            [validate_safe_identifier(dataset_id, "dataset_id")]
            if dataset_id is not None
            else self.list_dataset_ids()
        )
        deleted_samples = 0
        deleted_sequences = 0
        deleted_sessions = 0
        datasets_updated: list[str] = []

        with self._lock:
            for ds_id in targets:
                changed = False
                samples_path = self._samples_path(ds_id)
                if samples_path.exists():
                    rows = self._read_jsonl(samples_path)
                    kept = [r for r in rows if r.get("participant_id") != safe_pid]
                    removed = [r for r in rows if r.get("participant_id") == safe_pid]
                    if removed:
                        for rec in removed:
                            if self._unlink_sequence_if_safe(ds_id, rec["sample_id"]):
                                deleted_sequences += 1
                        self._rewrite_jsonl_atomic(samples_path, kept)
                        deleted_samples += len(removed)
                        changed = True

                sessions_path = self._sessions_path(ds_id)
                if sessions_path.exists():
                    s_rows = self._read_jsonl(sessions_path)
                    s_kept = [s for s in s_rows if s.get("participant_id") != safe_pid]
                    if len(s_kept) < len(s_rows):
                        deleted_sessions += len(s_rows) - len(s_kept)
                        self._rewrite_jsonl_atomic(sessions_path, s_kept)
                        changed = True

                if changed:
                    datasets_updated.append(ds_id)

        return {
            "participant_id": safe_pid,
            "deleted_samples": deleted_samples,
            "deleted_sequences": deleted_sequences,
            "deleted_sessions": deleted_sessions,
            "datasets_updated": datasets_updated,
        }

    def purge_expired_samples(
        self,
        *,
        retention_days: int | None = None,
        dataset_id: str | None = None,
        dry_run: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        days = self.settings.dataset_retention_days if retention_days is None else retention_days
        if days < 1:
            raise DatasetError("invalid_retention_days", "retention_days must be >= 1.", 400)
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)

        targets = (
            [validate_safe_identifier(dataset_id, "dataset_id")]
            if dataset_id is not None
            else self.list_dataset_ids()
        )
        expired_count = 0
        deleted_sequences = 0
        affected: list[str] = []

        with self._lock:
            for ds_id in targets:
                samples_path = self._samples_path(ds_id)
                if not samples_path.exists():
                    continue
                rows = self._read_jsonl(samples_path)
                kept: list[dict[str, Any]] = []
                expired: list[dict[str, Any]] = []
                for rec in rows:
                    try:
                        created = datetime.fromisoformat(str(rec.get("created_at")))
                        if created.tzinfo is None:
                            created = created.replace(tzinfo=timezone.utc)
                    except Exception:
                        kept.append(rec)
                        continue
                    if created < cutoff:
                        expired.append(rec)
                    else:
                        kept.append(rec)
                if not expired:
                    continue
                expired_count += len(expired)
                affected.append(ds_id)
                if not dry_run:
                    for rec in expired:
                        if self._unlink_sequence_if_safe(ds_id, rec["sample_id"]):
                            deleted_sequences += 1
                    self._rewrite_jsonl_atomic(samples_path, kept)

        return {
            "retention_days": days,
            "cutoff_iso": cutoff.isoformat(),
            "dry_run": dry_run,
            "expired_samples": expired_count,
            "deleted_samples": 0 if dry_run else expired_count,
            "deleted_sequences": 0 if dry_run else deleted_sequences,
            "datasets_affected": affected,
        }
