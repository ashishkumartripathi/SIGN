"""Tests for the consented landmark evaluation workflow in backend/training/evaluate_landmarks.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.vision.hand_detector import HandObservation
from test_vision import make_hand_landmarks
from training.evaluate_landmarks import compute_landmark_metrics, evaluate_consented_dataset


class _StubDetector:
    """Deterministic HandDetector double keyed by filename stem for reproducible tests."""

    def __init__(self, pose_by_rgb_sum: dict[int, HandObservation]) -> None:
        self.pose_by_key = pose_by_rgb_sum

    def detect(self, rgb: np.ndarray) -> HandObservation:
        key = int(rgb[0, 0, 0])
        return self.pose_by_key.get(key, HandObservation(present=False))

    def close(self) -> None:
        return None


def _obs(pts: np.ndarray, handedness: str = "Right") -> HandObservation:
    xs = pts[:, 0] * 160.0
    ys = pts[:, 1] * 120.0
    return HandObservation(
        present=True,
        hand_count=1,
        landmarks=pts,
        landmarks_px=np.stack([xs, ys], axis=1),
        handedness=handedness,
        score=0.95,
        bbox_px=(20, 20, 120, 110),
        too_small=False,
    )


def test_evaluate_consented_dataset_enforces_consent_and_computes_metrics(tmp_path: Path):
    ds_dir = tmp_path / "human_eval_sample"
    ds_dir.mkdir(parents=True)

    palm = make_hand_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    peace = make_hand_landmarks({"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False}, mirror_x=True)
    ambiguous = make_hand_landmarks({"thumb": False, "index": False, "middle": False, "ring": True, "pinky": False})

    stub = _StubDetector(
        {
            10: _obs(palm, "Right"),
            20: _obs(peace, "Left"),
            30: _obs(ambiguous, "Right"),
            40: HandObservation(present=False),
        }
    )

    records = [
        # 3 consecutive consented open_palm frames -> should stabilize cleanly
        ("s1", "open_palm", "p01", "sess1", "Right", True, "bright", "plain", "medium", 10),
        ("s2", "open_palm", "p01", "sess1", "Right", True, "bright", "plain", "medium", 10),
        ("s3", "open_palm", "p01", "sess1", "Right", True, "bright", "plain", "medium", 10),
        # Left-hand peace sequence
        ("s4", "peace_sign", "p02", "sess1", "Left", True, "dim", "cluttered", "near", 20),
        ("s5", "peace_sign", "p02", "sess1", "Left", True, "dim", "cluttered", "near", 20),
        # Misclassified / missed frame: truth thumbs_up with no hand -> rejected
        ("s6", "thumbs_up", "p02", "sess2", "Right", True, "dim", "cluttered", "far", 40),
        # Negative OOV sample that must be rejected (zero false accept)
        ("s7", "__unknown__", "p02", "sess2", "Right", True, "dim", "cluttered", "near", 30),
        # Negative OOV sample accidentally looking like palm -> counts as oov false accept
        ("s8", "__unknown__", "p01", "sess2", "Right", True, "bright", "plain", "medium", 10),
        # Unconsented sample -> MUST be skipped
        ("s9", "open_palm", "p03", "sess1", "Right", False, "bright", "plain", "medium", 10),
    ]

    manifest_lines = []
    for sid, label, subj, sess, hand, consent, light, bg, dist, marker in records:
        rel = Path(label) / f"{sid}.png"
        abs_p = ds_dir / rel
        abs_p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((120, 160, 3), marker, dtype=np.uint8)
        Image.fromarray(arr).save(abs_p)
        manifest_lines.append(
            json.dumps(
                {
                    "sample_id": sid,
                    "label": label,
                    "subject_id": subj,
                    "session_id": sess,
                    "handedness": hand,
                    "consent_granted": consent,
                    "lighting": light,
                    "background": bg,
                    "distance_tag": dist,
                    "image_path": str(rel).replace("\\", "/"),
                }
            )
        )
    (ds_dir / "manifest.jsonl").write_text("\n".join(manifest_lines), encoding="utf-8")

    report = evaluate_consented_dataset(ds_dir, engine_name="landmark_core", detector=stub)

    assert report["evaluationType"] == "real_human_recorded"
    assert report["unconsentedSkipped"] == 1
    assert report["sampleCount"] == 8
    assert report["inVocabCount"] == 6
    assert report["oovNegativeCount"] == 2
    assert report["participants"] == 2  # p03 unconsented excluded

    m = report["metrics"]
    assert m["overallAccuracy"] == round(5 / 6, 4)
    assert m["accuracyWhenAnswered"] == 1.0
    assert m["unknownRejectionRate"] == round(1 / 6, 4)
    assert m["inVocabFalseRecognitionRate"] == 0.0
    assert m["oovFalseRecognitionRate"] == 0.5  # s7 rejected, s8 accepted
    assert report["perClass"]["open_palm"]["precision"] == 1.0
    assert report["perClass"]["open_palm"]["recall"] == 1.0
    assert report["perClass"]["peace_sign"]["recall"] == 1.0
    assert report["stability"]["rawConsecutiveAgreement"] == 1.0
    assert report["stability"]["stabilizedLabelFlipRate"] == 0.0
    assert "Right" in report["breakdowns"]["handedness"]
    assert "Left" in report["breakdowns"]["handedness"]
    assert report["latencyMs"]["totalP95"] >= report["latencyMs"]["totalP50"]


def test_evaluate_consented_dataset_refuses_zero_consented_samples(tmp_path: Path):
    ds_dir = tmp_path / "empty_consent"
    ds_dir.mkdir(parents=True)
    (ds_dir / "manifest.jsonl").write_text(
        json.dumps({"sample_id": "x1", "label": "open_palm", "consent_granted": False, "image_path": "a.png"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="consent_granted=true"):
        evaluate_consented_dataset(ds_dir, detector=_StubDetector({}))


def test_compute_landmark_metrics_tracks_sequence_instability():
    seq_records = [
        {"truth": "open_palm", "pred": "open_palm", "status": "recognized", "detect_ms": 10, "classify_ms": 1, "total_ms": 11, "subject_id": "u1", "session_id": "s1"},
        {"truth": "open_palm", "pred": "open_palm", "status": "recognized", "detect_ms": 12, "classify_ms": 1, "total_ms": 13, "subject_id": "u1", "session_id": "s1"},
        {"truth": "open_palm", "pred": "open_palm", "status": "recognized", "detect_ms": 14, "classify_ms": 1, "total_ms": 15, "subject_id": "u1", "session_id": "s1"},
        {"truth": "open_palm", "pred": "four_fingers", "status": "recognized", "detect_ms": 11, "classify_ms": 1, "total_ms": 12, "subject_id": "u1", "session_id": "s1"},
        {"truth": "open_palm", "pred": "four_fingers", "status": "recognized", "detect_ms": 11, "classify_ms": 1, "total_ms": 12, "subject_id": "u1", "session_id": "s1"},
        {"truth": "open_palm", "pred": "four_fingers", "status": "recognized", "detect_ms": 11, "classify_ms": 1, "total_ms": 12, "subject_id": "u1", "session_id": "s1"},
    ]
    summary = compute_landmark_metrics(seq_records)
    assert summary["stability"]["rawConsecutiveAgreement"] == 0.8
    assert summary["stability"]["stabilizedLabelFlipRate"] == 1.0
