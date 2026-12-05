"""Regression and unit tests for Mission 05 temporal foundation, multi-hand retention,
palm orientation, temporal buffers, API sequence endpoint, and registry guardrails."""

from __future__ import annotations

import base64
import io
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.model_registry import ModelRegistry, RegistryError
from app.vision.hand_detector import DetectedHand, HandDetector
from app.vision.landmark_features import extract_landmark_features
from app.vision.temporal_buffer import (
    SessionBufferStore,
    TemporalBufferConfig,
    TemporalFrameBuffer,
)
from app.vision.temporal_classifier import (
    TemporalFoundationRecognizer,
    TemporalSequenceClassifier,
)
from app.vision.temporal_features import (
    TemporalFrameSample,
    TemporalSequenceError,
    extract_window_kinematics,
)
from test_vision import make_hand_landmarks


def _png_b64(w: int = 160, h: int = 120) -> str:
    arr = np.full((h, w, 3), 150, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _detected(pts: np.ndarray, handedness: str = "Right", score: float = 0.95) -> DetectedHand:
    xs = pts[:, 0] * 160.0
    ys = pts[:, 1] * 120.0
    return DetectedHand(
        landmarks=pts,
        landmarks_px=np.stack([xs, ys], axis=1),
        handedness=handedness,
        score=score,
        bbox_px=(20, 20, 120, 100),
        too_small=False,
    )


def test_hand_detector_preserves_multiple_hands_and_sorts_by_score():
    lm_a = [SimpleNamespace(x=0.2 + i * 0.005, y=0.5, z=0.0) for i in range(21)]
    lm_b = [SimpleNamespace(x=0.7 + i * 0.005, y=0.5, z=0.0) for i in range(21)]
    fake_results = SimpleNamespace(
        hand_landmarks=[lm_a, lm_b],
        handedness=[
            [SimpleNamespace(category_name="Left", score=0.78)],   # swaps -> Right
            [SimpleNamespace(category_name="Right", score=0.94)],  # swaps -> Left
        ],
    )
    det = object.__new__(HandDetector)
    det._swap = True
    obs = det._from_tasks(fake_results, np.zeros((120, 160, 3), dtype=np.uint8))

    assert obs.present is True
    assert obs.hand_count == 2
    assert len(obs.hands) == 2
    assert obs.hands[0].handedness == "Left"
    assert obs.hands[1].handedness == "Right"
    assert obs.handedness == "Left"

    pub = obs.as_public(160, 120)
    assert pub["count"] == 2
    assert len(pub["hands"]) == 2


def test_palm_normal_orientation_distinguishes_front_vs_back_for_left_and_right():
    palm_front_r = make_hand_landmarks(
        {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}
    )
    feats_front = extract_landmark_features(palm_front_r, handedness="Right")

    # Mirror hand front-to-back along X shifts anatomical cross-product Z polarity
    palm_back_r = palm_front_r.copy()
    palm_back_r[:, 0] = 1.0 - palm_back_r[:, 0]
    feats_back = extract_landmark_features(palm_back_r, handedness="Right")

    assert np.isclose(np.linalg.norm(feats_front.palm_normal), 1.0, atol=1e-4)
    assert feats_front.palm_normal[2] * feats_back.palm_normal[2] < 0.0


def test_temporal_buffer_ordering_capacity_staleness_and_session_lru():
    buf = TemporalFrameBuffer(TemporalBufferConfig(window_size=16, min_frames=8, max_age_ms=1000.0, max_gap_ms=400.0))
    pts = make_hand_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    hand = _detected(pts)

    for k in range(20):
        window = buf.append(TemporalFrameSample(timestamp_ms=float(k * 50), frame_width=160, frame_height=120, hands=(hand,)))
    assert len(window) == 16  # capped to window_size=16
    assert window[0].timestamp_ms == 200.0

    # Non-monotonic timestamp rejected explicitly
    with pytest.raises(TemporalSequenceError, match="Out-of-order"):
        buf.append(TemporalFrameSample(timestamp_ms=900.0, frame_width=160, frame_height=120, hands=(hand,)))

    # Gap exceeding max_gap_ms resets stream cleanly
    after_gap = buf.append(TemporalFrameSample(timestamp_ms=2000.0, frame_width=160, frame_height=120, hands=(hand,)))
    assert len(after_gap) == 1

    store = SessionBufferStore(max_sessions=2, config=TemporalBufferConfig(window_size=16, min_frames=4))
    store.append("s1", TemporalFrameSample(10.0, 160, 120, (hand,)))
    store.append("s2", TemporalFrameSample(10.0, 160, 120, (hand,)))
    store.append("s3", TemporalFrameSample(10.0, 160, 120, (hand,)))
    assert store.active_session_count() == 2


def test_extract_window_kinematics_captures_motion_oscillation_and_missing_dropout():
    base_r = make_hand_landmarks({"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False})
    base_l = make_hand_landmarks({"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False}, mirror_x=True)

    # Oscillating index hand (lateral wag) + missing hand dropout on 2 frames
    xs_wave = [0.0, 0.08, 0.0, -0.08, 0.0, 0.08, 0.0, -0.08, 0.0, 0.08]
    samples = []
    for i, dx in enumerate(xs_wave):
        if i in (3, 7):
            samples.append(TemporalFrameSample(float(i * 60), 160, 120, hands=()))
            continue
        pr = base_r.copy()
        pr[:, 0] += dx
        samples.append(
            TemporalFrameSample(
                float(i * 60),
                160,
                120,
                hands=(_detected(pr, "Right"), _detected(base_l, "Left")),
            )
        )

    kin = extract_window_kinematics(samples)
    assert kin.frame_count == 10
    assert kin.valid_hand_frames == 8
    assert kin.two_hand_frames == 8
    assert np.isclose(kin.dropout_fraction, 0.2, atol=1e-4)
    assert kin.primary_x_reversals >= 2
    assert kin.primary_speed_rms > 0.0
    assert kin.feature_vector.shape == (30,)
    assert np.isfinite(kin.feature_vector).all()


def test_temporal_foundation_fail_closed_states_and_two_hand_guard():
    rec = TemporalFoundationRecognizer(window_size=16, min_frames=8, min_valid_hand_fraction=0.60)
    pts = make_hand_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})
    hand = _detected(pts)

    # 1. All empty -> no_hand
    empty_win = extract_window_kinematics([TemporalFrameSample(float(i * 50), 160, 120, ()) for i in range(10)])
    out_empty = rec.predict_sequence(empty_win)
    assert out_empty.status == "no_hand"
    assert out_empty.rejected is True

    # 2. Too few frames -> uncertain (insufficient_temporal_window)
    short_win = extract_window_kinematics([TemporalFrameSample(float(i * 50), 160, 120, (hand,)) for i in range(4)])
    out_short = rec.predict_sequence(short_win)
    assert out_short.status == "uncertain"
    assert out_short.rejection_reason == "insufficient_temporal_window"

    # 3. Heavy hand dropout -> uncertain (interrupted_hand_dropout)
    sparse = [
        TemporalFrameSample(float(i * 50), 160, 120, (hand,) if i < 3 else ())
        for i in range(10)
    ]
    out_sparse = rec.predict_sequence(extract_window_kinematics(sparse))
    assert out_sparse.status == "uncertain"
    assert out_sparse.rejection_reason == "interrupted_hand_dropout"

    # 4. Complete window without trained model -> unknown (never fabricates labels)
    ok_win = extract_window_kinematics([TemporalFrameSample(float(i * 50), 160, 120, (hand,)) for i in range(10)])
    out_ok = rec.predict_sequence(ok_win)
    assert out_ok.status == "unknown"
    assert out_ok.rejection_reason == "temporal_model_untrained"

    # 5. Trained classifier enforces two-hand fail-closed guard
    class _FixedProba:
        def predict_proba(self, _x):
            return np.array([[0.90, 0.10]])

    ml_seq = TemporalSequenceClassifier(
        pipeline=_FixedProba(),
        classes=["help", "hello"],
        two_hand_classes=frozenset({"help"}),
    )
    out_missing_2h = ml_seq.predict_sequence(ok_win)
    assert out_missing_2h.status == "uncertain"
    assert out_missing_2h.rejection_reason == "missing_second_hand_for_two_hand_sign"


def test_registry_and_sequence_api_backward_compatibility(tmp_path: Path):
    src_models = Path(__file__).resolve().parent.parent / "models"
    dst_models = tmp_path / "models"
    shutil.copytree(src_models, dst_models)

    reg = ModelRegistry(dst_models).load()
    # Static landmark_core stays active default; temporal remains experimental & unpromotable
    assert reg.active().id == "signary-landmark-core-v1"
    temp = reg.get("signary-temporal-foundation-v1")
    assert temp.usable is False
    assert temp.validated is False
    with pytest.raises(RegistryError):
        reg.promote("signary-temporal-foundation-v1")

    settings = Settings(model_dir=dst_models, inference_workers=1)
    app = create_app(settings)
    b64 = _png_b64()
    with TestClient(app) as client:
        info = client.get("/api/v1/model/info").json()
        assert info["defaultEngine"] == "landmark_core"
        assert info["engines"]["landmark_temporal"]["usable"] is False
        assert info["engines"]["landmark_temporal"]["windowSizeTarget"] == [16, 24]

        # Batch sequence endpoint returns explicit no_hand on blank frames
        res_batch = client.post(
            "/api/v1/predict/sequence",
            json={
                "frames": [
                    {"image": b64, "timestampMs": 100.0},
                    {"image": b64, "timestampMs": 160.0},
                ]
            },
        )
        assert res_batch.status_code == 200
        body = res_batch.json()
        assert body["status"] == "no_hand"
        assert body["model"]["engine"] == "landmark_temporal"
        assert body["model"]["usable"] is False
        assert body["windowStats"]["frameCount"] == 2

        # Out-of-order timestamps rejected cleanly with 400 invalid_request
        res_bad = client.post(
            "/api/v1/predict/sequence",
            json={
                "frames": [
                    {"image": b64, "timestampMs": 200.0},
                    {"image": b64, "timestampMs": 100.0},
                ]
            },
        )
        assert res_bad.status_code == 400
        assert res_bad.json()["error"]["code"] == "invalid_request"

        # Incremental session buffer mode
        r1 = client.post(
            "/api/v1/predict/sequence",
            json={"sessionId": "demo-sess", "frame": b64, "timestampMs": 1000.0, "resetBuffer": True},
        )
        r2 = client.post(
            "/api/v1/predict/sequence",
            json={"sessionId": "demo-sess", "frame": b64, "timestampMs": 1080.0},
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r2.json()["windowStats"]["frameCount"] == 2
