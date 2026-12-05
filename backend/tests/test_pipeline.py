from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.vision.cnn import preprocess
from app.vision.hand_detector import HandObservation
from app.vision.pipeline import RecognitionEngine, crop_hand
from app.vocabulary import build_mapping

CLASSES = ("A", "A_aug") + tuple("BCDEFGHIJKLMNOPQRSTUVWXYZ") + ("del", "nothing", "space")


def landmarks_in(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """21 landmarks spread over the given pixel box."""
    xs = np.linspace(x0, x1, 21)
    ys = np.linspace(y0, y1, 21)
    return np.stack([xs, ys], axis=1).astype(np.float32)


def observation(x0: float, y0: float, x1: float, y1: float, *, too_small: bool = False) -> HandObservation:
    return HandObservation(
        present=True,
        hand_count=1,
        landmarks=np.zeros((21, 3), dtype=np.float32),
        landmarks_px=landmarks_in(x0, y0, x1, y1),
        handedness="Right",
        score=0.99,
        bbox_px=(int(x0), int(y0), int(x1), int(y1)),
        too_small=too_small,
    )


# ---------------------------------------------------------------------------
# preprocessing contract (must match the inherited training pipeline)
# ---------------------------------------------------------------------------
def test_preprocess_produces_single_batch_of_64_square_in_unit_range():
    # Gradient, so the assertion covers the full 0..255 -> 0..1 mapping.
    ramp = np.tile(np.linspace(0, 255, 90, dtype=np.uint8), (120, 1))
    image = np.stack([ramp, ramp, ramp], axis=-1)
    batch = preprocess(image)
    assert batch.shape == (1, 64, 64, 3)
    assert batch.dtype == np.float32
    # Resampling never lands exactly on the endpoints, so bound rather than equate.
    assert batch.min() < 0.01
    assert batch.max() > 0.99


def test_preprocess_rejects_wrong_channel_count():
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10), dtype=np.uint8))


# ---------------------------------------------------------------------------
# hand cropping
# ---------------------------------------------------------------------------
def test_crop_is_square_and_inside_the_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    patch = crop_hand(frame, observation(300, 200, 380, 280), padding=0.25)
    assert patch.shape[0] == patch.shape[1]
    assert 0 < patch.shape[0] <= 640


def test_crop_is_wider_than_the_raw_landmark_extent():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    raw = crop_hand(frame, observation(300, 200, 380, 280), padding=0.0)
    padded = crop_hand(frame, observation(300, 200, 380, 280), padding=0.5)
    assert padded.shape[0] > raw.shape[0]


def test_crop_clamps_at_frame_edges():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    patch = crop_hand(frame, observation(0, 0, 60, 60), padding=0.6)
    assert patch.shape[0] <= 240
    assert patch.shape[1] <= 320


def test_crop_without_a_hand_returns_the_frame():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    patch = crop_hand(frame, HandObservation(present=False), padding=0.2)
    assert patch.shape == frame.shape


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------
class FakeDetector:
    def __init__(self, observation_value: HandObservation):
        self._observation = observation_value
        self.calls = 0

    def detect(self, rgb: np.ndarray) -> HandObservation:
        self.calls += 1
        return self._observation


class FakeClassifier:
    """Returns a preset distribution; records whether it was even invoked."""

    def __init__(self, distribution: np.ndarray):
        self.distribution = distribution
        self.calls = 0
        self.last_input = None

    def predict_proba(self, image_rgb: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.last_input = image_rgb
        return self.distribution


def distribution(**overrides: float) -> np.ndarray:
    base = np.full(len(CLASSES), 0.001, dtype=np.float64)
    for label, value in overrides.items():
        base[CLASSES.index(label)] = value
    return base / base.sum()


@pytest.fixture
def engine_factory(settings):
    def build(observation_value: HandObservation, probs: np.ndarray):
        detector = FakeDetector(observation_value)
        classifier = FakeClassifier(probs)
        engine = RecognitionEngine(
            settings=settings,
            model=SimpleNamespace(id="test-model", version="0.0.1", labels=CLASSES, mapping=build_mapping(CLASSES)),
            detector=detector,
            classifier=classifier,
        )
        return engine, detector, classifier

    return build


def test_no_hand_skips_classification_entirely(engine_factory):
    engine, detector, classifier = engine_factory(HandObservation(present=False), distribution(A=0.99))
    result = engine.recognize(np.zeros((240, 320, 3), dtype=np.uint8))
    assert result.decision.status == "no_hand"
    assert detector.calls == 1
    # The most important cost property: no hand means no CNN call at all.
    assert classifier.calls == 0


def test_confident_detection_yields_recognized_letter(engine_factory):
    engine, _, classifier = engine_factory(observation(100, 100, 200, 200), distribution(C=0.95))
    result = engine.recognize(np.zeros((240, 320, 3), dtype=np.uint8))
    assert result.decision.status == "recognized"
    assert result.decision.gesture is not None
    assert result.decision.gesture.label == "C"
    assert classifier.calls == 1


def test_classifier_receives_a_crop_not_the_whole_frame(engine_factory):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    engine, _, classifier = engine_factory(observation(300, 250, 380, 330), distribution(V=0.9))
    engine.recognize(frame)
    assert classifier.last_input is not None
    assert classifier.last_input.shape[0] < frame.shape[0]
    assert classifier.last_input.shape[1] < frame.shape[1]


def test_public_payload_contains_required_fields(engine_factory):
    engine, _, _ = engine_factory(observation(100, 100, 200, 200), distribution(L=0.92))
    result = engine.recognize(np.zeros((240, 320, 3), dtype=np.uint8))
    payload = result.as_public(SimpleNamespace(id="m", version="1"))

    for key in ("status", "gesture", "confidence", "margin", "rejection", "alternatives", "hand", "timing", "model"):
        assert key in payload
    assert payload["hand"]["detected"] is True
    assert payload["gesture"]["label"] == "L"
    assert payload["timing"]["total"] >= 0


def test_tiny_hand_reports_unknown(engine_factory):
    engine, _, _ = engine_factory(
        observation(100, 100, 120, 120, too_small=True), distribution(A=0.97)
    )
    result = engine.recognize(np.zeros((240, 320, 3), dtype=np.uint8))
    assert result.decision.status == "unknown"
    assert result.decision.reason == "hand_too_small"


