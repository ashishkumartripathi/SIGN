"""Numerical equivalence between the NumPy forward pass and Keras.

This is the test that makes the dependency-light inference backend legitimate: if
the two disagree, the NumPy path is not running the trained model and must not be
used in production.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.vision.numpy_cnn import NumpyCnn

MODEL = Path(__file__).resolve().parent.parent / "models" / "signary-cnn-v1" / "model.h5"


@pytest.fixture(scope="module")
def numpy_cnn() -> NumpyCnn:
    return NumpyCnn(MODEL)


def test_artefact_is_present():
    assert MODEL.is_file(), f"expected the trained artefact at {MODEL}"


def test_head_has_thirty_units(numpy_cnn: NumpyCnn):
    assert numpy_cnn.num_classes == 30


def test_parameter_count_is_plausible_for_the_declared_architecture(numpy_cnn: NumpyCnn):
    # conv: 3*3*3*32 + 3*3*32*64 + 3*3*64*128 ; dense 4608*128 ; head 128*30
    conv = 3 * 3 * 3 * 32 + 3 * 3 * 32 * 64 + 3 * 3 * 64 * 128
    conv_bias = 32 + 64 + 128
    dense = 4608 * 128 + 128 + 128 * 30 + 30
    assert numpy_cnn.parameter_count == conv + conv_bias + dense


def test_forward_returns_a_distribution(numpy_cnn: NumpyCnn):
    rng = np.random.default_rng(7)
    batch = rng.random((2, 64, 64, 3), dtype=np.float32)
    probs = numpy_cnn.forward(batch)
    assert probs.shape == (2, 30)
    assert np.all(probs >= 0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_rejects_wrong_input_rank(numpy_cnn: NumpyCnn):
    with pytest.raises(ValueError):
        numpy_cnn.forward(np.zeros((64, 64), dtype=np.float32))


@pytest.mark.integration
def test_matches_keras_within_tolerance(numpy_cnn: NumpyCnn):
    keras = pytest.importorskip("keras", reason="Keras is not installed")
    model = keras.models.load_model(str(MODEL), compile=False)

    rng = np.random.default_rng(1234)
    worst = 0.0
    for _ in range(5):
        batch = rng.random((1, 64, 64, 3), dtype=np.float32)
        reference = np.asarray(model(batch, training=False)).reshape(-1)
        candidate = numpy_cnn.forward(batch)[0]
        worst = max(worst, float(np.max(np.abs(reference - candidate))))

    # Float32 accumulation order differs between TF kernels and NumPy matmul; 1e-3
    # is comfortably inside the noise floor and far below any decision threshold.
    assert worst < 1e-3, f"max absolute deviation {worst:.2e} exceeds tolerance"


@pytest.mark.integration
def test_agrees_on_argmax_for_random_inputs(numpy_cnn: NumpyCnn):
    keras = pytest.importorskip("keras", reason="Keras is not installed")
    model = keras.models.load_model(str(MODEL), compile=False)

    rng = np.random.default_rng(99)
    batch = rng.random((8, 64, 64, 3), dtype=np.float32)
    reference = np.argmax(np.asarray(model(batch, training=False)), axis=1)
    candidate = np.argmax(numpy_cnn.forward(batch), axis=1)
    assert np.array_equal(reference, candidate)
