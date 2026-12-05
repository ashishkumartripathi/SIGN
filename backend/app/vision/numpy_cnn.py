"""Dependency-light forward pass for the inherited CNN.

Why this exists
---------------
The production inference path should not require a 600 MB TensorFlow install to
evaluate a 64x64 image with eleven layers. This module reads the *same* trained
weights straight out of the Keras HDF5 artefact with ``h5py`` and runs the forward
pass in NumPy.

It is not a re-implementation of the model: it is the same graph — three valid
convolutions with ReLU, three 2x2 max-pools, a flatten, one dense layer with ReLU
and a softmax head — evaluated with the identical parameter tensors, in the
identical order. ``backend/tests/test_numpy_cnn.py`` asserts numerical agreement
against Keras on the same inputs, which is what makes this a legitimate primary
path rather than an approximation.

Measured effect: removes TensorFlow from the runtime dependency set entirely
(Keras remains a training-time dependency, and remains supported at inference when
it is installed).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from ..logging_setup import get_logger

log = get_logger(__name__)

_CONV_LAYERS = ("conv2d", "conv2d_1", "conv2d_2")


class NumpyCnn:
    """Forward-only CNN evaluated with NumPy."""

    def __init__(self, h5_path: Path) -> None:
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - h5py is a base dependency
            raise RuntimeError("h5py is required for the NumPy inference backend") from exc

        self._lock = threading.Lock()
        with h5py.File(h5_path, "r") as handle:
            weights = handle["model_weights"]
            self.convs: list[tuple[np.ndarray, np.ndarray]] = []
            for name in _CONV_LAYERS:
                group = weights[name]["sequential"][name]
                kernel = np.asarray(group["kernel"], dtype=np.float32)
                bias = np.asarray(group["bias"], dtype=np.float32)
                self.convs.append((kernel, bias))
            self.dense_kernel = np.asarray(weights["dense"]["sequential"]["dense"]["kernel"], dtype=np.float32)
            self.dense_bias = np.asarray(weights["dense"]["sequential"]["dense"]["bias"], dtype=np.float32)
            self.head_kernel = np.asarray(weights["dense_1"]["sequential"]["dense_1"]["kernel"], dtype=np.float32)
            self.head_bias = np.asarray(weights["dense_1"]["sequential"]["dense_1"]["bias"], dtype=np.float32)

        self.num_classes = int(self.head_kernel.shape[1])
        self._validate()
        log.info(
            "numpy cnn loaded",
            extra={"classes": self.num_classes, "params": int(self.parameter_count)},
        )

    def _validate(self) -> None:
        expected_in = 3
        for index, (kernel, bias) in enumerate(self.convs):
            if kernel.shape[-2] != expected_in:
                raise ValueError(f"conv{index} expects {kernel.shape[-2]} input channels, previous stage produced {expected_in}")
            if kernel.shape[0] != kernel.shape[1]:
                raise ValueError(f"conv{index} kernel is not square")
            expected_in = kernel.shape[-1]
        if self.dense_kernel.shape[1] != self.head_kernel.shape[0]:
            raise ValueError("dense and head layer dimensions disagree")

    @property
    def parameter_count(self) -> int:
        total = sum(k.size + b.size for k, b in self.convs)
        return total + self.dense_kernel.size + self.dense_bias.size + self.head_kernel.size + self.head_bias.size

    # -- primitives --------------------------------------------------------
    @staticmethod
    def _conv2d_valid(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
        """3x3 (or kxk) valid convolution via an im2col matmul."""
        height, width, channels = x.shape
        k = kernel.shape[0]
        out_h, out_w = height - k + 1, width - k + 1
        # (out_h, out_w, C, k, k) -> (out_h*out_w, k*k*C)
        patches = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(0, 1))
        patches = patches.transpose(0, 1, 3, 4, 2).reshape(out_h * out_w, k * k * channels)
        flat = kernel.reshape(k * k * channels, -1)
        out = patches @ flat + bias
        return out.reshape(out_h, out_w, -1)

    @staticmethod
    def _maxpool2(x: np.ndarray) -> np.ndarray:
        height, width, channels = x.shape
        h2, w2 = height // 2, width // 2
        trimmed = x[: h2 * 2, : w2 * 2]
        return trimmed.reshape(h2, 2, w2, 2, channels).max(axis=(1, 3))

    # -- forward -----------------------------------------------------------
    def forward(self, batch: np.ndarray) -> np.ndarray:
        """``batch`` is (N, 64, 64, 3) float32 in [0, 1]. Returns (N, 30) probabilities."""
        if batch.ndim != 4 or batch.shape[-1] != 3:
            raise ValueError("forward expects (N, H, W, 3)")
        outputs = []
        for sample in batch.astype(np.float32):
            x = sample
            for kernel, bias in self.convs:
                x = np.maximum(self._conv2d_valid(x, kernel, bias), 0.0)
                x = self._maxpool2(x)
            flat = x.reshape(-1)  # channels-last, row-major — matches Keras Flatten
            if flat.shape[0] != self.dense_kernel.shape[0]:
                raise ValueError(f"flatten produced {flat.shape[0]} features, dense expects {self.dense_kernel.shape[0]}")
            hidden = np.maximum(flat @ self.dense_kernel + self.dense_bias, 0.0)
            logits = hidden @ self.head_kernel + self.head_bias
            shifted = logits - np.max(logits)
            exp = np.exp(shifted)
            outputs.append(exp / exp.sum())
        return np.stack(outputs, axis=0)

    def predict_proba(self, image_rgb: np.ndarray) -> np.ndarray:
        """Convenience wrapper for a single RGB uint8 image."""
        batch = (np.asarray(image_rgb, dtype=np.float32) / 255.0)[None, ...]
        with self._lock:
            return self.forward(batch)[0]
