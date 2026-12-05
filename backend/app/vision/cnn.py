"""Classifier adapter around the inherited Keras CNN.

The preprocessing contract is preserved exactly from the legacy ``app.py``:

    RGB -> resize to 64x64 -> /255.0 -> channels-last -> batch of 1

Three deliberate changes, each justified in docs/AI_MODEL_CARD.md:

1. The image handed to this module is already **cropped to the detected hand** by
   the pipeline. The legacy code resized the whole photograph, which pushed the
   hand down to a few dozen pixels and is the main cause of its poor real-world
   accuracy. The contract is unchanged; only its input framing is corrected.
2. ``model(x, training=False)`` is called directly instead of ``model.predict``.
   ``predict`` builds a tf.data pipeline and callback stack per call — tens of
   milliseconds of overhead on a 64x64 image. Direct invocation is numerically
   identical.
3. Three interchangeable execution backends over the same weights:

   ``keras``  the canonical Keras/TensorFlow graph
   ``tflite`` a converted flatbuffer, when one has been exported
   ``numpy``  a dependency-light forward pass (``numpy_cnn.py``) so the product
              still runs where TensorFlow is not installed

   Selection is explicit via ``backend`` or automatic in that order.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..logging_setup import get_logger
from .numpy_cnn import NumpyCnn

log = get_logger(__name__)

INPUT_SIZE = 64
# Pillow's default resample, which the legacy path used implicitly.
_RESAMPLE = Image.Resampling.BICUBIC

BackendName = str  # "keras" | "tflite" | "numpy"


class ClassifierUnavailable(RuntimeError):
    """Raised when no usable artefact or backend could be initialised."""


def preprocess(image_rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Hand crop -> (1, size, size, 3) float32 in [0, 1].

    Module-level so tests can assert the contract without instantiating a model.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("preprocess expects an (H, W, 3) RGB array")
    pil = Image.fromarray(np.ascontiguousarray(image_rgb, dtype=np.uint8), mode="RGB")
    if pil.size != (size, size):
        pil = pil.resize((size, size), resample=_RESAMPLE)
    array = np.asarray(pil, dtype=np.float32) / 255.0
    return array[None, ...]


def _tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401,PLC0415
    except Exception:
        return False
    return True


class CnnClassifier:
    """Thread-safe wrapper over one loaded artefact."""

    def __init__(
        self,
        *,
        model_path: Path,
        labels: tuple[str, ...],
        prefer_tflite: bool = True,
        tflite_path: Path | None = None,
        backend: str = "auto",
    ) -> None:
        self.labels = tuple(labels)
        self.num_classes = len(self.labels)
        self._lock = threading.Lock()
        self._mode: BackendName = "unknown"
        self._keras = None
        self._interp = None
        self._tflite_input = None
        self._tflite_output = None
        self._numpy: NumpyCnn | None = None
        self.load_seconds = 0.0

        started = time.perf_counter()
        self._mode = self._select_backend(model_path, tflite_path, prefer_tflite, backend)
        self.load_seconds = round(time.perf_counter() - started, 3)
        log.info(
            "classifier loaded",
            extra={"mode": self._mode, "classes": self.num_classes, "loadSeconds": self.load_seconds},
        )

    # -- backend selection -------------------------------------------------
    def _select_backend(
        self,
        model_path: Path,
        tflite_path: Path | None,
        prefer_tflite: bool,
        requested: str,
    ) -> BackendName:
        requested = (requested or "auto").lower()
        if not model_path.exists() and not (tflite_path and tflite_path.exists()):
            raise ClassifierUnavailable(f"model artefact missing: {model_path.name}")

        candidates: list[str]
        if requested == "auto":
            candidates = []
            if prefer_tflite and tflite_path and tflite_path.exists():
                candidates.append("tflite")
            candidates.extend(["keras", "numpy"])
        else:
            if requested not in {"keras", "tflite", "numpy"}:
                raise ClassifierUnavailable(f"unknown inference backend {requested!r}")
            candidates = [requested]

        errors: list[str] = []
        for candidate in candidates:
            try:
                if candidate == "tflite":
                    if not (tflite_path and tflite_path.exists()):
                        raise ClassifierUnavailable("no .tflite artefact present")
                    self._load_tflite(tflite_path)
                elif candidate == "keras":
                    self._load_keras(model_path)
                else:
                    self._numpy = NumpyCnn(model_path)
                    if self._numpy.num_classes != self.num_classes:
                        raise ClassifierUnavailable(
                            f"numpy head outputs {self._numpy.num_classes} classes, expected {self.num_classes}"
                        )
                return candidate
            except Exception as exc:  # noqa: BLE001 - try the next backend
                errors.append(f"{candidate}: {exc}")
                log.info("inference backend unavailable", extra={"backend": candidate, "reason": str(exc)})

        raise ClassifierUnavailable("; ".join(errors) or "no inference backend could be initialised")

    def _load_keras(self, path: Path) -> None:
        if not path.exists():
            raise ClassifierUnavailable(f"model artefact missing: {path.name}")
        import keras  # noqa: PLC0415 - deliberate lazy import

        # compile=False: inference needs no optimiser state, and skipping it avoids
        # failures on artefacts saved under a different Keras minor.
        model = keras.models.load_model(str(path), compile=False)
        shape = getattr(model, "input_shape", None)
        if shape and tuple(shape[1:3]) != (INPUT_SIZE, INPUT_SIZE):
            log.warning("unexpected model input shape", extra={"inputShape": list(shape)})
        if int(model.output_shape[-1]) != self.num_classes:
            raise ClassifierUnavailable(
                f"artefact outputs {model.output_shape[-1]} classes but {self.num_classes} labels were supplied"
            )
        self._keras = model

    def _load_tflite(self, path: Path) -> None:
        import tensorflow as tf  # noqa: PLC0415

        interp = tf.lite.Interpreter(model_path=str(path), num_threads=2)
        interp.allocate_tensors()
        self._tflite_input = interp.get_input_details()[0]
        self._tflite_output = interp.get_output_details()[0]
        self._interp = interp

    # -- inference ---------------------------------------------------------
    @property
    def mode(self) -> str:
        return self._mode

    def predict_proba(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return a length-``num_classes`` probability vector."""
        batch = preprocess(image_rgb)
        with self._lock:
            if self._mode == "keras":
                out = self._keras(batch, training=False)
                try:
                    out = out.numpy()
                except AttributeError:  # pragma: no cover - non-eager backends
                    out = np.asarray(out)
            elif self._mode == "tflite":
                interp = self._interp
                assert interp is not None
                if tuple(self._tflite_input["shape"]) != batch.shape:
                    interp.resize_tensor_input(self._tflite_input["index"], batch.shape)
                    interp.allocate_tensors()
                interp.set_tensor(self._tflite_input["index"], batch.astype(np.float32))
                interp.invoke()
                out = interp.get_tensor(self._tflite_output["index"])
            else:
                assert self._numpy is not None
                out = self._numpy.forward(batch)

        probs = np.asarray(out, dtype=np.float64).reshape(-1)
        if probs.size != self.num_classes:
            raise ClassifierUnavailable(f"model returned {probs.size} scores for {self.num_classes} classes")
        # Re-normalise rather than trust: a quantised artefact can emit rows that do
        # not sum to 1. Guard NaN/all-zero rows too.
        if not np.isfinite(probs).all():
            probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        total = float(probs.sum())
        if total <= 0:
            probs = np.full_like(probs, 1.0 / probs.size)
        elif abs(total - 1.0) > 1e-4:
            probs = probs / total
        return probs

    def close(self) -> None:
        self._keras = None
        self._interp = None
        self._numpy = None
