"""Repaired Keras CNN training pipeline (fixes test leakage and destructive horizontal flip)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def train_cnn_from_split_dir(
    split_dir: Path,
    output_dir: Path,
    img_size: int = 64,
    batch_size: int = 32,
    epochs: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Train an image CNN using proper train/val/test separation and handedness-safe augmentations."""
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    tf.keras.utils.set_random_seed(seed)
    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    test_dir = split_dir / "test"

    for d in (train_dir, val_dir, test_dir):
        if not d.exists():
            raise FileNotFoundError(f"Expected split directory missing: {d}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="categorical",
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)

    # Handedness-preserving augmentation (no horizontal flip!)
    # Input tensor is expected in [0, 1] float32 range for consistency with inference wrapper.
    norm_layer = tf.keras.layers.Rescaling(1.0 / 255.0)
    train_ds = train_ds.map(lambda x, y: (norm_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (norm_layer(x), y))
    test_ds = test_ds.map(lambda x, y: (norm_layer(x), y))

    aug_layer = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomContrast(0.10),
        ]
    )

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(img_size, img_size, 3)),
            aug_layer,
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.45),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "sign_language_model.h5"
    labels_path = output_dir / "labels.json"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path),
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    # Evaluate ONLY on held-out test_ds after training completes
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch_x, batch_y in test_ds:
        probs = model.predict(batch_x, verbose=0)
        y_true.extend(np.argmax(batch_y.numpy(), axis=1).tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    labels_map = {str(i): name for i, name in enumerate(class_names)}
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels_map, f, indent=2)

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "classes": class_names,
        "test_samples": len(y_true),
        "test_accuracy": round(acc, 4),
        "test_macro_precision": round(float(macro_p), 4),
        "test_macro_recall": round(float(macro_r), 4),
        "test_macro_f1": round(float(macro_f1), 4),
        "model_path": str(model_path),
    }
    with open(output_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SignScribe CNN on train/val/test directory.")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    report = train_cnn_from_split_dir(
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
