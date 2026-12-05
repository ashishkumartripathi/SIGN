"""Landmark ML training pipeline with model selection on validation data and registry gating."""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..app.config import Settings
from ..app.dataset.registry import ModelRegistry
from ..app.dataset.store import DatasetStore
from .evaluate import evaluate_classifier
from .split_dataset import split_feature_records


def _build_candidate_pipelines(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "extra_trees": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        random_state=seed,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=seed,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "rbf_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            kernel="rbf",
                            C=3.0,
                            gamma="scale",
                            class_weight="balanced",
                            random_state=seed,
                        ),
                        cv=2,
                    ),
                ),
            ]
        ),
    }


def train_landmark_model(
    settings: Settings,
    store: DatasetStore,
    registry: ModelRegistry,
    dataset_id: str,
    min_test_f1: float = 0.70,
    auto_promote: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train candidate landmark ML models, select on validation, evaluate on test, and register."""
    records = store.load_feature_records(dataset_id)
    splits = split_feature_records(records, seed=seed)

    x_train = np.asarray([r["feature_vector"] for r in splits["train"]], dtype=np.float32)
    y_train = np.asarray([r["label"] for r in splits["train"]])
    x_val = np.asarray([r["feature_vector"] for r in splits["val"]], dtype=np.float32)
    y_val = np.asarray([r["label"] for r in splits["val"]])
    x_test = np.asarray([r["feature_vector"] for r in splits["test"]], dtype=np.float32)
    y_test = np.asarray([r["label"] for r in splits["test"]])

    classes = sorted(set(y_train.tolist()))
    candidates = _build_candidate_pipelines(seed=seed)

    val_leaderboard: list[dict[str, Any]] = []
    best_name = ""
    best_pipeline: Any = None
    best_val_f1 = -1.0

    for name, pipe in candidates.items():
        pipe.fit(x_train, y_train)
        val_pred = pipe.predict(x_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_leaderboard.append(
            {
                "algorithm": name,
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_name = name
            best_pipeline = pipe

    # Generate random out-of-distribution feature vectors for FAR measurement
    rng = np.random.default_rng(seed)
    ood_vectors = rng.normal(loc=0.0, scale=2.5, size=(30, x_train.shape[1])).astype(
        np.float32
    )

    test_metrics = evaluate_classifier(
        best_pipeline,
        classes=list(best_pipeline.classes_),
        x_test=x_test,
        y_test=y_test,
        min_confidence=settings.landmark_min_confidence,
        min_margin=settings.landmark_min_margin,
        ood_features=ood_vectors,
    )
    test_metrics["validation_leaderboard"] = val_leaderboard
    test_metrics["split_strategy"] = splits["strategy"]
    test_metrics["split_sizes"] = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
    }

    validated = bool(test_metrics["macro_f1"] >= min_test_f1)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    version = f"landmark-ml-{dataset_id}-{stamp}"

    out_dir = settings.landmark_ml_dir / version
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_abs = out_dir / "model.pkl"
    manifest_abs = out_dir / "manifest.json"

    with open(artifact_abs, "wb") as f:
        pickle.dump(
            {
                "pipeline": best_pipeline,
                "classes": list(best_pipeline.classes_),
                "algorithm": best_name,
                "version": version,
            },
            f,
        )

    training_config = {
        "selected_algorithm": best_name,
        "feature_dim": int(x_train.shape[1]),
        "min_test_f1_gate": min_test_f1,
        "seed": seed,
    }
    with open(manifest_abs, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": version,
                "dataset_id": dataset_id,
                "classes": classes,
                "metrics": test_metrics,
                "training_config": training_config,
                "validated": validated,
            },
            f,
            indent=2,
        )

    artifact_rel = str(artifact_abs.relative_to(settings.models_dir)).replace("\\", "/")
    manifest_rel = str(manifest_abs.relative_to(settings.models_dir)).replace("\\", "/")

    record = registry.register_model(
        version=version,
        model_family="landmark_ml",
        dataset_version=f"{dataset_id}:{len(records)}",
        classes=classes,
        metrics=test_metrics,
        training_config=training_config,
        artifact_rel_path=artifact_rel,
        manifest_rel_path=manifest_rel,
        validated=validated,
        auto_promote=auto_promote and validated,
    )

    return {
        "model": record,
        "validated": validated,
        "auto_promoted": bool(auto_promote and validated),
        "metrics": test_metrics,
    }
