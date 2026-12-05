"""Landmark ML training pipeline with model selection on validation data and registry gating."""

from __future__ import annotations

import json
import uuid
import pickle
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.config import Settings
from app.dataset.store import DatasetStore
from app.model_registry import ModelRegistry
from training.split_dataset import split_feature_records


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


def _evaluate_landmark_pipeline(
    pipeline: Any,
    classes: list[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    min_confidence: float,
    min_margin: float,
    ood_features: np.ndarray,
) -> dict[str, Any]:
    import time

    latencies_ms: list[float] = []
    probs_list: list[np.ndarray] = []
    for row in x_test:
        t0 = time.perf_counter()
        probs = np.asarray(pipeline.predict_proba(row.reshape(1, -1))[0], dtype=np.float64)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_list.append(probs)

    probs_mat = np.vstack(probs_list)
    y_pred = [classes[int(i)] for i in np.argmax(probs_mat, axis=1)]

    acc = float(accuracy_score(y_test, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    ood_probs = np.asarray(pipeline.predict_proba(ood_features), dtype=np.float64)
    ood_accepted = 0
    for probs in ood_probs:
        order = np.argsort(probs)[::-1]
        top_p = float(probs[order[0]])
        sec_p = float(probs[order[1]]) if len(order) > 1 else 0.0
        if top_p >= min_confidence and (top_p - sec_p) >= min_margin:
            ood_accepted += 1

    return {
        "test_samples": int(len(y_test)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "ood_false_acceptance_rate": round(ood_accepted / max(1, len(ood_features)), 4),
        "median_latency_ms": round(float(np.median(latencies_ms)), 3),
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
    }


def train_landmark_model(
    *,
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

    rng = np.random.default_rng(seed)
    ood_vectors = rng.normal(loc=0.0, scale=2.5, size=(30, x_train.shape[1])).astype(
        np.float32
    )

    test_metrics = _evaluate_landmark_pipeline(
        best_pipeline,
        classes=list(best_pipeline.classes_),
        x_test=x_test,
        y_test=y_test,
        min_confidence=settings.confidence_threshold,
        min_margin=settings.margin_threshold,
        ood_features=ood_vectors,
    )
    test_metrics["validation_leaderboard"] = val_leaderboard
    test_metrics["split_strategy"] = splits["strategy"]

    validated = bool(test_metrics["macro_f1"] >= min_test_f1)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    # Second-resolution stamps collide when two runs start in the same second
    # (a retry, a batch job, or a test that trains twice), which surfaced as
    # "Model id already exists" instead of a usable model.
    model_id = f"signary-landmark-ml-{dataset_id}-{stamp}-{uuid.uuid4().hex[:6]}"

    out_dir = settings.model_dir / "landmark_ml" / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_abs = out_dir / "model.pkl"
    with open(artifact_abs, "wb") as f:
        pickle.dump(
            {
                "pipeline": best_pipeline,
                "classes": list(best_pipeline.classes_),
                "algorithm": best_name,
                "version": stamp,
            },
            f,
        )

    training_config = {
        "selected_algorithm": best_name,
        "feature_dim": int(x_train.shape[1]),
        "min_test_f1_gate": min_test_f1,
        "seed": seed,
    }
    manifest_abs = out_dir / "manifest.json"
    manifest_abs.write_text(
        json.dumps(
            {
                "id": model_id,
                "dataset_id": dataset_id,
                "classes": classes,
                "metrics": test_metrics,
                "training_config": training_config,
                "validated": validated,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    artifact_rel = str(artifact_abs.relative_to(settings.model_dir)).replace("\\", "/")
    entry = registry.register_landmark_ml(
        model_id=model_id,
        version=stamp,
        dataset_version=f"{dataset_id}:{len(records)}",
        classes=classes,
        metrics=test_metrics,
        training_config=training_config,
        artifact_rel_path=artifact_rel,
        validated=validated,
        auto_promote=auto_promote and validated,
    )

    return {
        "model": entry.public_info(),
        "validated": validated,
        "auto_promoted": bool(auto_promote and validated),
        "metrics": test_metrics,
    }



