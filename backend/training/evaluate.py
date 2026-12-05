"""Objective model evaluation metrics: accuracy, P/R/F1, confusion matrix, OOD FAR, and latency."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_classifier(
    pipeline: Any,
    classes: list[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    min_confidence: float = 0.62,
    min_margin: float = 0.14,
    ood_features: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute held-out classification, rejection, OOD false acceptance, and latency metrics."""
    latencies_ms: list[float] = []
    probs_list: list[np.ndarray] = []

    for row in x_test:
        t0 = time.perf_counter()
        probs = np.asarray(pipeline.predict_proba(row.reshape(1, -1))[0], dtype=np.float64)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs_list.append(probs)

    probs_mat = np.vstack(probs_list)
    raw_pred_idx = np.argmax(probs_mat, axis=1)
    y_pred_raw = [classes[int(i)] for i in raw_pred_idx]

    # Rejection-aware predictions
    accepted_mask: list[bool] = []
    for probs in probs_mat:
        order = np.argsort(probs)[::-1]
        top_p = float(probs[order[0]])
        sec_p = float(probs[order[1]]) if len(order) > 1 else 0.0
        accepted_mask.append(top_p >= min_confidence and (top_p - sec_p) >= min_margin)

    acc = float(accuracy_score(y_test, y_pred_raw))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred_raw, labels=classes, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_test, y_pred_raw, labels=classes, average=None, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred_raw, labels=classes)

    per_class = {
        cls: {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }
        for idx, cls in enumerate(classes)
    }

    accepted_correct = sum(
        1
        for ok, yt, yp in zip(accepted_mask, y_test, y_pred_raw)
        if ok and yt == yp
    )
    accepted_total = sum(1 for ok in accepted_mask if ok)
    in_dist_rejection_rate = 1.0 - (accepted_total / max(1, len(y_test)))
    selective_accuracy = (
        accepted_correct / accepted_total if accepted_total > 0 else 0.0
    )

    ood_far = None
    if ood_features is not None and len(ood_features) > 0:
        ood_probs = np.asarray(pipeline.predict_proba(ood_features), dtype=np.float64)
        ood_accepted = 0
        for probs in ood_probs:
            order = np.argsort(probs)[::-1]
            top_p = float(probs[order[0]])
            sec_p = float(probs[order[1]]) if len(order) > 1 else 0.0
            if top_p >= min_confidence and (top_p - sec_p) >= min_margin:
                ood_accepted += 1
        ood_far = round(ood_accepted / len(ood_features), 4)

    return {
        "test_samples": int(len(y_test)),
        "accuracy": round(acc, 4),
        "selective_accuracy": round(float(selective_accuracy), 4),
        "in_dist_rejection_rate": round(float(in_dist_rejection_rate), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "ood_false_acceptance_rate": ood_far,
        "median_latency_ms": round(float(np.median(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "per_class": per_class,
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
    }
