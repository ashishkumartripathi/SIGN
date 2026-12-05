"""Participant-independent dataset splitting with strict leakage prevention and diagnostics."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


class InsufficientParticipantsError(ValueError):
    """Raised when participant counts cannot support the requested train/val/test partition."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def _participant_of(sample: dict[str, Any]) -> str:
    pid = sample.get("participant_id") or sample.get("subject_id")
    if not pid:
        raise ValueError(f"Sample {sample.get('sample_id', '<unknown>')} lacks participant_id/subject_id.")
    return str(pid)


def _label_of(sample: dict[str, Any]) -> str:
    return str(sample.get("sign_id") or sample.get("label") or "")


def _hash_of(sample: dict[str, Any]) -> str | None:
    return sample.get("sequence_sha256") or sample.get("image_sha256")


def split_participant_dataset(
    samples: list[dict[str, Any]],
    *,
    dataset_version: str = "unversioned",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    include_val: bool = True,
    include_test: bool = True,
    min_test_participants: int = 1,
    min_val_participants: int = 1,
    allow_diagnostic_only: bool = False,
) -> dict[str, Any]:
    """Deterministically partition samples strictly at the participant level.

    Never falls back to sample-level or session-level random splitting. Refuses to
    create a test split when participant counts are insufficient for the requested
    partition, returning explicit statistical diagnostics instead.
    """
    expected_sum = train_ratio + (val_ratio if include_val else 0.0) + (test_ratio if include_test else 0.0)
    if abs(expected_sum - 1.0) > 1e-6:
        raise ValueError(f"Active split ratios must sum to 1.0 (got {expected_sum:.4f}).")

    by_participant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_participant[_participant_of(sample)].append(sample)

    participants = sorted(by_participant.keys())
    n_participants = len(participants)
    n_samples = len(samples)

    required_participants = 1 + (min_val_participants if include_val else 0) + (min_test_participants if include_test else 0)

    statistical_limitations = [
        "Participant-independent evaluation generalizes only over unseen signers represented in the participant pool.",
    ]
    if n_participants < 10:
        statistical_limitations.append(
            f"Small participant population (N={n_participants} < 10): holdout metrics have wide confidence intervals and reflect individual signer style bias."
        )
    if n_samples < 30:
        statistical_limitations.append(
            f"Small sample count (N={n_samples} < 30): class-level precision/recall estimates are unstable."
        )

    if n_participants < required_participants:
        diagnostics = {
            "status": "insufficient_participants",
            "test_split_created": False,
            "dataset_version": dataset_version,
            "participant_count": n_participants,
            "minimum_required_participants": required_participants,
            "sample_count": n_samples,
            "reason": (
                f"Found {n_participants} distinct participant(s), but {required_participants} are required "
                f"for participant-independent train"
                + ("/val" if include_val else "")
                + ("/test" if include_test else "")
                + " splitting. Refusing to create a test split or fall back to sample-level random splitting."
            ),
            "statistical_limitations": statistical_limitations,
        }
        if allow_diagnostic_only:
            return diagnostics
        raise InsufficientParticipantsError(diagnostics["reason"], diagnostics)

    rng = random.Random(seed)
    shuffled = list(participants)
    rng.shuffle(shuffled)

    n_test = max(min_test_participants, round(n_participants * test_ratio)) if include_test else 0
    n_val = max(min_val_participants, round(n_participants * val_ratio)) if include_val else 0

    # Ensure train keeps at least 1 participant
    while n_test + n_val >= n_participants:
        if include_val and n_val > min_val_participants:
            n_val -= 1
        elif include_test and n_test > min_test_participants:
            n_test -= 1
        else:
            break

    n_train = n_participants - n_test - n_val
    if n_train < 1:
        diagnostics = {
            "status": "insufficient_participants",
            "test_split_created": False,
            "dataset_version": dataset_version,
            "participant_count": n_participants,
            "minimum_required_participants": required_participants,
            "sample_count": n_samples,
            "reason": "Unable to allocate at least 1 training participant alongside val/test partitions.",
            "statistical_limitations": statistical_limitations,
        }
        if allow_diagnostic_only:
            return diagnostics
        raise InsufficientParticipantsError(diagnostics["reason"], diagnostics)

    test_pids = set(shuffled[:n_test])
    val_pids = set(shuffled[n_test : n_test + n_val])
    train_pids = set(shuffled[n_test + n_val :])

    split_buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for pid in sorted(train_pids):
        split_buckets["train"].extend(by_participant[pid])
    for pid in sorted(val_pids):
        split_buckets["val"].extend(by_participant[pid])
    for pid in sorted(test_pids):
        split_buckets["test"].extend(by_participant[pid])

    # Explicit zero-leakage verification across participants and sequence hashes
    assert not (train_pids & val_pids), "Participant leakage detected between train and val."
    assert not (train_pids & test_pids), "Participant leakage detected between train and test."
    assert not (val_pids & test_pids), "Participant leakage detected between val and test."

    split_hashes: dict[str, set[str]] = {
        name: {h for s in rows if (h := _hash_of(s)) is not None}
        for name, rows in split_buckets.items()
    }
    hash_overlap_tv = split_hashes["train"] & split_hashes["val"]
    hash_overlap_tt = split_hashes["train"] & split_hashes["test"]
    hash_overlap_vt = split_hashes["val"] & split_hashes["test"]
    hash_overlaps = sorted(hash_overlap_tv | hash_overlap_tt | hash_overlap_vt)
    if hash_overlaps:
        raise ValueError(
            f"Duplicate sequence/content hash leakage detected across splits ({len(hash_overlaps)} shared hashes)."
        )

    all_classes = sorted({_label_of(s) for s in samples if _label_of(s)})
    class_distribution: dict[str, dict[str, int]] = {}
    missing_class_warnings: list[str] = []

    active_split_names = ["train"] + (["val"] if include_val else []) + (["test"] if include_test else [])
    for split_name in active_split_names:
        counts = {cls: 0 for cls in all_classes}
        for s in split_buckets[split_name]:
            lbl = _label_of(s)
            if lbl in counts:
                counts[lbl] += 1
        class_distribution[split_name] = counts
        missing = [cls for cls, cnt in counts.items() if cnt == 0]
        if missing:
            missing_class_warnings.append(
                f"Split '{split_name}' is missing {len(missing)} class(es): {', '.join(missing)}"
            )

    return {
        "status": "ok",
        "strategy": "participant_level_disjoint_split",
        "test_split_created": bool(include_test and len(test_pids) > 0),
        "dataset_version": dataset_version,
        "split_config": {
            "seed": seed,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio if include_val else 0.0,
            "test_ratio": test_ratio if include_test else 0.0,
            "include_val": include_val,
            "include_test": include_test,
        },
        "participant_counts": {
            "total": n_participants,
            "train": len(train_pids),
            "val": len(val_pids),
            "test": len(test_pids),
        },
        "sample_counts": {
            "total": n_samples,
            "train": len(split_buckets["train"]),
            "val": len(split_buckets["val"]),
            "test": len(split_buckets["test"]),
        },
        "participants": {
            "train": sorted(train_pids),
            "val": sorted(val_pids),
            "test": sorted(test_pids),
        },
        "class_distribution": class_distribution,
        "missing_class_warnings": missing_class_warnings,
        "leakage_check": {
            "participant_overlap": False,
            "sequence_hash_overlap": False,
            "verified": True,
        },
        "statistical_limitations": statistical_limitations,
        "sample_ids": {
            name: [str(s["sample_id"]) for s in split_buckets[name]]
            for name in ("train", "val", "test")
        },
        "splits": split_buckets,
    }
