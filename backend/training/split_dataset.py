"""Leakage-resistant dataset splitting for landmark records and directory-based image datasets."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit


def split_feature_records(
    records: list[dict[str, Any]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Split manifest feature records without leaking same-session/subject samples across splits."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    if len(records) < 6:
        raise ValueError("At least 6 records are required to form train/val/test splits.")

    labels = np.array([r["label"] for r in records])
    groups = np.array(
        [f"{r.get('subject_id', 'default')}::{r.get('session_id', 's1')}" for r in records]
    )
    unique_classes = sorted(set(labels.tolist()))
    if len(unique_classes) < 2:
        raise ValueError("At least 2 distinct gesture classes are required for training.")

    unique_groups = set(groups.tolist())
    idx_all = np.arange(len(records))

    if len(unique_groups) >= 3:
        split_strategy = "group_shuffle_split"
        gss1 = GroupShuffleSplit(
            n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
        )
        train_idx, temp_idx = next(gss1.split(idx_all, labels, groups))
        temp_labels = labels[temp_idx]
        temp_groups = groups[temp_idx]
        if len(set(temp_groups.tolist())) >= 2:
            rel_test = test_ratio / (val_ratio + test_ratio)
            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
            val_rel, test_rel = next(gss2.split(temp_idx, temp_labels, temp_groups))
            val_idx = temp_idx[val_rel]
            test_idx = temp_idx[test_rel]
        else:
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
            val_rel, test_rel = next(sss2.split(temp_idx, temp_labels))
            val_idx = temp_idx[val_rel]
            test_idx = temp_idx[test_rel]
            split_strategy = "group_plus_stratified_fallback"
    else:
        split_strategy = "stratified_sample_fallback_single_group"
        min_count = min(Counter(labels).values())
        if min_count < 3:
            raise ValueError(
                "Each class needs at least 3 samples for stratified train/val/test splitting."
            )
        sss1 = StratifiedShuffleSplit(
            n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
        )
        train_idx, temp_idx = next(sss1.split(idx_all, labels))
        rel_test = test_ratio / (val_ratio + test_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_rel, test_rel = next(sss2.split(temp_idx, labels[temp_idx]))
        val_idx = temp_idx[val_rel]
        test_idx = temp_idx[test_rel]

    return {
        "strategy": split_strategy,
        "train": [records[int(i)] for i in train_idx],
        "val": [records[int(i)] for i in val_idx],
        "test": [records[int(i)] for i in test_idx],
    }


def split_image_directory(
    src_dir: Path,
    dst_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Repair upstream split_data.py: validate images, filter augmented artifacts, and write stratified train/val/test."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    classes = sorted(
        d.name
        for d in src_dir.iterdir()
        if d.is_dir() and not d.name.endswith("_aug") and not d.name.startswith(".")
    )
    if len(classes) < 2:
        raise ValueError(f"Expected at least 2 class folders in {src_dir}.")

    dst_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}

    for cls in classes:
        cls_src = src_dir / cls
        files = sorted(
            f for f in cls_src.iterdir() if f.is_file() and f.suffix.lower() in valid_exts
        )
        if len(files) < 3:
            raise ValueError(f"Class '{cls}' needs at least 3 valid image files.")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(files))
        n_train = max(1, int(round(len(files) * train_ratio)))
        n_val = max(1, int(round(len(files) * val_ratio)))
        if n_train + n_val >= len(files):
            n_train = max(1, len(files) - 2)
            n_val = 1

        split_map = {
            "train": [files[int(i)] for i in perm[:n_train]],
            "val": [files[int(i)] for i in perm[n_train : n_train + n_val]],
            "test": [files[int(i)] for i in perm[n_train + n_val :]],
        }
        counts[cls] = {k: len(v) for k, v in split_map.items()}
        for split_name, split_files in split_map.items():
            out_dir = dst_dir / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for fpath in split_files:
                shutil.copy2(fpath, out_dir / fpath.name)

    class_indices = {cls: i for i, cls in enumerate(classes)}
    with open(dst_dir / "class_indices.json", "w", encoding="utf-8") as f:
        json.dump(class_indices, f, indent=2)

    return {"classes": class_indices, "counts": counts}
