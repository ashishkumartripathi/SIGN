"""Leakage-resistant dataset splitting.

The inherited `split_data.py` had two defects that make its evaluation meaningless:

1. It split **files** at random. Consecutive stills from one recording are almost
   identical, so near-duplicates landed in both train and test and the reported
   accuracy measured memorisation.
2. It never checked for duplicate files, so an image copied into two folders
   appeared on both sides of the split.

This module splits **groups**, not files, and refuses to let a content hash appear
in more than one split.

Group inference
---------------
A group is "one recording session" — the unit that must not straddle splits. Two
sources, in order of preference:

* a ``groups.json`` mapping ``{"filename": "group-id"}`` supplied by the operator,
  which is what a capture tool should emit;
* otherwise a filename heuristic: the leading run of characters before the first
  digit boundary (``B_session3_frame017.jpg`` -> ``B_session3``). This is a
  conservative guess and is reported as such in the manifest.

Usage:
    python -m training.split_dataset --source data/raw --out data/split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from app.dataset.splitting import (
    InsufficientParticipantsError,
    split_participant_dataset,
)

__all__ = [
    "InsufficientParticipantsError",
    "split",
    "split_feature_records",
    "split_participant_dataset",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_group(filename: str) -> str:
    """Best-effort session id from a filename; see the module docstring."""
    stem = Path(filename).stem
    cut = len(stem)
    for index, char in enumerate(stem):
        if char.isdigit():
            cut = index
            break
    group = stem[:cut].rstrip("_-.")
    return group or stem


def collect(source: Path, groups_file: Path | None) -> dict[str, list[tuple[Path, str, str]]]:
    """Return {class: [(path, sha256, group)]} with duplicates removed."""
    mapping: dict[str, str] = {}
    if groups_file and groups_file.exists():
        mapping = json.loads(groups_file.read_text(encoding="utf-8"))

    seen_hashes: dict[str, Path] = {}
    duplicates: list[tuple[Path, Path]] = []
    collected: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)

    for class_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        for image in sorted(class_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            digest = file_hash(image)
            if digest in seen_hashes:
                duplicates.append((image, seen_hashes[digest]))
                continue
            seen_hashes[digest] = image
            group = mapping.get(image.name) or infer_group(image.name)
            collected[class_dir.name].append((image, digest, group))

    if duplicates:
        print(f"  dropped {len(duplicates)} byte-identical duplicate(s)")
    return collected


def split(source: Path, out: Path, *, train: float, val: float, test: float, seed: int) -> dict:
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")

    groups_file = source / "groups.json"
    collected = collect(source, groups_file if groups_file.exists() else None)
    if not collected:
        raise SystemExit(f"no class folders with images found under {source}")

    rng = random.Random(seed)
    assignments: dict[str, str] = {}
    manifest: dict = {
        "seed": seed,
        "ratios": {"train": train, "val": val, "test": test},
        "groupsSource": "groups.json" if groups_file.exists() else "filename heuristic",
        "classes": {},
    }

    for class_name, entries in collected.items():
        by_group: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)
        for entry in entries:
            by_group[entry[2]].append(entry)

        group_names = sorted(by_group)
        rng.shuffle(group_names)
        group_count = len(group_names)

        # Guarantee at least one group in val and test whenever the class has
        # enough groups; tiny classes otherwise collapse into train-only.
        n_test = max(1, round(group_count * test)) if group_count >= 3 else 0
        n_val = max(1, round(group_count * val)) if group_count >= 3 else 0
        if n_test + n_val >= group_count:
            n_test = 1 if group_count >= 3 else 0
            n_val = 1 if group_count >= 4 else 0

        test_groups = set(group_names[:n_test])
        val_groups = set(group_names[n_test : n_test + n_val])

        for group in group_names:
            split_name = "test" if group in test_groups else "val" if group in val_groups else "train"
            for path, _digest, _g in by_group[group]:
                assignments[str(path)] = split_name

        manifest["classes"][class_name] = {
            "images": len(entries),
            "groups": group_count,
            "train": sum(1 for g in group_names if g not in test_groups and g not in val_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        }

    # Materialise the split as directory copies; training code reads directories.
    for split_name in ("train", "val", "test"):
        for class_name in collected:
            (out / split_name / class_name).mkdir(parents=True, exist_ok=True)

    copied = 0
    for class_name, entries in collected.items():
        for path, digest, _group in entries:
            split_name = assignments[str(path)]
            destination = out / split_name / class_name / path.name
            if not destination.exists():
                destination.write_bytes(path.read_bytes())
            copied += 1

    manifest["files"] = {Path(k).name if False else k: v for k, v in assignments.items()}
    manifest["copied"] = copied
    out.mkdir(parents=True, exist_ok=True)
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Assert the invariant the whole exercise exists to protect.
    seen: dict[str, set[str]] = defaultdict(set)
    for class_name, entries in collected.items():
        for _path, digest, _group in entries:
            seen[digest].add(assignments[str(_path)])
    straddling = [d for d, splits in seen.items() if len(splits) > 1]
    assert not straddling, f"{len(straddling)} content hash(es) appear in more than one split"

    print(f"  wrote {copied} files to {out}")
    for split_name, ratio in (("train", train), ("val", val), ("test", test)):
        total = sum(len(list((out / split_name / c).glob("*"))) for c in collected)
        print(f"  {split_name:<5} {total:6d} files ({ratio:.0%} target)")
    return manifest


def split_feature_records(
    records: list[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_by: str = "subject",
) -> dict:
    """Split manifest feature records without leaking participant or session samples.

    When ``group_by="subject"`` (the default for participant-independent evaluation)
    and at least 3 distinct ``subject_id`` values exist, groups strictly by
    ``subject_id`` so multi-session recordings from one participant never cross splits.
    Falls back to ``subject_id::session_id`` when fewer than 3 participants are present.
    """
    from collections import Counter

    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    if len(records) < 6:
        raise ValueError("At least 6 records are required to form train/val/test splits.")

    labels = np.array([r["label"] for r in records])
    subject_groups = np.array([str(r.get("subject_id", "default")) for r in records])
    session_groups = np.array(
        [f"{r.get('subject_id', 'default')}::{r.get('session_id', 's1')}" for r in records]
    )
    if group_by == "subject" and len(set(subject_groups.tolist())) >= 3:
        groups = subject_groups
        group_prefix = "subject_"
    else:
        groups = session_groups
        group_prefix = ""

    if len(set(labels.tolist())) < 2:
        raise ValueError("At least 2 distinct gesture classes are required for training.")

    unique_groups = set(groups.tolist())
    idx_all = np.arange(len(records))

    if len(unique_groups) >= 3:
        split_strategy = f"{group_prefix}group_shuffle_split"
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
            split_strategy = f"{group_prefix}group_plus_stratified_fallback"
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Grouped, duplicate-aware dataset split")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="data/split")
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    split(
        Path(args.source),
        Path(args.out),
        train=args.train,
        val=args.val,
        test=args.test,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

