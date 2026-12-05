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

