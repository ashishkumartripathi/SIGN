"""External corpus acquisition for evaluation.

The inherited artefact records no dataset, no split and no metrics, so the only way
to say anything truthful about its accuracy is to measure it on data that was not
used to build it. This module fetches a public fingerspelling corpus and caches it
on disk so an evaluation is reproducible without re-downloading.

Provenance caveat, repeated in the report: the corpus is a public mirror whose
relationship to the original training split is unknown. Numbers from it are
therefore reported as *external-corpus accuracy*, not as a clean estimate of
generalisation on unseen signers. See docs/AI_MODEL_CARD.md.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

DATASET = "Marxulia/asl_sign_languages_alphabets_v03"
ROWS_API = "https://datasets-server.huggingface.co/rows"
CLASSES = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(slots=True)
class Sample:
    label: str
    path: Path
    index: int


def _rows(config: str, split: str, offset: int, length: int, timeout: float = 40.0) -> dict:
    response = httpx.get(
        ROWS_API,
        params={
            "dataset": DATASET,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        },
        timeout=timeout,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.json()


def dataset_shape() -> tuple[int, int]:
    """Return (total_rows, rows_per_class) for the mirrored corpus."""
    payload = _rows("default", "train", 0, 1)
    total = int(payload["num_rows_total"])
    return total, max(1, total // len(CLASSES))


def fetch_corpus(cache_dir: Path, per_class: int = 10, verbose: bool = True) -> list[Sample]:
    """Download ``per_class`` images for each letter, spread across its block.

    The mirror stores each class as a contiguous block, so taking the first N rows
    of a block would sample near-consecutive frames of one recording. Offsets are
    spread across the block instead.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    total, per_block = dataset_shape()
    samples: list[Sample] = []

    for class_index, label in enumerate(CLASSES):
        block_start = class_index * per_block
        block_end = min(total, block_start + per_block)
        span = max(1, block_end - block_start)
        wanted = per_class
        chunk = max(1, wanted // 2)
        offsets = [
            block_start + max(1, span // 10),
            block_start + max(1, span // 2),
        ]

        collected = 0
        for offset in offsets:
            if collected >= wanted:
                break
            length = min(chunk, wanted - collected)
            if offset + length > block_end:
                offset = max(block_start, block_end - length)
            try:
                payload = _rows("default", "train", offset, length)
            except Exception as exc:  # network hiccup: skip this offset
                if verbose:
                    print(f"  ! {label} offset {offset}: {exc}")
                continue

            for row in payload.get("rows", []):
                row_label = int(row["row"]["label"])
                if row_label != class_index:
                    continue
                target = cache_dir / f"{label}_{row['row_idx']:06d}.jpg"
                if not target.exists():
                    url = row["row"]["image"]["src"]
                    try:
                        image = httpx.get(url, timeout=60.0, follow_redirects=True)
                        image.raise_for_status()
                        target.write_bytes(image.content)
                    except Exception as exc:
                        if verbose:
                            print(f"  ! {label} download {exc}")
                        continue
                    time.sleep(0.02)
                samples.append(Sample(label=label, path=target, index=int(row["row_idx"])))
                collected += 1
                if collected >= wanted:
                    break

        if verbose:
            print(f"  {label}: {collected}/{wanted}")

    if verbose:
        print(f"corpus: {len(samples)} images from {DATASET}")
    return samples


def write_manifest(samples: list[Sample], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": DATASET,
        "classes": list(CLASSES),
        "count": len(samples),
        "samples": [
            {"label": s.label, "file": s.path.name, "rowIndex": s.index} for s in samples
        ],
    }
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
