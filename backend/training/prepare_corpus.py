"""Materialise a train/val/test image tree from the public fingerspelling corpus.

Split strategy — contiguous segments, not random files
-----------------------------------------------------
Rows in the mirror are stored as contiguous per-class blocks that almost certainly
come from a small number of continuous recordings, so consecutive indices are
near-duplicate frames. A random file split therefore puts essentially the same
image on both sides of the boundary — the exact defect documented in
docs/ENGINEERING_AUDIT.md §4.4(d).

We instead cut each class block into three contiguous segments:

    first 60%  -> train
    next  15%  -> val
    last  25%  -> test

That keeps adjacent frames together and makes the held-out set genuinely later in
the recording. It is still a *within-corpus* evaluation: the same signers and
lighting appear on both sides, so the resulting accuracy is an upper bound, not a
claim about unseen signers. The report says so.

Usage:
    python -m training.prepare_corpus --per-class 150 --out data/corpus
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from training.corpus import CLASSES, DATASET, ROWS_API

SPLITS = {"train": (0.00, 0.60), "val": (0.60, 0.75), "test": (0.75, 1.00)}


def _rows(client: httpx.Client, offset: int, length: int) -> list[dict]:
    response = client.get(
        ROWS_API,
        params={
            "dataset": DATASET,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": length,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json().get("rows", [])


def _download(client: httpx.Client, url: str, target: Path) -> bool:
    if target.exists() and target.stat().st_size > 0:
        return True
    try:
        response = client.get(url, timeout=60.0)
        response.raise_for_status()
        target.write_bytes(response.content)
        return True
    except Exception:
        return False


def prepare(out: Path, per_class: int, workers: int = 16) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"dataset": DATASET, "splits": {}, "perClassTarget": per_class}

    with httpx.Client(follow_redirects=True, headers={"User-Agent": "signary-trainer/1.0"}) as client:
        probe = client.get(
            ROWS_API,
            params={"dataset": DATASET, "config": "default", "split": "train", "offset": 0, "length": 1},
            timeout=40.0,
        )
        probe.raise_for_status()
        total = int(probe.json()["num_rows_total"])
        block = total // len(CLASSES)
        print(f"corpus: {total} rows, ~{block} per class")

        jobs: list[tuple[str, str, Path, str]] = []  # split, label, target, url
        for class_index, label in enumerate(CLASSES):
            start = class_index * block
            for split, (lo, hi) in SPLITS.items():
                seg_start = int(start + block * lo)
                seg_end = int(start + block * hi)
                span = max(1, seg_end - seg_start)
                # Take a count proportional to the segment, but at least a few.
                count = per_class if split == "train" else max(6, per_class // 3)
                if split == "val":
                    count = max(4, per_class // 6)
                elif split == "test":
                    count = max(6, per_class // 3)
                stride = max(1, span // count)

                rows: list[dict] = []
                for batch_start in range(seg_start, seg_end, 100):
                    if len(rows) >= span:
                        break
                    try:
                        rows.extend(_rows(client, batch_start, min(100, seg_end - batch_start)))
                    except Exception as exc:
                        print(f"  ! rows {label}/{split} @{batch_start}: {exc}")

                picked = 0
                seen: set[int] = set()
                for index in range(0, len(rows), stride):
                    row = rows[index]
                    if int(row["row"]["label"]) != class_index:
                        continue
                    row_index = int(row["row_idx"])
                    if row_index in seen:
                        continue
                    seen.add(row_index)
                    target_dir = out / split / label
                    target_dir.mkdir(parents=True, exist_ok=True)
                    target = target_dir / f"{label}_{row_index:06d}.jpg"
                    jobs.append((split, label, target, row["row"]["image"]["src"]))
                    picked += 1
                    if picked >= count:
                        break

        print(f"queued {len(jobs)} downloads")

        done = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_download, client, url, target): (split, label)
                for split, label, target, url in jobs
            }
            for future in as_completed(futures):
                done += 1
                if not future.result():
                    failed += 1
                if done % 500 == 0:
                    print(f"  {done}/{len(jobs)} (failed {failed})", flush=True)

    for split in SPLITS:
        counts = {
            label: len(list((out / split / label).glob("*.jpg")))
            for label in CLASSES
            if (out / split / label).is_dir()
        }
        manifest["splits"][split] = {"total": sum(counts.values()), "perClass": counts}
        print(f"{split:<5} {sum(counts.values()):5d} images  min/class {min(counts.values()) if counts else 0}")

    (out / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and split the training corpus")
    parser.add_argument("--per-class", type=int, default=150)
    parser.add_argument("--out", default="data/corpus")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    prepare(Path(args.out), args.per_class, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

