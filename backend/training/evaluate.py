"""Measure the shipped recogniser. Nothing here is estimated or assumed.

Four experiments, each answering one question:

``product``
    The pipeline as deployed: detect -> crop to hand -> classify -> reject.
    "How accurate is the product on images it has never seen?"

``legacy_full_frame``
    The inherited preprocessing: resize the whole photograph to 64x64 and take the
    argmax. "What did the original implementation actually score?" This isolates
    the framing defect described in docs/ENGINEERING_AUDIT.md §5.1.

``product_wide`` / ``legacy_wide``
    The same two pipelines on a synthesised 1280x720 frame in which the source
    image occupies roughly a third of the height — the composition a webcam
    actually produces. This is the condition the product ships into.

Plus two non-accuracy measurements:

``false_accept``
    Real photographs containing no hand. The pipeline must not name a letter.

``latency``
    Percentiles from the product path, measured end to end per image.

Usage (from the ``backend`` directory):

    python -m training.evaluate --per-class 12 --out ../docs/eval
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import load_settings
from app.model_registry import ModelRegistry
from app.vision.cnn import CnnClassifier
from app.vision.hand_detector import HandDetector
from app.vision.pipeline import RecognitionEngine
from app.vision.rejection import merge_aliases
from training.corpus import CLASSES, DATASET, Sample, fetch_corpus, write_manifest

LABELS = list(CLASSES)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def load_rgb(path: Path) -> np.ndarray | None:
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def compose_wide_frame(rgb: np.ndarray, size: tuple[int, int] = (1280, 720), scale: float = 0.34) -> np.ndarray:
    """Paste a square-ish hand crop into a plausible webcam frame.

    The background is a soft vertical gradient with mild noise rather than flat
    grey: a perfectly uniform background is *easier* than reality and would
    understate the difference between the two framings.
    """
    width, height = size
    rng = np.random.default_rng(abs(hash(rgb.shape)) % (2**32))
    top = np.array([196, 189, 178], dtype=np.float32)
    bottom = np.array([142, 136, 128], dtype=np.float32)
    ramp = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    canvas = (top[None, None, :] * (1 - ramp[:, :, None]) + bottom[None, None, :] * ramp[:, :, None])
    canvas = np.repeat(canvas, width, axis=1)
    canvas += rng.normal(0, 3.0, canvas.shape)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    source = Image.fromarray(rgb, mode="RGB")
    target_h = int(height * scale)
    target_w = int(source.width * target_h / source.height)
    resized = source.resize((target_w, target_h), Image.Resampling.LANCZOS)

    offset_x = int(width * 0.5 - target_w * 0.5) + int(rng.integers(-60, 60))
    offset_y = int(height * 0.46 - target_h * 0.5) + int(rng.integers(-40, 40))
    offset_x = max(0, min(width - target_w, offset_x))
    offset_y = max(0, min(height - target_h, offset_y))

    patch = np.asarray(resized, dtype=np.uint8)
    canvas[offset_y : offset_y + target_h, offset_x : offset_x + target_w] = patch
    return canvas


def legacy_predict(classifier: CnnClassifier, rgb: np.ndarray) -> str:
    """Reproduce the inherited behaviour: whole frame -> 64x64 -> argmax."""
    probs = classifier.predict_proba(rgb)
    candidates = merge_aliases(probs)
    return candidates[0].gesture.label


def compute_metrics(records: list[dict]) -> dict:
    """Accuracy, macro/weighted P/R/F1, per-class table and confusion matrix."""
    total = len(records)
    answered = [r for r in records if r["pred"] is not None]
    correct = sum(1 for r in answered if r["pred"] == r["truth"])

    per_class: dict[str, dict] = {}
    for label in LABELS:
        tp = sum(1 for r in answered if r["pred"] == label and r["truth"] == label)
        fp = sum(1 for r in answered if r["pred"] == label and r["truth"] != label)
        fn = sum(1 for r in records if r["truth"] == label and r["pred"] != label)
        support = sum(1 for r in records if r["truth"] == label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    index = {label: i for i, label in enumerate(LABELS)}
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    for record in answered:
        matrix[index[record["truth"]]][index[record["pred"]]] += 1

    macro_p = statistics.fmean(v["precision"] for v in per_class.values())
    macro_r = statistics.fmean(v["recall"] for v in per_class.values())
    macro_f1 = statistics.fmean(v["f1"] for v in per_class.values())

    return {
        "sampleCount": total,
        "answered": len(answered),
        "coverage": round(len(answered) / total, 4) if total else 0.0,
        "correct": correct,
        "top1Accuracy": round(correct / total, 4) if total else 0.0,
        "top1AccuracyWhenAnswered": round(correct / len(answered), 4) if answered else 0.0,
        "macroPrecision": round(macro_p, 4),
        "macroRecall": round(macro_r, 4),
        "macroF1": round(macro_f1, 4),
        "perClass": per_class,
        "confusionMatrix": {"labels": LABELS, "matrix": matrix},
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(np.floor(position))
    upper = int(np.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------
def run_recognition(engine: RecognitionEngine, samples: list[Sample], *, wide: bool) -> list[dict]:
    records = []
    for index, sample in enumerate(samples, start=1):
        rgb = load_rgb(sample.path)
        if rgb is None:
            continue
        frame = compose_wide_frame(rgb) if wide else rgb
        try:
            result = engine.recognize(frame, source="image")
        except Exception as exc:  # a single bad frame must not abort the run
            records.append({"truth": sample.label, "pred": None, "status": "error", "error": str(exc)})
            continue
        decision = result.decision
        pred = decision.gesture.label if decision.status == "recognized" and decision.gesture else None
        records.append(
            {
                "truth": sample.label,
                "pred": pred,
                "status": decision.status,
                "reason": decision.reason,
                "confidence": round(decision.confidence, 4),
                "timingTotalMs": round(result.timings_ms["total"], 2),
                "detectMs": round(result.timings_ms["detect"], 2),
                "classifyMs": round(result.timings_ms["classify"], 2),
            }
        )
        if index % 40 == 0:
            print(f"    {index}/{len(samples)}", flush=True)
    return records


def run_legacy(classifier: CnnClassifier, samples: list[Sample], *, wide: bool) -> list[dict]:
    records = []
    for sample in samples:
        rgb = load_rgb(sample.path)
        if rgb is None:
            continue
        frame = compose_wide_frame(rgb) if wide else rgb
        try:
            pred = legacy_predict(classifier, frame)
        except Exception:
            pred = None
        records.append({"truth": sample.label, "pred": pred, "status": "recognized"})
    return records


def false_accept_test(engine: RecognitionEngine, count: int = 40) -> dict:
    """Feed real photographs that contain no hand. Any named letter is a defect."""
    import httpx

    cache = Path(".cache/no_hand")
    cache.mkdir(parents=True, exist_ok=True)
    claimed = []
    considered = 0

    for index in range(count):
        target = cache / f"picsum_{index:03d}.jpg"
        if not target.exists():
            try:
                response = httpx.get(
                    f"https://picsum.photos/seed/signary{index}/1280/720",
                    timeout=40.0,
                    follow_redirects=True,
                )
                response.raise_for_status()
                target.write_bytes(response.content)
            except Exception:
                continue
        rgb = load_rgb(target)
        if rgb is None:
            continue
        considered += 1
        result = engine.recognize(rgb, source="image")
        if result.decision.status == "recognized" and result.decision.gesture is not None:
            claimed.append(
                {
                    "file": target.name,
                    "label": result.decision.gesture.label,
                    "confidence": round(result.decision.confidence, 4),
                }
            )

    return {
        "considered": considered,
        "claimedRecognitions": len(claimed),
        "falseAcceptRate": round(len(claimed) / considered, 4) if considered else 0.0,
        "examples": claimed[:10],
        "note": (
            "Photographs from picsum.photos (Unsplash). None are hand sign images, though a "
            "street scene may contain a distant hand. Any 'recognized' result here is a "
            "false acceptance caused by the detector finding a hand-like region."
        ),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the shipped recognition pipeline")
    parser.add_argument("--per-class", type=int, default=12, help="images per letter")
    parser.add_argument("--out", default="../docs/eval", help="output directory")
    parser.add_argument("--no-hand-samples", type=int, default=40)
    parser.add_argument("--skip-wide", action="store_true")
    parser.add_argument("--skip-false-accept", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(".cache/asl_corpus")

    settings = load_settings()
    registry = ModelRegistry(settings.model_dir).load()
    entry = registry.active()
    classifier = CnnClassifier(
        model_path=entry.keras_path,
        labels=entry.labels,
        prefer_tflite=settings.prefer_tflite,
        tflite_path=entry.tflite_path,
        backend=settings.inference_backend,
    )
    detector = HandDetector(
        model_path=settings.hand_model_path,
        detection_confidence=settings.hand_detection_confidence,
        tracking_confidence=settings.hand_tracking_confidence,
        max_hands=settings.max_hands,
    )
    engine = RecognitionEngine(settings=settings, model=entry, detector=detector, classifier=classifier)
    print(f"model        : {entry.id} v{entry.version}")
    print(f"backend      : {classifier.mode}")
    print(f"policy       : conf>={settings.confidence_threshold} margin>={settings.margin_threshold}")

    print("\n[1/5] acquiring corpus")
    samples = fetch_corpus(cache, per_class=args.per_class)
    if not samples:
        print("no samples acquired; aborting")
        return 1
    write_manifest(samples, out_dir / "corpus_manifest.json")

    report: dict = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"id": entry.id, "version": entry.version, "backend": classifier.mode},
        "policy": {
            "confidenceThreshold": settings.confidence_threshold,
            "marginThreshold": settings.margin_threshold,
            "cropPadding": settings.crop_padding,
            "handDetectionConfidence": settings.hand_detection_confidence,
            "backend": classifier.mode,
        },
        "corpus": {
            "dataset": DATASET,
            "classes": LABELS,
            "sampleCount": len(samples),
            "perClass": args.per_class,
            "provenanceCaveat": (
                "Public mirror of a 26-class fingerspelling corpus. Its relationship to the "
                "original artefact's training split is unknown, so these numbers are reported "
                "as external-corpus accuracy, not as a guarantee on unseen signers."
            ),
        },
    }

    print("\n[2/5] product pipeline")
    product_records = run_recognition(engine, samples, wide=False)
    report["product"] = compute_metrics(product_records)

    statuses = defaultdict(int)
    for record in product_records:
        statuses[record["status"]] += 1
    report["product"]["statusBreakdown"] = dict(statuses)
    report["product"]["rejectionReasons"] = dict(
        defaultdict(int, {r["reason"]: 0 for r in product_records if r.get("reason")})
    )
    for record in product_records:
        if record.get("reason"):
            report["product"]["rejectionReasons"][record["reason"]] += 1

    latencies = [r["timingTotalMs"] for r in product_records if "timingTotalMs" in r]
    detect = [r["detectMs"] for r in product_records if "detectMs" in r]
    classify = [r["classifyMs"] for r in product_records if "classifyMs" in r]
    report["latencyMs"] = {
        "samples": len(latencies),
        "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        "p50": round(percentile(latencies, 0.5), 2),
        "p95": round(percentile(latencies, 0.95), 2),
        "detectP50": round(percentile(detect, 0.5), 2),
        "classifyP50": round(percentile(classify, 0.5), 2),
    }

    print("\n[3/5] legacy full-frame preprocessing")
    legacy_records = run_legacy(classifier, samples, wide=False)
    report["legacyFullFrame"] = compute_metrics(legacy_records)

    if not args.skip_wide:
        print("\n[4/5] wide-frame (webcam composition) comparison")
        wide_product = run_recognition(engine, samples, wide=True)
        report["productWideFrame"] = compute_metrics(wide_product)
        wide_legacy = run_legacy(classifier, samples, wide=True)
        report["legacyWideFrame"] = compute_metrics(wide_legacy)
        report["framingComparison"] = {
            "product": report["productWideFrame"]["top1Accuracy"],
            "legacy": report["legacyWideFrame"]["top1Accuracy"],
            "delta": round(
                report["productWideFrame"]["top1Accuracy"] - report["legacyWideFrame"]["top1Accuracy"], 4
            ),
        }
    else:
        print("\n[4/5] wide-frame comparison skipped")

    if not args.skip_false_accept:
        print("\n[5/5] false-acceptance on hand-free photographs")
        report["falseAcceptance"] = false_accept_test(engine, count=args.no_hand_samples)
    else:
        print("\n[5/5] false-acceptance skipped")

    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 66)
    print(f"product      top-1 {report['product']['top1Accuracy']*100:6.2f}%  "
          f"(answered {report['product']['coverage']*100:.1f}%, "
          f"macro-F1 {report['product']['macroF1']*100:.2f}%)")
    print(f"legacy       top-1 {report['legacyFullFrame']['top1Accuracy']*100:6.2f}%")
    if "productWideFrame" in report:
        print(f"product wide top-1 {report['productWideFrame']['top1Accuracy']*100:6.2f}%")
        print(f"legacy  wide top-1 {report['legacyWideFrame']['top1Accuracy']*100:6.2f}%")
    print(f"latency      p50 {report['latencyMs']['p50']} ms · p95 {report['latencyMs']['p95']} ms")
    if "falseAcceptance" in report:
        fa = report["falseAcceptance"]
        print(f"false accept {fa['claimedRecognitions']}/{fa['considered']} "
              f"({fa['falseAcceptRate']*100:.1f}%)")
    print("=" * 66)
    print(f"report written to {out_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
