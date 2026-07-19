"""Field-level evaluation of the full pipeline against ground-truth labels.

Metrics:
- merchant / date / total accuracy (exact or tolerant match)
- line-item F1 (an item counts as matched if name fuzzy-matches and price
  agrees within 1p)

Usage:
    python -m src.evaluate --images data/samples --labels data/samples/labels.json
"""

from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path

import cv2

from .extract import Receipt, extract_receipt
from .ocr import image_to_text
from .preprocess import preprocess


def _similar(a: str, b: str, threshold: float = 0.75) -> bool:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold


def _item_f1(predicted: Receipt, gold_items: list[dict]) -> tuple[int, int, int]:
    """Return (true_positives, n_predicted, n_gold)."""
    matched_gold: set[int] = set()
    tp = 0
    for item in predicted.items:
        for j, gold in enumerate(gold_items):
            if j in matched_gold:
                continue
            if _similar(item.name, gold["name"]) and abs(item.price - gold["price"]) <= 0.01:
                tp += 1
                matched_gold.add(j)
                break
    return tp, len(predicted.items), len(gold_items)


def run_pipeline(image_path: Path) -> Receipt:
    image = cv2.imread(str(image_path))
    stages = preprocess(image)
    text = image_to_text(stages["binary"])
    return extract_receipt(text)


def evaluate(images_dir: str, labels_path: str) -> dict:
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))

    merchant_ok = date_ok = total_ok = 0
    tp = pred_n = gold_n = 0

    for name, gold in labels.items():
        receipt = run_pipeline(Path(images_dir) / name)

        if receipt.merchant and _similar(receipt.merchant, gold["merchant"]):
            merchant_ok += 1
        if receipt.date and receipt.date == gold["date"]:
            date_ok += 1
        if receipt.total is not None and abs(receipt.total - gold["total"]) <= 0.01:
            total_ok += 1

        t, p, g = _item_f1(receipt, gold["items"])
        tp, pred_n, gold_n = tp + t, pred_n + p, gold_n + g

    n = len(labels)
    precision = tp / pred_n if pred_n else 0.0
    recall = tp / gold_n if gold_n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "receipts": n,
        "merchant_accuracy": round(merchant_ok / n, 3),
        "date_accuracy": round(date_ok / n, 3),
        "total_accuracy": round(total_ok / n, 3),
        "item_precision": round(precision, 3),
        "item_recall": round(recall, 3),
        "item_f1": round(f1, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="data/samples")
    parser.add_argument("--labels", default="data/samples/labels.json")
    args = parser.parse_args()

    print(json.dumps(evaluate(args.images, args.labels), indent=2))


if __name__ == "__main__":
    main()
