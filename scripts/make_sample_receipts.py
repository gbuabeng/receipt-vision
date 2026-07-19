"""Generate synthetic receipt images + ground-truth labels.

Creates realistic receipt photos (noise, slight rotation, uneven brightness)
so the OCR pipeline can be developed and *measured* before any real data is
collected. Ground truth is written to labels.json for src/evaluate.py.

Usage:
    python scripts/make_sample_receipts.py --n 5 --out data/samples
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

MERCHANTS = ["Corner Grocer", "Hull Coffee House", "Campus Books", "Green Basket",
             "The Sandwich Stop", "Byte Cafe"]
PRODUCTS = ["Americano", "Flat White", "Croissant", "Notebook A5", "Ballpoint Pen",
            "Bananas", "Oat Milk", "Sourdough Loaf", "Cheddar 400G", "Tomato Soup",
            "Sparkling Water", "Chocolate Bar", "Pasta 500G", "Olive Oil"]


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_receipt(rng: random.Random) -> tuple[Image.Image, dict]:
    merchant = rng.choice(MERCHANTS)
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2024, 2026)
    date = f"{day:02d}/{month:02d}/{year}"
    items = [(name, round(rng.uniform(0.8, 12.5), 2))
             for name in rng.sample(PRODUCTS, rng.randint(3, 7))]
    total = round(sum(price for _, price in items), 2)

    width, line_height, pad = 400, 28, 20
    height = pad * 2 + line_height * (len(items) + 8)
    img = Image.new("L", (width, height), color=245)
    draw = ImageDraw.Draw(img)
    font, big = _font(18), _font(22)

    y = pad
    draw.text((width // 2 - len(merchant) * 6, y), merchant.upper(), font=big, fill=20)
    y += int(line_height * 1.5)
    draw.text((pad, y), f"Date: {date}", font=font, fill=30)
    y += int(line_height * 1.3)

    for name, price in items:
        draw.text((pad, y), name, font=font, fill=30)
        draw.text((width - pad - 70, y), f"{price:.2f}", font=font, fill=30)
        y += line_height

    y += line_height // 2
    draw.text((pad, y), "-" * 34, font=font, fill=60)
    y += line_height
    draw.text((pad, y), "TOTAL", font=big, fill=10)
    draw.text((width - pad - 80, y), f"{total:.2f}", font=big, fill=10)
    y += int(line_height * 1.4)
    draw.text((pad, y), "Thank you for your visit!", font=font, fill=80)

    # --- degrade like a phone photo -------------------------------------
    img = img.rotate(rng.uniform(-3.5, 3.5), expand=True,
                     fillcolor=235, resample=Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    # uneven brightness gradient
    gradient = np.linspace(rng.uniform(-15, 0), rng.uniform(0, 15), arr.shape[1])
    arr = np.clip(arr + gradient[None, :], 0, 255)
    # gaussian noise
    arr = np.clip(arr + np.random.default_rng().normal(0, 4, arr.shape), 0, 255)
    img = Image.fromarray(arr.astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=0.4))

    label = {
        "merchant": merchant,
        "date": date,
        "items": [{"name": name, "price": price} for name, price in items],
        "total": total,
    }
    return img, label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--out", default="data/samples")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    labels: dict[str, dict] = {}
    for i in range(args.n):
        img, label = make_receipt(rng)
        name = f"receipt_{i:03d}.png"
        img.save(out / name)
        labels[name] = label
        print(f"wrote {out / name}")

    (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"wrote {out / 'labels.json'} ({args.n} receipts)")


if __name__ == "__main__":
    main()
