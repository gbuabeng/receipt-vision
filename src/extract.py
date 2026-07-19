"""Extract structured fields from raw receipt OCR text.

Rule-based baseline: transparent and debuggable. The README roadmap replaces
this with a fine-tuned layout model (LayoutLMv3 / Donut) benchmarked against it.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

MONEY = r"[£$€]?\s*(\d{1,5}[.,]\d{2})"

DATE_PATTERNS = [
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})\b",          # 12/07/2026, 12-07-26
    r"\b(\d{4}-\d{2}-\d{2})\b",                            # 2026-07-12
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
]

TOTAL_KEYWORDS = ("total", "amount due", "balance due", "to pay")
SUBTOTAL_KEYWORDS = ("subtotal", "sub-total", "sub total")
VAT_KEYWORDS = ("vat", "tax")
NOISE_LINE = re.compile(
    r"(thank|welcome|receipt|cash|change|card|visa|mastercard|approved|"
    r"customer|copy|www\.|http|tel[:.]|vat\s*(no|reg))",
    re.IGNORECASE,
)


@dataclass
class LineItem:
    name: str
    price: float


@dataclass
class Receipt:
    merchant: str | None = None
    date: str | None = None
    items: list[LineItem] = field(default_factory=list)
    subtotal: float | None = None
    vat: float | None = None
    total: float | None = None
    total_consistent: bool | None = None  # does sum(items) ≈ total?

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_money(text: str) -> float | None:
    match = re.search(MONEY, text)
    return float(match.group(1).replace(",", ".")) if match else None


def _extract_merchant(lines: list[str]) -> str | None:
    """Heuristic: first non-noise, mostly-alphabetic line near the top."""
    for line in lines[:5]:
        stripped = line.strip()
        if len(stripped) < 3 or NOISE_LINE.search(stripped):
            continue
        letters = sum(c.isalpha() for c in stripped)
        if letters >= max(3, len(stripped) * 0.5):
            return stripped.title()
    return None


def _extract_date(text: str) -> str | None:
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _keyword_amount(lines: list[str], keywords: tuple[str, ...]) -> float | None:
    """Last money value on a line containing one of the keywords."""
    value = None
    for line in lines:
        lowered = line.lower()
        if any(k in lowered for k in keywords):
            amount = _parse_money(line)
            if amount is not None:
                value = amount
    return value


def _extract_items(lines: list[str]) -> list[LineItem]:
    """Lines that look like `<name> ... <price>` and aren't totals/noise."""
    items: list[LineItem] = []
    for line in lines:
        lowered = line.lower()
        if any(k in lowered for k in TOTAL_KEYWORDS + SUBTOTAL_KEYWORDS + VAT_KEYWORDS):
            continue
        if NOISE_LINE.search(line):
            continue
        match = re.search(rf"^(.{{3,40}}?)\s+{MONEY}\s*$", line.strip())
        if match:
            name = re.sub(r"\s{2,}|[.·]{2,}", " ", match.group(1)).strip(" -.")
            if name and any(c.isalpha() for c in name):
                items.append(LineItem(name=name.title(),
                                      price=float(match.group(2).replace(",", "."))))
    return items


def extract_receipt(text: str) -> Receipt:
    lines = [line for line in text.splitlines() if line.strip()]

    receipt = Receipt(
        merchant=_extract_merchant(lines),
        date=_extract_date(text),
        items=_extract_items(lines),
        subtotal=_keyword_amount(lines, SUBTOTAL_KEYWORDS),
        vat=_keyword_amount(lines, VAT_KEYWORDS),
        total=_keyword_amount(lines, TOTAL_KEYWORDS),
    )

    # sanity check: do the line items add up to the stated total?
    if receipt.total is not None and receipt.items:
        items_sum = round(sum(i.price for i in receipt.items), 2)
        receipt.total_consistent = abs(items_sum - receipt.total) <= 0.05
    return receipt
