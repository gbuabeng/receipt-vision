"""Tesseract OCR wrapper tuned for receipts."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytesseract

# On Windows the UB-Mannheim installer doesn't always end up on PATH;
# fall back to its default install location.
if shutil.which("tesseract") is None:
    _default_windows_install = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if _default_windows_install.exists():
        pytesseract.pytesseract.tesseract_cmd = str(_default_windows_install)

# PSM 4: assume a single column of text of variable sizes — a good fit for
# receipts, which are one narrow column with mixed font sizes.
RECEIPT_CONFIG = "--oem 3 --psm 4"


def image_to_text(binary_image: np.ndarray, config: str = RECEIPT_CONFIG) -> str:
    """Run OCR and return cleaned text."""
    raw = pytesseract.image_to_string(binary_image, config=config)
    lines = [line.rstrip() for line in raw.splitlines()]
    # collapse runs of blank lines
    cleaned: list[str] = []
    for line in lines:
        if line or (cleaned and cleaned[-1]):
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def image_to_data(binary_image: np.ndarray, config: str = RECEIPT_CONFIG):
    """Word-level OCR results with confidences and bounding boxes.

    Useful for the roadmap layout-model work and for debugging low-confidence
    regions.
    """
    return pytesseract.image_to_data(
        binary_image, config=config, output_type=pytesseract.Output.DICT
    )
