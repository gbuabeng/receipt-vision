"""Unit tests for the rule-based field extraction (src/extract.py).

These run on plain text, so they need no OpenCV image nor a Tesseract
install — they pin down the extraction behaviour the OCR output feeds into.
"""

from __future__ import annotations

from src.extract import LineItem, Receipt, extract_receipt

CLEAN_RECEIPT = """\
HULL COFFEE HOUSE
Date: 12/07/2026
Americano           2.80
Croissant           2.20
Flat White          3.10
----------------------------------
TOTAL               8.10
Thank you for your visit!
"""


def test_merchant_from_top_line():
    receipt = extract_receipt(CLEAN_RECEIPT)
    assert receipt.merchant == "Hull Coffee House"


def test_merchant_skips_noise_lines():
    text = "www.example.com\n*** RECEIPT ***\nCorner Grocer\nBananas  1.10\n"
    assert extract_receipt(text).merchant == "Corner Grocer"


def test_merchant_none_when_no_candidate():
    assert extract_receipt("123456\n77 88 99\n").merchant is None


def test_date_uk_slash_format():
    assert extract_receipt(CLEAN_RECEIPT).date == "12/07/2026"


def test_date_iso_format():
    assert extract_receipt("Issued 2026-07-12\n").date == "2026-07-12"


def test_date_written_month():
    assert extract_receipt("Visited on 3 Jul 2026\n").date == "3 Jul 2026"


def test_date_none_when_absent():
    assert extract_receipt("No dates here\n").date is None


def test_line_items_names_and_prices():
    receipt = extract_receipt(CLEAN_RECEIPT)
    assert receipt.items == [
        LineItem(name="Americano", price=2.80),
        LineItem(name="Croissant", price=2.20),
        LineItem(name="Flat White", price=3.10),
    ]


def test_items_exclude_total_and_noise_lines():
    receipt = extract_receipt(CLEAN_RECEIPT)
    names = [item.name.lower() for item in receipt.items]
    assert "total" not in names
    assert not any("thank" in name for name in names)


def test_item_price_with_currency_symbol_and_comma_decimal():
    receipt = extract_receipt("Oat Milk   £1,95\n")
    assert receipt.items == [LineItem(name="Oat Milk", price=1.95)]


def test_total_from_keyword_line():
    assert extract_receipt(CLEAN_RECEIPT).total == 8.10


def test_subtotal_and_vat():
    text = (
        "Green Basket\n"
        "Pasta 500G       1.20\n"
        "Subtotal         1.20\n"
        "VAT 20%          0.24\n"
        "TOTAL            1.44\n"
    )
    receipt = extract_receipt(text)
    assert receipt.subtotal == 1.20
    assert receipt.vat == 0.24
    assert receipt.total == 1.44


def test_last_total_wins_when_repeated():
    # e.g. "Total" then "Amount due" further down — later value should win
    text = "Snack  1.00\nTotal  1.00\nAmount due  1.00\n"
    assert extract_receipt(text).total == 1.00


def test_total_consistent_true():
    assert extract_receipt(CLEAN_RECEIPT).total_consistent is True


def test_total_consistent_false_on_mismatch():
    text = "Byte Cafe\nAmericano  2.80\nTOTAL  9.99\n"
    assert extract_receipt(text).total_consistent is False


def test_total_consistency_unknown_without_items_or_total():
    assert extract_receipt("Byte Cafe\nTOTAL 5.00\n").total_consistent is None
    assert extract_receipt("Byte Cafe\nAmericano 2.80\n").total_consistent is None


def test_empty_text_gives_empty_receipt():
    receipt = extract_receipt("")
    assert receipt == Receipt()


def test_to_dict_round_trip():
    d = extract_receipt(CLEAN_RECEIPT).to_dict()
    assert d["merchant"] == "Hull Coffee House"
    assert d["items"][0] == {"name": "Americano", "price": 2.80}
    assert d["total_consistent"] is True
