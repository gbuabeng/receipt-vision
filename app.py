"""ReceiptVision — Streamlit demo.

Upload a receipt photo, watch each pipeline stage, get structured JSON.
Run with:  streamlit run app.py
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.extract import extract_receipt
from src.ocr import image_to_text
from src.preprocess import preprocess

st.set_page_config(page_title="ReceiptVision", page_icon="🧾", layout="wide")

st.title("🧾 ReceiptVision")
st.caption("OCR + information extraction: from a receipt photo to structured JSON.")

uploaded = st.file_uploader("Upload a receipt image", type=["png", "jpg", "jpeg"])

if uploaded is None:
    st.info(
        "No image yet — generate synthetic test receipts with "
        "`python scripts/make_sample_receipts.py --n 5` and upload one from "
        "`data/samples/`."
    )
    st.stop()

# decode upload → OpenCV image
file_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

with st.spinner("Running pipeline…"):
    stages = preprocess(image)
    text = image_to_text(stages["binary"])
    receipt = extract_receipt(text)

# ----------------------------------------------------------- pipeline stages
st.subheader("Pipeline stages")
stage_keys = ["grayscale", "denoised", "warped", "deskewed", "binary"]
cols = st.columns(len(stage_keys))
for col, key in zip(cols, stage_keys):
    with col:
        st.image(stages[key], caption=key, use_container_width=True)

notes = []
if stages["perspective_applied"]:
    notes.append("Perspective correction applied (document corners detected).")
if stages["skew_angle"]:
    notes.append(f"Deskew correction applied: {stages['skew_angle']:.1f}°.")
if notes:
    st.caption(" ".join(notes))

# ------------------------------------------------------------------- results
left, right = st.columns(2)

with left:
    st.subheader("Raw OCR text")
    st.code(text or "(no text detected)", language=None)

with right:
    st.subheader("Extracted fields")
    st.json(receipt.to_dict())

    if receipt.total_consistent is True:
        st.success("✅ Line items sum to the stated total.")
    elif receipt.total_consistent is False:
        st.warning("⚠️ Line items do not sum to the stated total — "
                   "likely an OCR miss on one item.")
