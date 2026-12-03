# 🧾 ReceiptVision — OCR + Information Extraction Pipeline

A computer vision pipeline that turns photos of receipts into **structured data**:
merchant, date, line items, and totals — as JSON. Combines classical CV
preprocessing (OpenCV), OCR (Tesseract), and rule-based information extraction,
with a Streamlit demo UI and a proper evaluation harness.

![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why this project?

Document understanding is one of the most commercially used areas of computer
vision (expense apps, accounting automation, insurance claims). Raw OCR on a
phone photo is unusable — the value is in the **pipeline**:

```
photo → denoise → perspective correction → upscale → deskew → adaptive threshold
                                                                      ↓
        {merchant, date, items[], total} ← regex + heuristic parsing ← OCR
```

## Features

- 📷 **Preprocessing** — grayscale, denoising, perspective correction (4-point
  document detection + warp for angled photos), upscaling for low-resolution
  images, automatic deskew (minAreaRect on text pixels), adaptive
  thresholding; each step visualised in the UI
- 🔤 **OCR** — Tesseract with tuned page-segmentation mode for receipts
- 🧠 **Extraction** — merchant, date (multiple UK/ISO formats), line items with
  prices, subtotal/VAT/total, with a total-consistency sanity check
- 📊 **Evaluation** — field-level accuracy against a labelled ground-truth set
- 🧪 **Synthetic data generator** — creates realistic receipt images (with noise
  and rotation) so the pipeline is testable with zero data collection
- ✅ **Unit tests** — pytest suite covering extraction rules, preprocessing
  stages, and perspective correction (no Tesseract needed to run them)
- 🖥️ Streamlit demo: upload a photo, watch each pipeline stage, get JSON out

## Quickstart

```bash
git clone https://github.com/gbuabeng/receipt-vision
cd receipt-vision
python -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt
# Tesseract binary is also required:
#   Ubuntu:  sudo apt install tesseract-ocr
#   macOS:   brew install tesseract
#   Windows: https://github.com/UB-Mannheim/tesseract/wiki

# generate synthetic test receipts (images + ground-truth labels)
python scripts/make_sample_receipts.py --n 5

streamlit run app.py
```

## Tests

```bash
pytest
```

The unit tests exercise the extraction rules and OpenCV preprocessing with
synthetic inputs, so they run without a Tesseract install.

## Evaluation

```bash
python -m src.evaluate --images data/samples --labels data/samples/labels.json
```

Reports per-field accuracy (merchant / date / total) and line-item F1 across
the labelled set. Measured output on 25 synthetic receipts (seed 42):

| Field       | Score |
|-------------|-------|
| Merchant    | 1.00  |
| Date        | 0.76  |
| Total       | 0.84  |
| Items (F1)  | 0.83  |

*(Regenerate your own numbers — they depend on the noise settings you choose.)*

## Project structure

```
├── app.py                        # Streamlit demo
├── src/
│   ├── preprocess.py             # OpenCV: perspective, deskew, denoise, threshold
│   ├── ocr.py                    # Tesseract wrapper
│   ├── extract.py                # fields from raw OCR text
│   └── evaluate.py               # field accuracy / item F1
├── scripts/
│   └── make_sample_receipts.py   # synthetic receipt image generator
├── tests/                        # pytest suite (extraction + preprocessing)
└── requirements.txt
```

## Architecture

### Component view

```mermaid
flowchart LR
    IN[Receipt photo<br/>PNG · JPG] --> PRE

    subgraph PRE["Preprocessing — src/preprocess.py (OpenCV)"]
        G[Grayscale] --> D[Non-local means denoise]
        D --> W[Perspective correction<br/>Canny → contour → 4-point warp]
        W --> UP[Upscale to ~1200px<br/>max 3×]
        UP --> DS[Deskew<br/>minAreaRect, ±15° cap]
        DS --> B[Adaptive Gaussian threshold]
    end

    B --> OCR

    subgraph OCR["OCR — src/ocr.py"]
        T[Tesseract<br/>OEM 3 · PSM 4 single column]
    end

    OCR --> EXT

    subgraph EXT["Extraction — src/extract.py"]
        MER[Merchant heuristic]
        DT[Date regex<br/>UK · ISO · month names]
        IT[Line-item parser]
        TOT[Subtotal · VAT · Total]
        CHK{Items sum ≈ total?}
    end

    EXT --> J[(Structured JSON)]
    J --> UI[Streamlit demo<br/>stage-by-stage view]
    J --> EV[Evaluation — src/evaluate.py<br/>field accuracy · item F1]
    SYN[scripts/make_sample_receipts.py<br/>synthetic images + labels] --> EV
```

### Request flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant PP as preprocess()
    participant OCR as Tesseract
    participant EX as extract_receipt()

    User->>UI: Upload receipt photo
    UI->>PP: image (BGR)
    PP-->>UI: stages{grayscale, denoised, warped, deskewed, binary}
    UI->>OCR: binary image
    OCR-->>UI: cleaned text
    UI->>EX: text
    EX-->>UI: Receipt{merchant, date, items, subtotal, vat, total, total_consistent}
    UI-->>User: Pipeline images, raw OCR, JSON, consistency check
```

### Architecture decisions

| Concern | Decision | Rationale |
|---|---|---|
| Explainability | Every preprocessing stage returned and shown in the UI | Failures can be traced to the exact stage that caused them |
| Data quality | Total-consistency check on extracted items | Flags likely OCR misses instead of silently returning wrong data |
| Data scarcity | Synthetic generator with perfect ground truth | Measurable from day one with no data collection or privacy risk |
| Baseline first | Rule-based extraction before ML layout models | Transparent benchmark that any LayoutLMv3/Donut model must beat |
| Portability | Tesseract path auto-detected, Windows fallback | Runs on Linux, macOS and Windows without config |
| Testability | Pure functions per stage; pytest runs without Tesseract | Fast CI with no system dependencies |

### Path to production

The current build is a single-image demo. The target architecture for an expense-automation service:

```mermaid
flowchart LR
    App[Mobile / web app] --> API[Upload API]
    API --> Store[(Object storage<br/>encrypted images)]
    API --> Q[[Job queue]]
    Q --> W[CV + OCR workers<br/>autoscaled]
    W --> M{Confidence high?}
    M -- yes --> DB[(Expenses DB)]
    M -- no --> H[Human review queue]
    H --> DB
    H -. corrected labels .-> TR[Retraining set<br/>LayoutLMv3 / Donut]
    DB --> ERP[Accounting / ERP integration]
```

| Prototype | Production |
|---|---|
| Synchronous, one image at a time | Queue-based workers that scale with volume |
| Rule-based extraction | Fine-tuned layout model with the rules as fallback |
| Consistency check shown to user | Low-confidence receipts routed to human review |
| Synthetic evaluation set | Real labelled data growing from review corrections |
| Local files | Encrypted storage with retention policy (receipts hold personal data) |

## Design decisions & trade-offs

- **Deskew via `cv2.minAreaRect`** over Hough lines: simpler and robust for
  receipts, which are text-dense with a dominant orientation.
- **Adaptive (not global) thresholding** handles the uneven lighting typical
  of phone photos.
- **Rule-based extraction** rather than an ML layout model as the baseline:
  transparent, debuggable, and a fair benchmark. The roadmap upgrades this.
- **Synthetic data first**: lets me iterate and *measure* before collecting
  real photos, and gives perfect ground truth for free.

## Roadmap

- [x] Perspective correction for angled photos (4-point document detection)
- [ ] Collect and label 200+ real receipt photos (my own + volunteers)
- [ ] Replace rule-based extraction with LayoutLMv3 / Donut fine-tuning and
      compare against the rules baseline
- [ ] Multi-currency and multi-language support

## License

MIT
