# Document OCR

A small FastAPI application for extracting text and key fields from invoice, receipt and ID images. This branch repurposes the image upload and detection flow from Fast Swap. It uses Tesseract for OCR and simple, inspectable field rules. It does not use a trained layout model, so every extracted value should be reviewed against the original document.

## Run locally

Install Tesseract (`brew install tesseract` on macOS, or `apt install tesseract-ocr` on Debian/Ubuntu), then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000. Upload a JPEG, PNG or WebP image, choose automatic detection or a document type, then extract. The page shows text boxes, fields, OCR confidence and a JSON download.

Docker:

```bash
docker build -t document-ocr .
docker run -p 8000:8000 document-ocr
```

## API

- `GET /health` reports whether Tesseract is available.
- `POST /api/detect` accepts multipart field `image` and returns `width`, `height`, and OCR `lines` with `[x1, y1, x2, y2]` boxes and confidence in the 0–1 range.
- `POST /api/extract` accepts multipart field `image` and optional `document_type` (`auto`, `invoice`, `receipt`, `id`). It returns the chosen type, extracted `fields` with source boxes and OCR confidence, `text`, `lines`, and `warnings`.

```bash
curl -F image=@invoice.png -F document_type=invoice http://localhost:8000/api/extract
```

Defaults are a 10 MB upload limit, a 3000 px maximum image side, English OCR and a 45 second OCR timeout. Set `DOCOCR_MAX_UPLOAD_MB`, `DOCOCR_MAX_SIDE`, `DOCOCR_LANGUAGE`, `DOCOCR_TIMEOUT_SECONDS`, or `DOCOCR_TESSERACT_CMD` to change them.

## Extraction limits

Invoice and receipt fields include a total, tax, date, invoice number and first-line vendor candidate when recognized. ID fields include name, document number, date of birth and expiry date when labels are recognized. These rules do not validate amounts, dates, or identities. OCR confidence describes text recognition only; it is not proof that a field was classified correctly. A missing field is omitted from `fields`, and the original OCR text remains available for review.

The current API accepts single-page images. PDF documents, multipage processing, handwriting and learned layout extraction are outside this first branch.

## Tests

```bash
python -m unittest discover -s tests -v
python scripts/check_coverage.py
node --test --experimental-test-coverage --test-coverage-include=app/static/app.js --test-coverage-lines=100 --test-coverage-branches=100 --test-coverage-functions=100 tests/test_ui.test.cjs
```

The Python check requires 100% executable-line coverage for `app/*.py` and uses only the standard library. The Node check requires 100% line, branch, and function coverage for the browser script. These metrics do not measure recognition accuracy on real documents; the suite includes one clear synthetic invoice processed by Tesseract when it is installed.
