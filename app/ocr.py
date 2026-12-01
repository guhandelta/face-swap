"""OCR engine, text geometry and reviewable field extraction."""
from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings


class DocumentError(Exception):
    pass


def decode_image(data: bytes, max_side: int) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise DocumentError("Could not read the image. Use JPEG, PNG or WebP.")
    h, w = image.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return image


@dataclass
class TextLine:
    text: str
    bbox: list[int]
    confidence: float

    def as_dict(self):
        return {"text": self.text, "bbox": self.bbox, "confidence": self.confidence}


def parse_tsv(tsv: str) -> list[TextLine]:
    """Group Tesseract words into lines, preserving image-space geometry."""
    grouped: dict[tuple[int, int, int, int], list[dict]] = {}
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        word = row.get("text", "").strip()
        try:
            confidence = float(row.get("conf", "-1"))
            if not word or confidence < 0:
                continue
            key = tuple(int(row[k]) for k in ("page_num", "block_num", "par_num", "line_num"))
            parsed = {
                "text": word, "confidence": confidence / 100,
                "left": int(row["left"]), "top": int(row["top"]),
                "right": int(row["left"]) + int(row["width"]),
                "bottom": int(row["top"]) + int(row["height"]),
            }
            grouped.setdefault(key, []).append(parsed)
        except (ValueError, KeyError):
            continue
    lines = []
    for words in grouped.values():
        words.sort(key=lambda w: w["left"])
        lines.append(TextLine(
            " ".join(w["text"] for w in words),
            [min(w["left"] for w in words), min(w["top"] for w in words),
             max(w["right"] for w in words), max(w["bottom"] for w in words)],
            round(sum(w["confidence"] for w in words) / len(words), 3),
        ))
    return sorted(lines, key=lambda line: (line.bbox[1], line.bbox[0]))


MONEY = re.compile(r"(?:[$€£₹]\s*)?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}")
DATE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b")
INVOICE_NO = re.compile(r"\b(?:invoice\s*(?:number|no\.?|#)|inv\s*#)\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,})", re.I)
ID_NO = re.compile(r"\b(?:ID|licen[cs]e|document|passport)\s*(?:number|no\.?|#)?\s*[:#-]\s*([A-Z0-9][A-Z0-9 -]{3,})", re.I)


def _field(line: TextLine, value: str):
    return {"value": value.strip(), "confidence": line.confidence, "bbox": line.bbox}


def _money(line: TextLine):
    values = MONEY.findall(line.text)
    return values[-1].replace(" ", "") if values else None


def _date(line: TextLine):
    found = DATE.search(line.text)
    return found.group(0) if found else None


def classify(lines: list[TextLine]) -> str:
    text = "\n".join(line.text.lower() for line in lines)
    if re.search(r"\b(invoice|bill to|invoice number|inv #)\b", text):
        return "invoice"
    if re.search(r"\b(date of birth|dob|passport|driver'?s? licen[cs]e|identity card)\b", text):
        return "id"
    return "receipt" if re.search(r"\b(subtotal|change|cash|total)\b", text) else "unknown"


def extract_fields(lines: list[TextLine], kind: str) -> dict:
    fields: dict = {}
    if kind in ("invoice", "receipt"):
        for line in lines:
            lower = line.text.lower()
            if "invoice_number" not in fields and kind == "invoice":
                match = INVOICE_NO.search(line.text)
                if match:
                    fields["invoice_number"] = _field(line, match.group(1))
            date = _date(line)
            if date and "date" not in fields and ("date" in lower or kind == "receipt"):
                fields["date"] = _field(line, date)
            amount = _money(line)
            if amount:
                if re.search(r"\b(?:tax|vat|gst)\b", lower) and "tax" not in fields:
                    fields["tax"] = _field(line, amount)
                if re.search(r"\b(?:grand total|amount due|balance due|total due|total)\b", lower) and not re.search(r"\bsubtotal\b", lower):
                    fields["total"] = _field(line, amount)
        if lines and not re.search(r"\b(invoice|receipt|date|tax|total|subtotal)\b", lines[0].text, re.I):
            fields["vendor_candidate"] = _field(lines[0], lines[0].text)
    elif kind == "id":
        for line in lines:
            lower = line.text.lower()
            match = ID_NO.search(line.text)
            if match and "document_number" not in fields:
                fields["document_number"] = _field(line, match.group(1))
            date = _date(line)
            if date:
                if re.search(r"\b(?:dob|birth)\b", lower):
                    fields["date_of_birth"] = _field(line, date)
                elif re.search(r"\b(?:exp|expiry|expires|valid until)\b", lower):
                    fields["expiry_date"] = _field(line, date)
            name = re.search(r"\b(?:full name|name)\s*[: -]\s*(.+)", line.text, re.I)
            if name and "name" not in fields:
                fields["name"] = _field(line, name.group(1))
    return fields


class DocumentProcessor:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def ready(self) -> bool:
        return shutil.which(self.settings.tesseract_cmd) is not None

    def _ocr(self, image: np.ndarray) -> list[TextLine]:
        if not self.ready:
            raise DocumentError("Tesseract OCR is not installed or is not on PATH.")
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise DocumentError("Could not prepare the image for OCR.")
        try:
            result = subprocess.run(
                [self.settings.tesseract_cmd, "stdin", "stdout", "-l", self.settings.language, "tsv"],
                input=encoded.tobytes(), capture_output=True,
                timeout=self.settings.timeout_seconds, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DocumentError(f"OCR failed: {exc}") from exc
        if result.returncode:
            raise DocumentError(result.stderr.decode("utf-8", errors="replace").strip() or "OCR failed.")
        return parse_tsv(result.stdout.decode("utf-8", errors="replace"))

    def detect(self, image: np.ndarray) -> dict:
        lines = self._ocr(image)
        return {"width": image.shape[1], "height": image.shape[0], "lines": [line.as_dict() for line in lines]}

    def extract(self, image: np.ndarray, document_type: str = "auto") -> dict:
        if document_type not in ("auto", "invoice", "receipt", "id"):
            raise DocumentError("Document type must be auto, invoice, receipt or id.")
        lines = self._ocr(image)
        kind = classify(lines) if document_type == "auto" else document_type
        fields = extract_fields(lines, kind)
        warnings = []
        if not lines:
            warnings.append("No text detected. Try a sharper, well-lit image.")
        elif sum(line.confidence for line in lines) / len(lines) < 0.6:
            warnings.append("OCR confidence is low; review the extracted text against the image.")
        if kind == "unknown":
            warnings.append("Document type is uncertain; choose a type and run extraction again.")
        if kind in ("invoice", "receipt") and "total" not in fields:
            warnings.append("No total found; review the original document.")
        return {
            "document_type": kind, "width": image.shape[1], "height": image.shape[0],
            "fields": fields, "text": "\n".join(line.text for line in lines),
            "lines": [line.as_dict() for line in lines], "warnings": warnings,
        }
