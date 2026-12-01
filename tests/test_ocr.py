import io
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.config import Settings
from app.ocr import DocumentError, DocumentProcessor, TextLine, classify, decode_image, extract_fields, parse_tsv


def line(text, y=0, confidence=0.9):
    return TextLine(text, [0, y, 200, y + 20], confidence)


class DocumentTests(unittest.TestCase):
    def test_tsv_groups_words_and_boxes(self):
        tsv = (
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
            "5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t90\tGrand\n"
            "5\t1\t1\t1\t1\t2\t44\t20\t40\t12\t80\tTotal\n"
        )
        lines = parse_tsv(tsv)
        self.assertEqual(lines[0].text, "Grand Total")
        self.assertEqual(lines[0].bbox, [10, 20, 84, 32])
        self.assertEqual(lines[0].confidence, 0.85)

    def test_invoice_fields_keep_evidence(self):
        lines = [line("Acme Supplies"), line("Invoice No: INV-2026-123", 30),
                 line("Invoice Date: 2026-12-01", 60), line("Subtotal $1,200.00", 90),
                 line("Tax $120.00", 120), line("Total Due $1,320.00", 150)]
        self.assertEqual(classify(lines), "invoice")
        fields = extract_fields(lines, "invoice")
        self.assertEqual(fields["invoice_number"]["value"], "INV-2026-123")
        self.assertEqual(fields["date"]["value"], "2026-12-01")
        self.assertEqual(fields["tax"]["value"], "$120.00")
        self.assertEqual(fields["total"]["value"], "$1,320.00")
        self.assertEqual(fields["total"]["bbox"], [0, 150, 200, 170])

    def test_id_fields(self):
        lines = [line("Passport"), line("Name: Jamie Lee", 30),
                 line("Passport No: A1234567", 60), line("DOB: 01/02/1990", 90),
                 line("Expiry: 2030-01-02", 120)]
        self.assertEqual(classify(lines), "id")
        fields = extract_fields(lines, "id")
        self.assertEqual(fields["name"]["value"], "Jamie Lee")
        self.assertEqual(fields["document_number"]["value"], "A1234567")
        self.assertEqual(fields["date_of_birth"]["value"], "01/02/1990")

    def test_bad_image_rejected(self):
        with self.assertRaises(DocumentError):
            decode_image(b"not an image", 3000)

    def test_extract_warns_on_no_text(self):
        service = DocumentProcessor(Settings())
        image = np.full((100, 100, 3), 255, np.uint8)
        with patch.object(service, "_ocr", return_value=[]):
            result = service.extract(image)
        self.assertEqual(result["document_type"], "unknown")
        self.assertTrue(any("No text" in warning for warning in result["warnings"]))

    def test_live_ocr_on_clear_invoice(self):
        service = DocumentProcessor(Settings())
        if not service.ready:
            self.skipTest("Tesseract is not installed")
        image = np.full((600, 1000, 3), 255, np.uint8)
        for i, text in enumerate(("ACME SUPPLIES", "INVOICE", "Invoice No: INV-12345", "Total Due $123.45")):
            cv2.putText(image, text, (50, 100 + i * 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        result = service.extract(image)
        self.assertEqual(result["document_type"], "invoice")
        self.assertEqual(result["fields"]["total"]["value"], "$123.45")


if __name__ == "__main__":
    unittest.main()
