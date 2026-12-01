"""End-to-end ASGI tests without a network server or extra test dependencies."""
import asyncio
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.config import Settings
from app.main import app, get_processor, health, index
from app.ocr import DocumentError


class FakeProcessor:
    ready = True
    error = None
    calls = []

    def detect(self, image):
        self.calls.append(("detect", image.shape))
        if self.error:
            raise DocumentError(self.error)
        return {"width": image.shape[1], "height": image.shape[0], "lines": []}

    def extract(self, image, document_type):
        self.calls.append(("extract", document_type, image.shape))
        if self.error:
            raise DocumentError(self.error)
        return {"document_type": document_type, "width": image.shape[1],
                "height": image.shape[0], "fields": {}, "text": "", "lines": [], "warnings": []}


async def request(path, fields=None, image=None):
    boundary = b"test-boundary"
    parts = []
    for name, value in (fields or {}).items():
        parts.append(b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"" + name.encode()
                     + b"\"\r\n\r\n" + str(value).encode() + b"\r\n")
    if image is not None:
        parts.append(b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"image\"; filename=\"doc.png\"\r\n"
                     b"Content-Type: image/png\r\n\r\n" + image + b"\r\n")
    body = b"".join(parts) + b"--" + boundary + b"--\r\n" if fields is not None or image is not None else b""
    headers = [(b"host", b"testserver")]
    if body:
        headers.append((b"content-type", b"multipart/form-data; boundary=" + boundary))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST" if path.startswith("/api/") else "GET", "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": headers, "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
    sent = []
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(payload) if path != "/" else payload.decode()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.service = FakeProcessor()
        self.service.calls = []
        app.dependency_overrides[get_processor] = lambda: self.service
        self.image = cv2.imencode(".png", np.full((40, 80, 3), 255, np.uint8))[1].tobytes()

    def tearDown(self):
        app.dependency_overrides.clear()

    def call(self, path, **kwargs):
        return asyncio.run(request(path, **kwargs))

    def test_index_and_health(self):
        self.assertIsNotNone(get_processor())
        status, page = self.call("/")
        self.assertEqual(status, 200)
        self.assertEqual(index().path.name, "index.html")
        self.assertEqual(self.call("/health"), (200, {"status": "ok", "engine": "tesseract", "ready": True}))
        self.service.ready = False
        self.assertEqual(self.call("/health")[1]["status"], "ocr_unavailable")
        self.assertFalse(health(self.service)["ready"])

    def test_detect_and_extract(self):
        self.assertEqual(self.call("/api/detect", image=self.image)[1]["width"], 80)
        status, result = self.call("/api/extract", image=self.image, fields={"document_type": "invoice"})
        self.assertEqual(status, 200)
        self.assertEqual(result["document_type"], "invoice")
        self.assertEqual(self.service.calls, [("detect", (40, 80, 3)), ("extract", "invoice", (40, 80, 3))])

    def test_ocr_failure_is_503(self):
        self.service.error = "engine failed"
        for path in ("/api/detect", "/api/extract"):
            status, result = self.call(path, image=self.image)
            self.assertEqual(status, 503)
            self.assertEqual(result["detail"], "engine failed")

    def test_empty_large_and_invalid_uploads(self):
        self.assertEqual(self.call("/api/detect", image=b"")[0], 400)
        self.assertEqual(self.call("/api/detect", image=b"bad image")[0], 400)
        with patch("app.main.settings", Settings(max_upload_mb=0.00001)):
            self.assertEqual(self.call("/api/detect", image=self.image)[0], 413)

    def test_document_type_validation(self):
        status, _ = self.call("/api/extract", image=self.image, fields={"document_type": "other"})
        self.assertEqual(status, 422)


if __name__ == "__main__":
    unittest.main()
