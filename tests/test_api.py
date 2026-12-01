"""ASGI tests for virtual staging uploads and responses."""
import asyncio
import io
import unittest
from unittest.mock import patch

from PIL import Image

from app.config import Settings
from app.main import app, get_engine, health, index, styles
from app.staging import StagingError


def png(size=(160, 120)):
    out = io.BytesIO()
    Image.new("RGB", size, (100, 110, 120)).save(out, format="PNG")
    return out.getvalue()


async def request(path, fields=None, files=None):
    boundary = b"test-boundary"
    parts = []
    for name, value in (fields or {}).items():
        parts.append(b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"" + name.encode()
                     + b"\"\r\n\r\n" + str(value).encode() + b"\r\n")
    for name, data in (files or {}).items():
        parts.append(b"--" + boundary + b"\r\nContent-Disposition: form-data; name=\"" + name.encode()
                     + b"\"; filename=\"room.png\"\r\nContent-Type: image/png\r\n\r\n" + data + b"\r\n")
    body = b"".join(parts) + b"--" + boundary + b"--\r\n" if fields is not None or files is not None else b""
    headers = [(b"host", b"testserver")]
    if body:
        headers.append((b"content-type", b"multipart/form-data; boundary=" + boundary))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST" if path == "/api/stage" else "GET", "scheme": "http",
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

    async def send(message): sent.append(message)
    await app(scope, receive, send)
    status_message = next(m for m in sent if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status_message["status"], dict(status_message["headers"]), payload


class FakeEngine:
    dependencies_available = True
    loaded = True
    error = None
    last = None

    def stage(self, room, reference, mask, options):
        self.last = (room, reference, mask, options)
        if self.error:
            raise StagingError(self.error)
        return room


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        app.dependency_overrides[get_engine] = lambda: self.engine

    def tearDown(self):
        app.dependency_overrides.clear()

    def call(self, path, **kwargs):
        return asyncio.run(request(path, **kwargs))

    def test_read_only_routes(self):
        self.assertIsNotNone(get_engine())
        self.assertEqual(index().path.name, "index.html")
        self.assertIn("modern", styles()["styles"])
        self.assertEqual(self.call("/health")[0], 200)
        self.engine.loaded = False
        self.assertEqual(health(self.engine)["status"], "setup_required")
        self.assertEqual(self.call("/api/styles")[0], 200)

    def test_staging_with_two_inputs_and_mask(self):
        status, headers, data = self.call("/api/stage", fields={"style": "coastal", "seed": 9},
                                          files={"room": png(), "reference": png((40, 40)), "mask": png()})
        self.assertEqual(status, 200)
        self.assertEqual(headers[b"content-type"], b"image/png")
        self.assertEqual(self.engine.last[1].size, (40, 40))
        self.assertEqual(self.engine.last[3].style, "coastal")
        with Image.open(io.BytesIO(data)) as result:
            self.assertIn("Virtually staged", result.info["Description"])

    def test_staging_without_optional_inputs(self):
        status, _, _ = self.call("/api/stage", files={"room": png()})
        self.assertEqual(status, 200)
        self.assertIsNone(self.engine.last[1])
        self.assertIsNone(self.engine.last[2])

    def test_upload_and_option_errors(self):
        self.assertEqual(self.call("/api/stage", files={"room": b""})[0], 400)
        self.assertEqual(self.call("/api/stage", files={"room": b"bad"})[0], 400)
        self.assertEqual(self.call("/api/stage", files={"room": png()}, fields={"style": "bad"})[0], 422)
        self.assertEqual(self.call("/api/stage", files={"room": png()}, fields={"strength": 2})[0], 422)
        with patch("app.main.settings", Settings(max_upload_mb=.00001)):
            self.assertEqual(self.call("/api/stage", files={"room": png()})[0], 413)

    def test_model_and_mask_failures(self):
        for message, expected in (("AI dependencies are missing", 503),
                                  ("Could not load staging models", 503),
                                  ("The placement mask must match", 422)):
            self.engine.error = message
            self.assertEqual(self.call("/api/stage", files={"room": png()})[0], expected)


if __name__ == "__main__":
    unittest.main()
