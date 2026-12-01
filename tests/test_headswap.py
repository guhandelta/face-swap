"""Head swap plumbing tests: no GPU, no models, no ComfyUI needed."""
import json
import urllib.parse

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import generative
from app.headswap import align_to
from app.main import app, get_headswapper, get_swapper
from app.swapper import SwapError, SwapResult

from .test_api import FakeSwapper, files


# ---------------------------------------------------------------- ComfyUI backend
class FakeComfy(generative.ComfyKontextBackend):
    """Answers the ComfyUI HTTP API in memory."""

    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail
        self.uploads, self.graph, self.polls = [], None, 0

    def _request(self, path, data=None, headers=None, timeout=30):
        if path == "/system_stats":
            return b"{}"
        if path == "/upload/image":
            name = data.split(b'filename="')[1].split(b'"')[0].decode()
            self.uploads.append(name)
            return json.dumps({"name": name, "subfolder": "", "type": "input"}).encode()
        if path == "/prompt":
            self.graph = json.loads(data)["prompt"]
            return b'{"prompt_id": "p1"}'
        if path.startswith("/history/"):
            self.polls += 1
            if self.polls < 2:
                return b"{}"  # still running
            if self.fail:
                return json.dumps({"p1": {"status": {"status_str": "error", "messages": [
                    ["execution_error", {"exception_message": "CUDA out of memory"}]]}}}).encode()
            return json.dumps({"p1": {"status": {"status_str": "success"}, "outputs": {
                "save": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}}).encode()
        if path.startswith("/view?"):
            q = urllib.parse.parse_qs(path[6:])
            assert q["filename"] == ["out.png"] and q["type"] == ["output"]
            return cv2.imencode(".png", np.full((64, 64, 3), 200, np.uint8))[1].tobytes()
        raise AssertionError(path)


class Opts:
    prompt, steps, guidance, seed = "short curly hair", 20, 2.5, 7


def test_comfy_backend_runs_a_kontext_graph(monkeypatch):
    monkeypatch.setattr(__import__("time"), "sleep", lambda s: None)
    b = FakeComfy()
    out = b.generate(np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64, 3), np.uint8), None, Opts())
    assert out.shape == (64, 64, 3) and out[0, 0, 0] == 200
    assert len(b.uploads) == 2
    g = b.graph
    # every link points at a node that exists
    for node in g.values():
        for v in node["inputs"].values():
            if isinstance(v, list):
                assert v[0] in g
    assert g["unet"]["class_type"] == "UnetLoaderGGUF"
    assert g["clip"]["inputs"]["type"] == "flux"
    assert g["sample"]["inputs"]["seed"] == 7 and g["sample"]["inputs"]["cfg"] == 1.0
    assert "short curly hair" in g["text"]["inputs"]["text"]
    assert g["empty"]["inputs"]["width"] == 64


def test_comfy_backend_safetensors_unet_uses_core_loader():
    b = FakeComfy()
    b.unet = "flux1-kontext-dev-fp8.safetensors"
    g = b.workflow("t.png", "s.png", "x", 1024, 20, 2.5, 1)
    assert g["unet"]["class_type"] == "UNETLoader" and g["unet"]["inputs"]["weight_dtype"] == "default"


def test_comfy_errors_are_reported(monkeypatch):
    monkeypatch.setattr(__import__("time"), "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="out of memory"):
        FakeComfy(fail=True).generate(np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64, 3), np.uint8), None, Opts())


def test_backend_is_off_unless_configured(monkeypatch):
    monkeypatch.delenv("FASTSWAP_HEAD_BACKEND", raising=False)
    assert generative.get_backend() is None


# ---------------------------------------------------------------- alignment
def test_align_to_undoes_a_small_shift():
    rng = np.random.default_rng(0)
    ref = cv2.GaussianBlur(rng.integers(0, 255, (256, 256, 3)).astype(np.uint8), (0, 0), 1.5)
    shifted = cv2.warpAffine(ref, np.float32([[1, 0, 6], [0, 1, -4]]), (256, 256), borderMode=cv2.BORDER_REFLECT)
    mask = np.zeros((256, 256), np.float32)
    mask[90:170, 90:170] = 1
    fixed = align_to(ref, shifted, mask)
    inner = (slice(30, 226), slice(30, 226))
    assert np.abs(fixed[inner].astype(int) - ref[inner]).mean() < np.abs(shifted[inner].astype(int) - ref[inner]).mean() / 3


# ---------------------------------------------------------------- API
class FakeHeads:
    available = True

    def swap(self, source, target, opts):
        if opts.target_index > 0:
            raise SwapError("bad index")
        if opts.prompt == "boom":
            raise RuntimeError("ComfyUI is not reachable")
        self.opts = opts
        return SwapResult(target.copy(), [])


@pytest.fixture
def client():
    heads = FakeHeads()
    app.dependency_overrides[get_swapper] = lambda: FakeSwapper()
    app.dependency_overrides[get_headswapper] = lambda: heads
    with TestClient(app) as c:
        c.heads = heads
        yield c
    app.dependency_overrides.clear()


def test_headswap_endpoint(client):
    r = client.post("/api/headswap", files=files(),
                    data={"consent": "true", "prompt": "curly hair", "seed": "42", "steps": "20"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.heads.opts.seed == 42 and client.heads.opts.prompt == "curly hair"


def test_headswap_requires_consent_and_reports_backend_errors(client):
    assert client.post("/api/headswap", files=files()).status_code == 400
    assert client.post("/api/headswap", files=files(), data={"consent": "true", "target_face_index": "2"}).status_code == 422
    assert client.post("/api/headswap", files=files(), data={"consent": "true", "prompt": "boom"}).status_code == 503
