"""Generative backends for head swap mode.

A backend redraws the masked head in `target_crop` as the person in `source`.
It returns a BGR uint8 image; headswap.py resizes and re-aligns it to `target_crop`.

Pick one with FASTSWAP_HEAD_BACKEND (see README, 'Head swap mode'). The heavy
imports (torch, diffusers) only happen when a backend is actually selected, so
the normal face swap keeps working on machines without a GPU.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

log = logging.getLogger("fastswap")


class GenerativeBackend:
    name = "base"

    @property
    def available(self) -> bool:
        return False

    def generate(self, source: np.ndarray, target_crop: np.ndarray, mask: np.ndarray, opts) -> np.ndarray:
        raise NotImplementedError


_REGISTRY: dict[str, type[GenerativeBackend]] = {}


def register(cls: type[GenerativeBackend]) -> type[GenerativeBackend]:
    _REGISTRY[cls.name] = cls
    return cls


_backend: GenerativeBackend | None = None
_lock = threading.Lock()


def get_backend() -> GenerativeBackend | None:
    """The backend named by FASTSWAP_HEAD_BACKEND, created once; None if unset."""
    global _backend
    name = os.getenv("FASTSWAP_HEAD_BACKEND", "").strip()
    if not name:
        return None
    with _lock:
        if _backend is None:
            cls = _REGISTRY.get(name)
            if cls is None:
                log.error("Unknown FASTSWAP_HEAD_BACKEND '%s'. Options: %s", name, ", ".join(_REGISTRY))
                return None
            _backend = cls()
    return _backend


# --------------------------------------------------------------------------- ComfyUI
DEFAULT_PROMPT = (
    "Replace the head of the person in the left image with the head of the man in the right image. "
    "Keep his exact face, skin tone, hairstyle and beard. Keep the original head angle, expression "
    "intensity, clothing, background and composition of the left image unchanged. Match the scene's "
    "lighting, colour grade, shadows and sharpness so the head looks photographed in that scene."
)


@register
class ComfyKontextBackend(GenerativeBackend):
    """FLUX.1 Kontext [dev] running in a ComfyUI server (local or on another PC).

    Settings (environment variables):
      FASTSWAP_COMFY_URL        default http://127.0.0.1:8188
      FASTSWAP_KONTEXT_UNET     default flux1-kontext-dev-Q5_K_M.gguf  (.gguf -> ComfyUI-GGUF loader)
      FASTSWAP_KONTEXT_T5       default t5xxl_fp8_e4m3fn_scaled.safetensors
      FASTSWAP_KONTEXT_CLIP     default clip_l.safetensors
      FASTSWAP_KONTEXT_VAE      default ae.safetensors
      FASTSWAP_COMFY_TIMEOUT    seconds, default 900
    """

    name = "comfy-kontext"

    def __init__(self):
        self.url = os.getenv("FASTSWAP_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
        self.unet = os.getenv("FASTSWAP_KONTEXT_UNET", "flux1-kontext-dev-Q5_K_M.gguf")
        self.t5 = os.getenv("FASTSWAP_KONTEXT_T5", "t5xxl_fp8_e4m3fn_scaled.safetensors")
        self.clip = os.getenv("FASTSWAP_KONTEXT_CLIP", "clip_l.safetensors")
        self.vae = os.getenv("FASTSWAP_KONTEXT_VAE", "ae.safetensors")
        self.timeout = float(os.getenv("FASTSWAP_COMFY_TIMEOUT", "900"))

    # ---- tiny HTTP helpers (stdlib only) ----
    def _request(self, path: str, data: bytes | None = None, headers: dict | None = None, timeout=30):
        import urllib.request

        req = urllib.request.Request(self.url + path, data=data, headers=headers or {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def _json(self, path: str, payload: dict | None = None):
        import json
        import urllib.error

        data = None if payload is None else json.dumps(payload).encode()
        try:
            return json.loads(self._request(path, data, {"Content-Type": "application/json"}))
        except urllib.error.HTTPError as e:  # ComfyUI explains validation errors in the body
            raise RuntimeError(f"ComfyUI rejected the job: {e.read().decode(errors='replace')[:800]}") from e

    def _upload(self, img_bgr: np.ndarray, name: str) -> str:
        import json
        import uuid

        import cv2

        ok, png = cv2.imencode(".png", img_bgr)
        boundary = uuid.uuid4().hex
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            f"Content-Type: image/png\r\n\r\n"
        ).encode() + png.tobytes() + (
            f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue"
            f"\r\n--{boundary}--\r\n"
        ).encode()
        res = json.loads(self._request("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}))
        return f"{res['subfolder']}/{res['name']}" if res.get("subfolder") else res["name"]

    @property
    def available(self) -> bool:
        try:
            self._request("/system_stats", timeout=3)
            return True
        except Exception:
            return False

    def workflow(self, target_name: str, source_name: str, prompt: str, size: int,
                 steps: int, guidance: float, seed: int) -> dict:
        """ComfyUI API-format graph: the target and source heads are stitched side by side as
        one reference image (the usual way to give Kontext [dev] two inputs) and a new image the
        size of the target crop is generated."""
        gguf = self.unet.lower().endswith(".gguf")
        g = {
            "unet": {"class_type": "UnetLoaderGGUF" if gguf else "UNETLoader",
                     "inputs": {"unet_name": self.unet} | ({} if gguf else {"weight_dtype": "default"})},
            "clip": {"class_type": "DualCLIPLoader",
                     "inputs": {"clip_name1": self.clip, "clip_name2": self.t5, "type": "flux"}},
            "vae": {"class_type": "VAELoader", "inputs": {"vae_name": self.vae}},
            "target": {"class_type": "LoadImage", "inputs": {"image": target_name}},
            "source": {"class_type": "LoadImage", "inputs": {"image": source_name}},
            "stitch": {"class_type": "ImageStitch",
                       "inputs": {"image1": ["target", 0], "image2": ["source", 0], "direction": "right",
                                  "match_image_size": True, "spacing_width": 0, "spacing_color": "white"}},
            "scale": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["stitch", 0]}},
            "ref_latent": {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["vae", 0]}},
            "text": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
            "ref": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["text", 0], "latent": ["ref_latent", 0]}},
            "guidance": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["ref", 0], "guidance": guidance}},
            "negative": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["text", 0]}},
            "empty": {"class_type": "EmptySD3LatentImage", "inputs": {"width": size, "height": size, "batch_size": 1}},
            "sample": {"class_type": "KSampler",
                       "inputs": {"model": ["unet", 0], "seed": seed, "steps": steps, "cfg": 1.0,
                                  "sampler_name": "euler", "scheduler": "simple", "positive": ["guidance", 0],
                                  "negative": ["negative", 0], "latent_image": ["empty", 0], "denoise": 1.0}},
            "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "fastswap_head"}},
        }
        return g

    def generate(self, source, target_crop, mask, opts) -> np.ndarray:
        import time
        import urllib.parse
        import uuid

        import cv2

        if not self.available:
            raise RuntimeError(f"ComfyUI is not reachable at {self.url}. Start it first (see README).")
        tag = uuid.uuid4().hex[:8]
        tname = self._upload(target_crop, f"fastswap_target_{tag}.png")
        sname = self._upload(source, f"fastswap_source_{tag}.png")
        prompt = DEFAULT_PROMPT + (f" The man has {opts.prompt.strip()}." if opts.prompt.strip() else "")
        seed = opts.seed if opts.seed is not None else int.from_bytes(os.urandom(4), "little")
        size = int(target_crop.shape[0]) // 16 * 16
        graph = self.workflow(tname, sname, prompt, size, opts.steps, opts.guidance, seed)
        pid = self._json("/prompt", {"prompt": graph, "client_id": f"fastswap-{tag}"})["prompt_id"]
        log.info("ComfyUI job %s queued (seed %s)", pid, seed)

        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            hist = self._json(f"/history/{pid}").get(pid)
            if hist:
                status = hist.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                    detail = msgs[-1][1].get("exception_message", "") if msgs else ""
                    raise RuntimeError(f"ComfyUI failed: {detail}".strip())
                images = hist.get("outputs", {}).get("save", {}).get("images", [])
                if images:
                    im = images[0]
                    q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                                "type": im.get("type", "output")})
                    data = self._request(f"/view?{q}", timeout=60)
                    out = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if out is None:
                        raise RuntimeError("ComfyUI returned an unreadable image.")
                    return out
            time.sleep(1.0)
        raise RuntimeError(f"ComfyUI did not finish within {self.timeout:.0f} s.")
