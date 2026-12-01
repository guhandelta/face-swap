"""Depth-guided, masked Stable Diffusion virtual staging."""
from __future__ import annotations

import importlib.util
import io
import threading
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings


class StagingError(Exception):
    pass


STYLES = {
    "modern": "modern minimalist furniture, neutral palette, clean lines",
    "scandinavian": "Scandinavian furniture, warm wood, soft textiles, light neutral palette",
    "contemporary": "contemporary furniture, sophisticated materials, balanced colors",
    "midcentury": "mid-century modern furniture, walnut wood, elegant vintage forms",
    "coastal": "coastal furniture, natural textures, warm whites and muted blue accents",
}
NEGATIVE = "altered windows, changed walls, distorted architecture, people, text, watermark, cartoon, unrealistic furniture"


@dataclass(frozen=True)
class StageOptions:
    style: str = "modern"
    seed: int = 0
    steps: int = 30
    strength: float = 0.9
    reference_scale: float = 0.5

    def validate(self):
        if self.style not in STYLES:
            raise StagingError("Choose a supported design style.")
        if not 0 <= self.seed <= 2**32 - 1 or not 1 <= self.steps <= 100:
            raise StagingError("Seed or step count is out of range.")
        if not 0.1 <= self.strength <= 1 or not 0 <= self.reference_scale <= 1:
            raise StagingError("Strength or reference influence is out of range.")


def decode_image(data: bytes, max_pixels: int) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            if image.width * image.height > max_pixels:
                raise StagingError("Image dimensions are too large.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise StagingError("Could not read the image. Use JPEG, PNG or WebP.") from exc


def default_mask(size: tuple[int, int]) -> Image.Image:
    """Conservative lower-room region; walls/windows above it remain untouched."""
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    points = np.array([[(int(w * .18), int(h * .52)), (int(w * .82), int(h * .52)),
                        (int(w * .98), h - 1), (int(w * .02), h - 1)]], np.int32)
    cv2.fillPoly(mask, points, 255)
    return Image.fromarray(mask, "L")


def prepare_mask(room: Image.Image, uploaded: Image.Image | None) -> Image.Image:
    if uploaded is None:
        return default_mask(room.size)
    if uploaded.size != room.size:
        raise StagingError("The placement mask must match the room image dimensions.")
    return uploaded.convert("L").point(lambda value: 255 if value >= 128 else 0)


def fit_size(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    if max_side < 64:
        raise StagingError("Generation side must be at least 64 pixels.")
    scale = min(1.0, max_side / max(size))
    return tuple(max(64, round(value * scale / 8) * 8) for value in size)


def composite_preserved(room: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    """Keep every pixel outside the requested placement mask exactly as uploaded."""
    original = np.asarray(room.convert("RGB"), np.float32)
    staged = np.asarray(generated.convert("RGB").resize(room.size, Image.Resampling.LANCZOS), np.float32)
    selected = np.asarray(mask.convert("L"), np.float32) / 255
    feathered = cv2.GaussianBlur(selected, (0, 0), sigmaX=max(1, min(room.size) * .004))
    alpha = (feathered * (selected > 0))[:, :, None]
    result = np.clip(original * (1 - alpha) + staged * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(result, "RGB")


class StageEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._pipe = None
        self._depth_processor = None
        self._depth_model = None
        self._torch = None
        self._device = None
        self._adapter_loaded = False

    @property
    def dependencies_available(self) -> bool:
        return all(importlib.util.find_spec(name) is not None for name in ("torch", "diffusers", "transformers"))

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    def _load(self):
        if self.loaded:
            return
        if not self.dependencies_available:
            raise StagingError("AI dependencies are missing. Install requirements-ai.txt.")
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline
        from transformers import DPTForDepthEstimation, DPTImageProcessor

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device != "cpu" else torch.float32
        local = self.settings.local_files_only
        try:
            controlnet = ControlNetModel.from_pretrained(self.settings.controlnet_model, torch_dtype=dtype, local_files_only=local)
            pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
                self.settings.base_model, controlnet=controlnet, torch_dtype=dtype,
                use_safetensors=True, local_files_only=local,
            ).to(device)
            depth_processor = DPTImageProcessor.from_pretrained(self.settings.depth_model, local_files_only=local)
            depth_model = DPTForDepthEstimation.from_pretrained(self.settings.depth_model, local_files_only=local).to(device)
            depth_model.eval()
        except (OSError, ValueError) as exc:
            raise StagingError(f"Could not load staging models: {exc}") from exc
        self._torch, self._device = torch, device
        self._pipe, self._depth_processor, self._depth_model = pipe, depth_processor, depth_model

    def _depth(self, room: Image.Image) -> Image.Image:
        torch = self._torch
        pixels = self._depth_processor(images=room, return_tensors="pt").pixel_values.to(self._device)
        with torch.no_grad():
            prediction = self._depth_model(pixels).predicted_depth
            depth = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=(room.height, room.width), mode="bicubic", align_corners=False,
            )[0, 0]
            depth = (depth - depth.min()) / (depth.max() - depth.min()).clamp(min=1e-6)
        array = (depth.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(array, "L").convert("RGB")

    def _set_reference(self, reference: Image.Image | None, scale: float):
        if reference is not None and not self._adapter_loaded:
            try:
                self._pipe.load_ip_adapter(
                    self.settings.adapter_model, subfolder="models", weight_name="ip-adapter_sd15.bin",
                    local_files_only=self.settings.local_files_only,
                )
            except (OSError, ValueError) as exc:
                raise StagingError(f"Could not load reference-image adapter: {exc}") from exc
            self._adapter_loaded = True
        if reference is None and self._adapter_loaded:
            self._pipe.unload_ip_adapter()
            self._adapter_loaded = False
        if reference is not None:
            self._pipe.set_ip_adapter_scale(scale)

    def stage(self, room: Image.Image, reference: Image.Image | None = None,
              uploaded_mask: Image.Image | None = None, options: StageOptions | None = None) -> Image.Image:
        options = options or StageOptions()
        options.validate()
        mask = prepare_mask(room, uploaded_mask)
        size = fit_size(room.size, self.settings.generation_side)
        resized_room = room.resize(size, Image.Resampling.LANCZOS)
        resized_mask = mask.resize(size, Image.Resampling.NEAREST)
        with self._lock:
            self._load()
            self._set_reference(reference, options.reference_scale)
            depth = self._depth(resized_room)
            prompt = ("Photorealistic real estate interior photograph of the same room, "
                      f"tastefully staged with {STYLES[options.style]}; preserve the original architecture")
            kwargs = {"prompt": prompt, "negative_prompt": NEGATIVE, "image": resized_room,
                      "mask_image": resized_mask, "control_image": depth,
                      "num_inference_steps": options.steps, "strength": options.strength,
                      "controlnet_conditioning_scale": 0.8,
                      "generator": self._torch.Generator(device="cpu").manual_seed(options.seed)}
            if reference is not None:
                kwargs["ip_adapter_image"] = reference
            generated = self._pipe(**kwargs).images[0]
        return composite_preserved(room, generated, mask)


def encode_png(image: Image.Image) -> bytes:
    from PIL.PngImagePlugin import PngInfo
    metadata = PngInfo()
    metadata.add_text("Description", "Virtually staged with AI; furniture is not present in the original room.")
    output = io.BytesIO()
    image.save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()
