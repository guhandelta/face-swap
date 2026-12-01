import io
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from app.config import Settings
from app.staging import (StageEngine, StageOptions, StagingError, composite_preserved,
                         decode_image, default_mask, encode_png, fit_size, prepare_mask)


def image(size=(160, 120), color=(110, 120, 130)):
    return Image.new("RGB", size, color)


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array, np.float32)

    def to(self, device): return self
    def unsqueeze(self, axis): return FakeTensor(np.expand_dims(self.array, axis))
    def __getitem__(self, key): return FakeTensor(self.array[key])
    def min(self): return FakeTensor(self.array.min())
    def max(self): return FakeTensor(self.array.max())
    def clamp(self, min): return FakeTensor(np.maximum(self.array, min))
    def cpu(self): return self
    def numpy(self): return self.array
    def __sub__(self, other): return FakeTensor(self.array - other.array)
    def __truediv__(self, other): return FakeTensor(self.array / other.array)


class FakePipe:
    def __init__(self):
        self.calls = []
        self.adapter_calls = []

    def to(self, device):
        self.device = device
        return self

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(images=[image(kwargs["image"].size, (220, 30, 20))])

    def load_ip_adapter(self, *args, **kwargs): self.adapter_calls.append((args, kwargs))
    def set_ip_adapter_scale(self, value): self.adapter_scale = value
    def unload_ip_adapter(self): self.unloaded = True


class StagingTests(unittest.TestCase):
    def test_options_validation(self):
        StageOptions().validate()
        for options in (StageOptions(style="nope"), StageOptions(seed=-1), StageOptions(steps=101),
                        StageOptions(strength=0), StageOptions(reference_scale=2)):
            with self.subTest(options=options), self.assertRaises(StagingError):
                options.validate()

    def test_image_decoding_and_limits(self):
        source = image()
        output = io.BytesIO()
        source.save(output, format="PNG")
        self.assertEqual(decode_image(output.getvalue(), 20000).size, source.size)
        with self.assertRaisesRegex(StagingError, "dimensions"):
            decode_image(output.getvalue(), 100)
        with self.assertRaisesRegex(StagingError, "Could not read"):
            decode_image(b"broken", 20000)

    def test_mask_and_size_rules(self):
        room = image()
        generated = default_mask(room.size)
        self.assertEqual(generated.getpixel((0, 0)), 0)
        self.assertEqual(generated.getpixel((80, 110)), 255)
        self.assertEqual(prepare_mask(room, None).size, room.size)
        custom = Image.new("RGB", room.size, (255, 255, 255))
        self.assertEqual(prepare_mask(room, custom).getpixel((0, 0)), 255)
        with self.assertRaisesRegex(StagingError, "must match"):
            prepare_mask(room, Image.new("L", (10, 10)))
        self.assertEqual(fit_size((1600, 1200), 768), (768, 576))
        with self.assertRaisesRegex(StagingError, "at least 64"):
            fit_size((160, 120), 32)

    def test_composite_preserves_unmasked_pixels_and_labels_png(self):
        room = image()
        mask = Image.new("L", room.size)
        for x in range(50, 110):
            for y in range(40, 100):
                mask.putpixel((x, y), 255)
        result = composite_preserved(room, image(color=(255, 0, 0)), mask)
        self.assertEqual(result.getpixel((0, 0)), room.getpixel((0, 0)))
        self.assertNotEqual(result.getpixel((80, 70)), room.getpixel((80, 70)))
        with Image.open(io.BytesIO(encode_png(result))) as saved:
            self.assertIn("Virtually staged", saved.info["Description"])

    def test_loader_missing_dependency_and_model_error(self):
        engine = StageEngine(Settings())
        with patch("app.staging.importlib.util.find_spec", return_value=None):
            self.assertFalse(engine.dependencies_available)
            with self.assertRaisesRegex(StagingError, "dependencies"):
                engine._load()
        self.assertFalse(engine.loaded)

    def test_loader_success_and_depth_map(self):
        engine = StageEngine(Settings())
        pipe = FakePipe()

        class FakeControl:
            @classmethod
            def from_pretrained(cls, *args, **kwargs): return object()

        class FakePipeline:
            @classmethod
            def from_pretrained(cls, *args, **kwargs): return pipe

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, *args, **kwargs): return cls()
            def __call__(self, **kwargs): return types.SimpleNamespace(pixel_values=FakeTensor(np.ones((1, 3, 2, 2))))

        class FakeDepth:
            @classmethod
            def from_pretrained(cls, *args, **kwargs): return cls()
            def to(self, device): return self
            def eval(self): self.evaluated = True
            def __call__(self, pixels):
                return types.SimpleNamespace(predicted_depth=FakeTensor([[[1, 2], [3, 4]]]))

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
            float16="f16", float32="f32", no_grad=nullcontext,
            nn=types.SimpleNamespace(functional=types.SimpleNamespace(
                interpolate=lambda tensor, size, **kwargs: FakeTensor(np.resize(tensor.array, (1, 1, *size))))),
        )
        modules = {"torch": fake_torch,
                   "diffusers": types.SimpleNamespace(ControlNetModel=FakeControl, StableDiffusionControlNetInpaintPipeline=FakePipeline),
                   "transformers": types.SimpleNamespace(DPTForDepthEstimation=FakeDepth, DPTImageProcessor=FakeProcessor)}
        with patch("app.staging.importlib.util.find_spec", return_value=True), patch.dict(sys.modules, modules):
            engine._load()
        self.assertTrue(engine.loaded)
        self.assertEqual(pipe.device, "mps")
        engine._load()  # already loaded
        self.assertEqual(engine._depth(image((16, 16))).size, (16, 16))

    def test_loader_model_failure(self):
        engine = StageEngine(Settings())
        class Fail:
            @classmethod
            def from_pretrained(cls, *args, **kwargs): raise OSError("weights missing")
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)), float16="f16")
        modules = {"torch": fake_torch, "diffusers": types.SimpleNamespace(ControlNetModel=Fail,
            StableDiffusionControlNetInpaintPipeline=Fail), "transformers": types.SimpleNamespace(
            DPTForDepthEstimation=Fail, DPTImageProcessor=Fail)}
        with patch("app.staging.importlib.util.find_spec", return_value=True), patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(StagingError, "weights missing"):
                engine._load()

    def test_reference_adapter_and_staging(self):
        engine = StageEngine(Settings(generation_side=128))
        engine._pipe = FakePipe()
        engine._torch = types.SimpleNamespace(Generator=lambda device: types.SimpleNamespace(manual_seed=lambda seed: seed))
        engine._depth = lambda room: room
        room = image()
        mask = Image.new("L", room.size)
        mask.paste(255, (50, 40, 110, 100))
        reference = image((64, 64))
        staged = engine.stage(room, reference, mask, StageOptions(style="coastal", seed=12))
        self.assertEqual(staged.size, room.size)
        self.assertEqual(staged.getpixel((0, 0)), room.getpixel((0, 0)))
        self.assertIn("coastal", engine._pipe.calls[0]["prompt"])
        self.assertIs(engine._pipe.calls[0]["ip_adapter_image"], reference)
        self.assertEqual(engine._pipe.adapter_scale, .5)
        engine.stage(room)
        self.assertTrue(engine._pipe.unloaded)
        self.assertNotIn("ip_adapter_image", engine._pipe.calls[1])

    def test_reference_adapter_failure(self):
        engine = StageEngine(Settings())
        engine._pipe = FakePipe()
        engine._pipe.load_ip_adapter = Mock(side_effect=OSError("adapter missing"))
        with self.assertRaisesRegex(StagingError, "adapter missing"):
            engine._set_reference(image(), .5)


if __name__ == "__main__":
    unittest.main()
