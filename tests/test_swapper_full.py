# Comprehensive tests for fast-swap

import numpy as np
import pytest
from unittest import mock

# Import the modules under test
from app.swapper import (
    DetectedFace,
    SwapOptions,
    FaceSwapper,
    SwapResult,
    decode_image,
    encode_image,
    SwapError,
)


# Helper to create a dummy image (RGB) as numpy array
def dummy_image(width=200, height=200, color=(0, 255, 0)):
    img = np.full((height, width, 3), color, dtype=np.uint8)
    return img

# ---------------------------------------------------------------------------
# Basic dataclass behaviour
# ---------------------------------------------------------------------------

def test_detectedface_as_dict():
    df = DetectedFace(
        index=1,
        bbox=[0.0, 10.0, 100.0, 110.0],
        score=0.99,
        gender="male",
        age=30,
        pose=[0.0, 0.0, 0.0],
    )
    d = df.as_dict()
    assert d["index"] == 1
    assert d["bbox"] == [0.0, 10.0, 100.0, 110.0]
    assert d["score"] == 0.99
    assert d["gender"] == "male"
    assert d["age"] == 30
    assert d["pose"] == [0.0, 0.0, 0.0]

def test_swapoptions_defaults():
    opts = SwapOptions()
    assert opts.source_index == 0
    assert opts.target_index == -1
    assert opts.swap_resolution == 128
    assert opts.restorer == "none"
    # BlendOptions is defined in app.blend – we just check it exists
    assert hasattr(opts, "blend")

# ---------------------------------------------------------------------------
# FaceSwapper warning generation – isolated from heavy model loading
# ---------------------------------------------------------------------------

def test_warnings_small_source_face():
    # Create a minimal FaceSwapper instance without loading heavy models.
    # We'll monkeypatch the internal methods that would otherwise access InsightFace.
    settings_mock = mock.Mock()
    settings_mock.providers = []
    settings_mock.models_dir = ""
    settings_mock.restorer_models = {}
    settings_mock.parser_model = ""
    settings_mock.occluder_model = ""
    settings_mock.detector_pack = ""
    settings_mock.det_size = 112
    settings_mock.swapper_path = ""
    settings_mock.codeformer_fidelity = 0.5
    # Instantiate FaceSwapper – it will not attempt to load because we will replace methods later.
    swapper = FaceSwapper(settings_mock)

    src = DetectedFace(index=0, bbox=[0, 0, 80, 80], score=1.0, gender=None, age=None)
    # target faces list with one large face to trigger size warning logic
    tgt = [DetectedFace(index=0, bbox=[0, 0, 300, 300], score=1.0, gender=None, age=None)]
    warns = swapper._warnings(src, tgt, size=256, numbers=[1])
    # Expect warning about small source face (<90px)
    assert any("source face is small" in w.lower() for w in warns)
    # Expect warning about target face being larger than swap resolution
    assert any("compare swap resolution" in w.lower() for w in warns)

# ---------------------------------------------------------------------------
# Encode / decode image round‑trip
# ---------------------------------------------------------------------------

def test_decode_image_resizes():
    # Encode a dummy PNG using encode_image, then decode with max_side smaller than original.
    img = dummy_image(400, 200)
    data = encode_image(img, fmt="png")
    decoded = decode_image(data, max_side=100)
    # The max dimension should now be <= 100
    assert max(decoded.shape[:2]) <= 100

def test_encode_image_png_and_jpeg():
    img = dummy_image(10, 10)
    png_bytes = encode_image(img, fmt="png")
    jpeg_bytes = encode_image(img, fmt="jpeg")
    # Both should be non‑empty and contain the correct format signatures
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert jpeg_bytes[:2] == b"\xff\xd8"

# ---------------------------------------------------------------------------
# Swap method – heavy parts are mocked so we can exercise the control flow.
# ---------------------------------------------------------------------------

def test_swap_basic_flow(monkeypatch):
    settings_mock = mock.Mock()
    settings_mock.providers = []
    settings_mock.models_dir = ""
    settings_mock.restorer_models = {}
    settings_mock.parser_model = ""
    settings_mock.occluder_model = ""
    settings_mock.detector_pack = ""
    settings_mock.det_size = 112
    settings_mock.swapper_path = ""
    settings_mock.codeformer_fidelity = 0.5

    swapper = FaceSwapper(settings_mock)

    # Mock the heavy methods used inside swap()
    dummy_src_face = DetectedFace(index=0, bbox=[0, 0, 120, 120], score=1.0, gender=None, age=None)
    dummy_tgt_face = DetectedFace(index=0, bbox=[0, 0, 120, 120], score=1.0, gender=None, age=None)

    monkeypatch.setattr(swapper, "_faces", lambda img: [dummy_src_face] if img.shape[0] == 100 else [dummy_tgt_face])
    # Mock _swap_aligned to return a coloured square and an identity affine matrix
    monkeypatch.setattr(swapper, "_swap_aligned", lambda img, face, src, size: (np.full_like(img, 255), np.eye(2, 3)))
    # Mock the blend_face function to simply overlay the fake image
    monkeypatch.setattr("app.swapper.blend_face", lambda target, fake, M, face, blend, helpers: fake)

    src_img = dummy_image(100, 100, color=(10, 20, 30))
    tgt_img = dummy_image(100, 100, color=(40, 50, 60))

    result = swapper.swap(src_img, tgt_img, SwapOptions())
    assert isinstance(result, SwapResult)
    # The result image should be the fake (all 255) because our mocked blend returns it
    assert np.all(result.image == 255)
    # Warnings list should be empty for the geometry we used
    assert result.warnings == []


def test_swap_does_not_preprocess_aligned_face(monkeypatch):
    settings_mock = mock.Mock()
    settings_mock.providers = []
    settings_mock.restorer_models = {}
    settings_mock.parser_model = ""
    settings_mock.occluder_model = ""
    settings_mock.codeformer_fidelity = 0.5
    swapper = FaceSwapper(settings_mock)
    face = DetectedFace(0, [20, 20, 120, 120], 1.0, None, None)
    monkeypatch.setattr(swapper, "_faces", lambda img: [face])
    monkeypatch.setattr(swapper, "_pick_restorer", lambda name: None)
    fake = np.zeros((128, 128, 3), np.uint8)
    fake[:, :64] = (25, 80, 170)
    fake[:, 64:] = (140, 200, 245)
    monkeypatch.setattr(swapper, "_swap_aligned", lambda *args: (fake.copy(), np.eye(2, 3)))
    seen = []

    def capture(target, aligned, M, face, blend, helpers):
        seen.append(aligned.copy())
        return target

    monkeypatch.setattr("app.swapper.blend_face", capture)
    swapper.swap(dummy_image(), dummy_image(color=(90, 90, 90)))
    assert len(seen) == 1
    assert np.array_equal(seen[0], fake)

# ---------------------------------------------------------------------------
# Error paths – ensure proper exceptions are raised
# ---------------------------------------------------------------------------

def test_swap_no_source_face(monkeypatch):
    settings_mock = mock.Mock()
    settings_mock.providers = []
    settings_mock.models_dir = ""
    settings_mock.restorer_models = {}
    settings_mock.parser_model = ""
    settings_mock.occluder_model = ""
    settings_mock.detector_pack = ""
    settings_mock.det_size = 112
    settings_mock.swapper_path = ""
    settings_mock.codeformer_fidelity = 0.5
    swapper = FaceSwapper(settings_mock)
    monkeypatch.setattr(swapper, "_faces", lambda img: [])
    with pytest.raises(SwapError, match="No face found in the source image"):
        swapper.swap(dummy_image(10, 10), dummy_image(10, 10))

def test_swap_invalid_blend_mode(monkeypatch):
    settings_mock = mock.Mock()
    settings_mock.providers = []
    settings_mock.models_dir = ""
    settings_mock.restorer_models = {}
    settings_mock.parser_model = ""
    settings_mock.occluder_model = ""
    settings_mock.detector_pack = ""
    settings_mock.det_size = 112
    settings_mock.swapper_path = ""
    settings_mock.codeformer_fidelity = 0.5
    swapper = FaceSwapper(settings_mock)
    # Provide at least one face so we get past the detection step
    dummy_face = DetectedFace(index=0, bbox=[0, 0, 120, 120], score=1.0, gender=None, age=None)
    monkeypatch.setattr(swapper, "_faces", lambda img: [dummy_face])
    opts = SwapOptions()
    opts.blend.mode = "nonexistent"
    with pytest.raises(SwapError, match="Unknown blend mode"):
        swapper.swap(dummy_image(10, 10), dummy_image(10, 10), opts)
