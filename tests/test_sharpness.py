"""Tests for the sharpness-related steps (no model weights needed)."""
import types

import cv2
import numpy as np

from app import blend as B
from app.face_models import ffhq_matrix
from app.swapper import AUTO_RESTORER_ORDER, FaceSwapper


def detail(img, sel=None):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    return float(band.std() if sel is None else band[sel].std())


def small_face_region(fake_aligned):
    """A ~100 px face in a photo, with a 256 px swap output for it."""
    target = np.full((300, 300, 3), 128, np.uint8)
    kps = np.array([[130, 140], [170, 140], [150, 160], [135, 180], [165, 180]], np.float32)
    # photo -> swap frame: a 2.5x zoom around the face
    M = np.array([[2.5, 0, -250], [0, 2.5, -250]], np.float64)
    face = types.SimpleNamespace(kps=kps, bbox=np.array([110, 110, 190, 210], np.float32), landmark_2d_106=None)
    return B.make_region(target, fake_aligned, M, face)


def test_restorer_gets_the_swap_detail_not_the_photo_paste():
    rng = np.random.default_rng(0)
    fake_aligned = rng.integers(40, 220, (256, 256, 3)).astype(np.uint8)
    r = small_face_region(fake_aligned)
    A = ffhq_matrix(r.kps, 512)
    direct = B._restorer_input(r, A, 512)
    r.fake_aligned = None  # the old route: photo-resolution paste, then blown back up
    via_photo = B._restorer_input(r, A, 512)
    inner = np.zeros((512, 512), bool)
    inner[200:330, 180:330] = True
    assert detail(direct, inner) > 1.5 * detail(via_photo, inner)


def test_region_matrix_maps_crop_to_swap_frame():
    fake_aligned = np.zeros((256, 256, 3), np.uint8)
    r = small_face_region(fake_aligned)
    p_img = np.array([150.0, 150.0])
    p_crop = p_img - (r.x0, r.y0)
    assert np.allclose(r.to_aligned[:, :2] @ p_crop + r.to_aligned[:, 2], [125, 125])


def _region_with(fake, crop):
    valid = np.full(crop.shape[:2], 255, np.uint8)
    kps = np.array([[45, 50], [75, 50], [60, 65], [48, 80], [72, 80]], np.float32)
    return B.Region(0, 0, crop, fake, valid, kps, None, np.array([30, 25, 90, 105], np.float32))


def _mask():
    m = np.zeros((120, 120), np.float32)
    cv2.ellipse(m, (60, 65), (25, 35), 0, 0, 360, 1, -1)
    return m


def test_focus_match_does_not_blur_below_the_photo():
    rng = np.random.default_rng(1)
    sharp = rng.integers(60, 200, (120, 120, 3)).astype(np.uint8)
    r = _region_with(sharp.copy(), cv2.GaussianBlur(sharp, (0, 0), 1.0))
    sel = cv2.erode(_mask(), np.ones((3, 3), np.uint8), iterations=3) > 0
    photo = B._band_energy(r.crop, sel)
    B.match_sharpness(r, _mask())
    after = B._band_energy(r.fake, sel)
    assert photo * 0.97 <= after <= photo * B.SHARPNESS_TOLERANCE * 1.02


def test_sharpen_lifts_a_soft_face_in_a_sharp_photo():
    rng = np.random.default_rng(2)
    sharp = rng.integers(60, 200, (120, 120, 3)).astype(np.uint8)
    r = _region_with(cv2.GaussianBlur(sharp, (0, 0), 1.2), sharp)
    before = detail(r.fake, _mask() > 0)
    B.sharpen(r, _mask(), 1.0)
    assert detail(r.fake, _mask() > 0) > 1.2 * before


def test_sharpen_is_capped_by_a_soft_photo():
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.integers(60, 200, (120, 120, 3)).astype(np.uint8), (0, 0), 1.0)
    r = _region_with(base.copy(), base.copy())
    sel = cv2.erode(_mask(), np.ones((3, 3), np.uint8), iterations=3) > 0
    B.sharpen(r, _mask(), 1.0)
    assert B._band_energy(r.fake, sel) <= B._band_energy(r.crop, sel) * B.SHARPNESS_TOLERANCE * 1.01
    free = _region_with(base.copy(), base.copy())
    B.sharpen(free, _mask(), 1.0, limit_to_photo=False)
    assert B._band_energy(free.fake, sel) > B._band_energy(r.fake, sel)


def test_sharpen_leaves_outside_the_face_alone():
    rng = np.random.default_rng(4)
    img = rng.integers(60, 200, (120, 120, 3)).astype(np.uint8)
    r = _region_with(img.copy(), img.copy())
    B.sharpen(r, _mask(), 1.0, limit_to_photo=False)
    assert np.array_equal(r.fake[:5, :5], img[:5, :5])


def test_auto_resolution_follows_face_size():
    def face(scale):
        kps = np.array([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.5, 92.4], [70.7, 92.2]], np.float32) * scale
        return types.SimpleNamespace(kps=kps)

    assert FaceSwapper.auto_resolution(face(1.0)) == 256  # ~100 px face
    assert FaceSwapper.auto_resolution(face(4.0)) == 512  # ~400 px face


def test_auto_restorer_prefers_gpen():
    assert AUTO_RESTORER_ORDER[0] == "gpen_1024"
    assert AUTO_RESTORER_ORDER.index("gfpgan") < AUTO_RESTORER_ORDER.index("codeformer")
