"""Put a generated face back into the target photo so it matches its surroundings.

Steps, in order (each one optional):
  1. warp the swap model's aligned output into the photo (cubic, in a crop)
  2. face restoration (GPEN / GFPGAN / CodeFormer) to recover fine detail. The
     restorer is fed straight from the swap model's output (one resample), not
     from the photo-resolution paste, so small faces keep the swap's full detail
  3. mask: face parsing (skin, eyes, brows, nose, lips) x occlusion (hands,
     objects) x the area the model actually generated; landmark hull fallback
  4. tone: LAB mean/std matching; black-and-white targets become greyscale
  5. lighting: the target's large-scale shading (shadows, light direction) is
     transferred while the new face keeps its own fine detail
  6. sharpness: if the new face is clearly sharper than the target photo, blur it
     just enough to match the photo's focus (never below it)
  6b. sharpen: unsharp mask on the face's luminance, capped at the photo's
     level of detail while focus matching is on
  7. grain: add noise to match the photo's sensor/film grain
  8. composite: feathered alpha or Poisson blending
Everything happens in a crop around the face, so large photos stay fast.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .face_models import FaceParser, Occluder, Restorer, ffhq_matrix

log = logging.getLogger("fastswap")

BLEND_MODES = ("feather", "poisson")


@dataclass
class BlendOptions:
    mode: str = "feather"
    color_match: bool = True
    lighting: float = 0.8  # 0 = off, 1 = full shading transfer
    sharpness_match: bool = True
    grain_match: bool = True
    feather: float = 1.0
    restore_strength: float = 1.0
    sharpen: float = 0.3  # 0 = off, 1 = strong unsharp mask on the new face
    seed: int | None = 0


@dataclass
class Helpers:
    restorer: Restorer | None = None
    parser: FaceParser | None = None
    occluder: Occluder | None = None


@dataclass
class Region:
    """Everything about one face, in crop coordinates."""

    x0: int
    y0: int
    crop: np.ndarray  # original target pixels
    fake: np.ndarray  # generated face warped into the crop
    valid: np.ndarray  # uint8, where `fake` holds generated pixels
    kps: np.ndarray
    landmarks: np.ndarray | None
    bbox: np.ndarray
    # The swap model's own output and the crop -> aligned matrix, so later steps
    # can resample from it directly instead of from the photo-resolution paste.
    fake_aligned: np.ndarray | None = None
    to_aligned: np.ndarray | None = None
    face_size: float = field(init=False)

    def __post_init__(self):
        w, h = self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]
        self.face_size = float(np.sqrt(max(w * h, 1.0)))


# ---------------------------------------------------------------- geometry
def make_region(target: np.ndarray, fake_aligned: np.ndarray, M: np.ndarray, face) -> Region | None:
    H, W = target.shape[:2]
    size = fake_aligned.shape[0]
    IM = cv2.invertAffineTransform(M)
    corners = np.array([[0, 0, 1], [size, 0, 1], [0, size, 1], [size, size, 1]], np.float32) @ IM.T
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    pad = int(0.25 * max(x1 - x0, y1 - y0))
    x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    IM[:, 2] -= (x0, y0)
    cw, ch = x1 - x0, y1 - y0
    fake = cv2.warpAffine(fake_aligned, IM, (cw, ch), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.full((size, size), 255, np.uint8), IM, (cw, ch), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=max(2, size // 64))
    off = np.array([x0, y0], np.float32)
    lm = getattr(face, "landmark_2d_106", None)
    to_aligned = M.astype(np.float64).copy()
    to_aligned[:, 2] += to_aligned[:, :2] @ off  # crop coords -> aligned coords
    return Region(
        x0=x0, y0=y0, crop=target[y0:y1, x0:x1], fake=fake, valid=valid,
        kps=face.kps - off, landmarks=None if lm is None else lm - off,
        bbox=face.bbox - np.concatenate([off, off]),
        fake_aligned=fake_aligned, to_aligned=to_aligned,
    )


def _to_aligned(img: np.ndarray, A: np.ndarray, size=512) -> np.ndarray:
    return cv2.warpAffine(img, A, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _from_aligned(img: np.ndarray, A: np.ndarray, shape) -> np.ndarray:
    return cv2.warpAffine(img, cv2.invertAffineTransform(A), (shape[1], shape[0]), flags=cv2.INTER_CUBIC)


def _compose(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """2x3 affine equal to applying `inner`, then `outer`."""
    o = np.vstack([outer, [0, 0, 1]])
    i = np.vstack([inner, [0, 0, 1]])
    return (o @ i)[:2]


# ---------------------------------------------------------------- restore
def _restorer_input(r: Region, A: np.ndarray, n: int) -> np.ndarray:
    """The swapped face in the restorer's aligned frame.

    The generated pixels are resampled once, straight from the swap model's
    output, instead of going swap output -> photo crop -> restorer frame. For a
    face smaller than the swap resolution the old route threw away detail at
    the photo crop step (e.g. 256 px of swap detail squeezed into 110 px, then
    blown back up to 512 for the restorer)."""
    background = _to_aligned(r.crop, A, n)
    if r.fake_aligned is None or r.to_aligned is None:
        fake = _to_aligned(r.fake, A, n)
        valid = _to_aligned(r.valid, A, n)
    else:
        # restorer frame -> crop -> swap frame
        B = _compose(r.to_aligned, cv2.invertAffineTransform(A))
        flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        fake = cv2.warpAffine(r.fake_aligned, B, (n, n), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        s = r.fake_aligned.shape[0]
        valid = cv2.warpAffine(np.full((s, s), 255, np.uint8), B, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        valid = cv2.erode(valid, np.ones((3, 3), np.uint8), iterations=max(2, n // 128))
    return np.where(valid[..., None] > 0, fake, background)


def restore(r: Region, restorer: Restorer, strength: float) -> None:
    n = restorer.size
    A = ffhq_matrix(r.kps, n)
    restored = _from_aligned(restorer(_restorer_input(r, A, n)), A, r.crop.shape)
    inside = _from_aligned(np.full((n, n), 1.0, np.float32), A, r.crop.shape)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8), iterations=4)[..., None] * strength
    r.fake = (inside * restored + (1 - inside) * r.fake).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- mask
MIN_MODEL_COVERAGE = 0.6  # a mask model covering less of the face outline than this is distrusted

def _hull_mask(r: Region) -> np.ndarray:
    mask = np.zeros(r.crop.shape[:2], np.uint8)
    if r.landmarks is not None:
        pts = r.landmarks.astype(np.float32)
        x, y, w, h = cv2.boundingRect(pts)
        top = pts[pts[:, 1] < y + h * 0.35].copy()
        top[:, 1] -= h * 0.10  # reach above the brows
        cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate([pts, top])).astype(np.int32), 255)
    else:
        x1, y1, x2, y2 = r.bbox
        cv2.ellipse(mask, (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                    (int((x2 - x1) * 0.45), int((y2 - y1) * 0.55)), 0, 0, 360, 255, -1)
    return mask.astype(np.float32) / 255


def face_mask(r: Region, helpers: Helpers) -> np.ndarray:
    """Soft-edged 0..1 mask of where the new face should show.

    The face parser and the occluder model each say where the face is. If one of them
    fails on a photo (odd angle, strong shadow, heavy blur) it can wipe out most of the
    face and leave only fragments such as the eyes or the jawline, which looks like a
    partial swap. So each model is checked against the landmark hull and ignored when
    it covers too little of it."""
    hull = _hull_mask(r)
    hull_area = max(float(hull.sum()), 1.0)
    models = [(n, m) for n, m in (("face parser", helpers.parser), ("occluder", helpers.occluder))
              if m is not None and m.available]
    used_parser = False
    mask = np.ones_like(hull)
    if models:
        A = ffhq_matrix(r.kps)
        aligned_target = _to_aligned(r.crop, A)
        for name, model in models:
            m = _from_aligned(model(aligned_target), A, r.crop.shape).clip(0, 1)
            coverage = float(((m > 0.5) * hull).sum()) / hull_area
            if coverage < MIN_MODEL_COVERAGE:
                log.warning("%s covers only %.0f%% of the face outline, ignoring it for this face", name, coverage * 100)
                continue
            used_parser |= model is helpers.parser
            mask = mask * m
    if not used_parser:
        mask = mask * hull
    # Clean up small specks, then stay inside the generated area.
    mask = cv2.morphologyEx((mask > 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if float((mask * hull).sum()) / hull_area < MIN_MODEL_COVERAGE:
        mask = (hull > 0.5).astype(np.uint8)  # still too fragmentary: use the plain outline
    return (mask * (r.valid > 0)).astype(np.float32)


# ---------------------------------------------------------------- tone & light
def _masked_blur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that only averages pixels inside m (normalised convolution)."""
    num = cv2.GaussianBlur(x * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    return num / np.maximum(den, 1e-3)


def is_greyscale(img: np.ndarray, m: np.ndarray) -> bool:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = m > 0
    return sel.any() and float(lab[..., 1][sel].std() + lab[..., 2][sel].std()) < 3.0


def match_tone(r: Region, m: np.ndarray, lighting: float) -> None:
    sel = m > 0
    if sel.sum() < 64:
        return
    f = cv2.cvtColor(r.fake, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(r.crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    grey = is_greyscale(r.crop, m)
    for c in range(3):
        fm, fs = f[..., c][sel].mean(), f[..., c][sel].std() + 1e-6
        tm, ts = t[..., c][sel].mean(), t[..., c][sel].std() + 1e-6
        lo, hi = (0.7, 1.4) if c == 0 else (0.0, 1.5)
        f[..., c] = (f[..., c] - fm) * float(np.clip(ts / fs, lo, hi)) + tm
    if lighting > 0:
        # Replace the face's large-scale shading with the target's, keep fine detail.
        sigma = max(2.0, r.face_size * 0.08)
        mf = m.astype(np.float32)
        for c in (0,) if grey else (0, 1, 2):
            low_f = _masked_blur(f[..., c], mf, sigma)
            low_t = _masked_blur(t[..., c], mf, sigma)
            f[..., c] += lighting * (low_t - low_f)
    if grey:  # black-and-white / sepia: take the target's exact tint
        f[..., 1] = t[..., 1][sel].mean()
        f[..., 2] = t[..., 2][sel].mean()
    r.fake = cv2.cvtColor(f.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- focus & grain
def _unsharp(img: np.ndarray, m: np.ndarray, sigma: float, gain: float) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    detail = L - cv2.GaussianBlur(L, (0, 0), sigma)
    detail = np.sign(detail) * np.maximum(np.abs(detail) - 1.0, 0)  # ignore tiny (noise) differences
    weight = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 2.0)
    lab[..., 0] = L + gain * detail * weight
    out = cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.where(weight[..., None] > 1e-3, out, img)  # skip the LAB round-trip outside the face


def sharpen(r: Region, m: np.ndarray, amount: float, limit_to_photo: bool = True) -> None:
    """Unsharp mask on the face's luminance only (no colour fringes). The radius
    follows the face size so it lifts pores, lashes and stubble rather than
    outlining features; a small threshold keeps flat skin from getting noisy.

    With `limit_to_photo` the amount is reduced (bisection) so the face ends up
    no crisper than the target photo allows (see match_sharpness): a soft face in
    a sharp photo is lifted to the photo's level, a face in a soft photo is not
    over-sharpened into looking pasted on."""
    if amount <= 0 or not (m > 0).any():
        return
    sigma = float(np.clip(r.face_size / 250.0, 0.7, 2.0))
    gain = 1.5 * amount
    out = _unsharp(r.fake, m, sigma, gain)
    if limit_to_photo:
        sel = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=3) > 0
        if sel.sum() >= 64:
            goal = max(_band_energy(r.crop, sel) * SHARPNESS_TOLERANCE, _band_energy(r.fake, sel))
            if _band_energy(out, sel) > goal:
                lo, hi, out = 0.0, gain, r.fake
                for _ in range(6):
                    mid = (lo + hi) / 2
                    cand = _unsharp(r.fake, m, sigma, mid)
                    if _band_energy(cand, sel) <= goal:
                        out, lo = cand, mid
                    else:
                        hi = mid
    r.fake = out


def _band_energy(img: np.ndarray, sel: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 2.0)
    return float(band[sel].std())


SHARPNESS_TOLERANCE = 1.15  # a face up to this much crisper than the photo is left alone


def match_sharpness(r: Region, m: np.ndarray) -> None:
    """Blur the new face only if it is clearly sharper than the target photo, and
    then only as much as needed to land on the photo's own level (bisection on
    the blur radius), never softer than the photo."""
    sel = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=3) > 0
    if sel.sum() < 64:
        return
    target = _band_energy(r.crop, sel)
    if _band_energy(r.fake, sel) <= target * SHARPNESS_TOLERANCE:
        return
    goal = target * SHARPNESS_TOLERANCE
    lo, hi = 0.0, 3.0
    best = cv2.GaussianBlur(r.fake, (0, 0), hi)
    for _ in range(8):
        mid = (lo + hi) / 2
        cand = cv2.GaussianBlur(r.fake, (0, 0), mid)
        if _band_energy(cand, sel) <= goal:
            best, hi = cand, mid  # soft enough: try less blur
        else:
            lo = mid
    r.fake = best


def _noise_level(img: np.ndarray, sel: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float((g - cv2.GaussianBlur(g, (0, 0), 1.0))[sel].std())


def match_grain(r: Region, m: np.ndarray, seed: int | None) -> None:
    sel = m > 0
    if not sel.any():
        return
    missing = _noise_level(r.crop, sel) ** 2 - _noise_level(r.fake, sel) ** 2
    if missing <= 0.25:
        return
    noise = np.random.default_rng(seed).normal(0, np.sqrt(missing), r.fake.shape[:2]).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.5)[..., None]
    r.fake = (r.fake.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- composite
def composite(r: Region, m: np.ndarray, opts: BlendOptions) -> np.ndarray:
    hard = (m > 0).astype(np.uint8) * 255
    if opts.mode == "poisson":
        try:
            ys, xs = np.where(hard > 0)
            center = (int((xs.min() + xs.max()) / 2), int((ys.min() + ys.max()) / 2))
            border = np.zeros_like(hard)
            border[2:-2, 2:-2] = 255
            cloned = cv2.seamlessClone(r.fake, r.crop, cv2.bitwise_and(hard, border), center, cv2.NORMAL_CLONE)
            sigma = max(1.0, r.face_size * 0.015)
            core = cv2.erode(hard, np.ones((3, 3), np.uint8), iterations=max(1, int(sigma)))
            a = cv2.GaussianBlur(core, (0, 0), sigma).astype(np.float32)[..., None] / 255
            return (a * cloned + (1 - a) * r.crop).astype(np.uint8)
        except cv2.error:
            pass
    # Pull the edge in by ~1 sigma, then blur, so the fade stays inside the face.
    sigma = max(1.0, r.face_size * 0.025 * opts.feather)
    core = cv2.erode(hard, np.ones((3, 3), np.uint8), iterations=max(1, int(sigma)))
    a = cv2.GaussianBlur(core, (0, 0), sigma).astype(np.float32) / 255
    a = (a * (r.valid > 0))[..., None]
    return (a * r.fake.astype(np.float32) + (1 - a) * r.crop.astype(np.float32)).clip(0, 255).astype(np.uint8)


def blend_face(
    target: np.ndarray,
    fake_aligned: np.ndarray,
    M: np.ndarray,
    face,
    opts: BlendOptions | None = None,
    helpers: Helpers | None = None,
) -> np.ndarray:
    """Return a copy of `target` with the generated face blended in.

    `fake_aligned` is the swap model output (any size), `M` the matrix that
    aligned the target face into it.
    """
    opts = opts or BlendOptions()
    helpers = helpers or Helpers()
    r = make_region(target, fake_aligned, M, face)
    if r is None:
        return target
    if helpers.restorer is not None and helpers.restorer.available and opts.restore_strength > 0:
        restore(r, helpers.restorer, opts.restore_strength)
    m = face_mask(r, helpers)
    if m.max() == 0:
        return target
    if opts.color_match:
        match_tone(r, m, opts.lighting)
    if opts.sharpness_match:
        match_sharpness(r, m)
    if opts.sharpen > 0:
        sharpen(r, m, opts.sharpen, limit_to_photo=opts.sharpness_match)
    if opts.grain_match:
        match_grain(r, m, opts.seed)
    out = target.copy()
    h, w = r.crop.shape[:2]
    out[r.y0:r.y0 + h, r.x0:r.x0 + w] = composite(r, m, opts)
    return out
