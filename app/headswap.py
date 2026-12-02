"""Generative head swap: redraw the whole head (hair, beard, head shape) of the
target person as the source person, lit by the target scene.

The pipeline around the model is model-agnostic:
  1. find the target face and cut a square crop around the whole head
  2. build an inpainting mask: the target's head (face + hair + ears, from
     face parsing) grown generously so a different hairstyle/beard fits
  3. the generative backend redraws the masked head from the source photo
  4. paste the crop back with a feathered edge
  5. identity lock (optional): run the regular face swap + restorer over the
     new head so the likeness is exact, since diffusion models drift
The backend (which diffusion model, on which GPU) lives in generative.py.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .blend import BlendOptions
from .face_models import PARSER_HEAD_CLASSES, ffhq_matrix
from .swapper import FaceSwapper, SwapError, SwapOptions, SwapResult

log = logging.getLogger("fastswap")


@dataclass
class HeadSwapOptions:
    source_index: int = 0
    target_index: int = 0
    prompt: str = ""  # optional extra description, e.g. "short curly hair, trimmed beard"
    steps: int = 28
    guidance: float = 3.5
    seed: int | None = None
    gen_size: int = 1024  # resolution the head crop is generated at
    mask_grow: float = 0.12  # extra room around the old head, as a fraction of crop size
    identity_lock: bool = True
    identity_restorer: str = "auto"
    extra: dict = field(default_factory=dict)  # backend-specific knobs


@dataclass
class HeadRegion:
    x0: int
    y0: int
    size: int  # square crop side in target pixels
    crop: np.ndarray
    mask: np.ndarray  # float 0..1, crop-sized


def head_region(target: np.ndarray, face, parser, grow: float) -> HeadRegion:
    """Square crop around the whole head plus an inpainting mask for it."""
    H, W = target.shape[:2]
    x1, y1, x2, y2 = face.bbox
    fw, fh = x2 - x1, y2 - y1
    side = int(max(fw, fh) * 2.6)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - fh * 0.15  # hair sits above the face
    x0 = int(np.clip(cx - side / 2, 0, max(W - side, 0)))
    y0 = int(np.clip(cy - side / 2, 0, max(H - side, 0)))
    side = min(side, W - x0, H - y0)
    crop = target[y0:y0 + side, x0:x0 + side]
    kps = face.kps - np.array([x0, y0], np.float32)

    mask = np.zeros((side, side), np.float32)
    if parser is not None and parser.available:
        A = ffhq_matrix(kps, 512, zoom=0.6)
        aligned = cv2.warpAffine(crop, A, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        m = parser(aligned, PARSER_HEAD_CLASSES)
        mask = cv2.warpAffine(m, cv2.invertAffineTransform(A), (side, side))
    # Always include an ellipse around the face so the head is covered even if parsing misses.
    ell = np.zeros_like(mask)
    c = (int((x1 + x2) / 2 - x0), int((y1 + y2) / 2 - y0 - fh * 0.1))
    cv2.ellipse(ell, c, (int(fw * 0.75), int(fh * 0.9)), 0, 0, 360, 1.0, -1)
    mask = np.maximum(mask, ell)
    k = max(3, int(side * grow)) | 1
    mask = cv2.dilate((mask > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return HeadRegion(x0, y0, side, crop, mask.astype(np.float32))


def align_to(reference: np.ndarray, generated: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Generative models can shift or rescale the scene slightly. Re-align the output to the
    original crop using features outside the head (background, clothes), which should match."""
    g1 = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(generated, cv2.COLOR_BGR2GRAY)
    keep = (cv2.dilate((mask > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0).astype(np.uint8) * 255
    orb = cv2.ORB_create(3000)
    k1, d1 = orb.detectAndCompute(g1, keep)
    k2, d2 = orb.detectAndCompute(g2, keep)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return generated
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 12:
        return generated
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    M, inliers = cv2.estimateAffinePartial2D(p2, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inliers is None or inliers.sum() < 10:
        return generated
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if not 0.85 < scale < 1.15 or np.abs(M[:, 2]).max() > reference.shape[0] * 0.15:
        return generated  # implausible, keep as is
    h, w = reference.shape[:2]
    return cv2.warpAffine(generated, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def paste_back(target: np.ndarray, r: HeadRegion, generated: np.ndarray) -> np.ndarray:
    gen = cv2.resize(generated, (r.size, r.size), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(r.mask, (0, 0), max(2.0, r.size * 0.015))[..., None]
    out = target.copy()
    out[r.y0:r.y0 + r.size, r.x0:r.x0 + r.size] = (
        a * gen.astype(np.float32) + (1 - a) * r.crop.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)
    return out


class HeadSwapper:
    def __init__(self, swapper: FaceSwapper, backend):
        self.swapper = swapper
        self.backend = backend

    @property
    def available(self) -> bool:
        return self.backend is not None and self.backend.available

    def swap(self, source: np.ndarray, target: np.ndarray, opts: HeadSwapOptions) -> SwapResult:
        if not self.available:
            raise SwapError("Head swap needs a generative model. See README, 'Head swap mode'.")
        src_faces = self.swapper._faces(source)
        tgt_faces = self.swapper._faces(target)
        if not src_faces:
            raise SwapError("No face found in the source image.")
        if not tgt_faces:
            raise SwapError("No face found in the target image.")
        if not 0 <= opts.source_index < len(src_faces):
            raise SwapError(f"Source face index {opts.source_index} is out of range (found {len(src_faces)}).")
        if not 0 <= opts.target_index < len(tgt_faces):
            raise SwapError(f"Head swap replaces one face at a time; pick a target face (found {len(tgt_faces)}).")
        face = tgt_faces[opts.target_index]
        src_face = src_faces[opts.source_index]

        r = head_region(target, face, self.swapper.parser, opts.mask_grow)
        n = opts.gen_size
        crop_n = cv2.resize(r.crop, (n, n), interpolation=cv2.INTER_CUBIC if r.size < n else cv2.INTER_AREA)
        mask_n = cv2.resize(r.mask, (n, n), interpolation=cv2.INTER_NEAREST)
        # A tight, upright view of the source head (face, hair, beard) for the model.
        sr = head_region(source, src_face, None, 0.0)
        source_head = cv2.resize(sr.crop, (n, n), interpolation=cv2.INTER_CUBIC if sr.size < n else cv2.INTER_AREA)
        generated = self.backend.generate(source=source_head, target_crop=crop_n, mask=mask_n, opts=opts)
        if generated.shape[:2] != crop_n.shape[:2]:
            generated = cv2.resize(generated, (n, n), interpolation=cv2.INTER_CUBIC)
        generated = align_to(crop_n, generated, mask_n)
        result = paste_back(target, r, generated)

        warnings: list[str] = []
        if opts.identity_lock:
            new_faces = self.swapper._faces(result)
            if new_faces:
                idx = int(np.argmin([np.abs(f.bbox - face.bbox).sum() for f in new_faces]))
                locked = self.swapper.swap(
                    source, result,
                    SwapOptions(
                        source_index=opts.source_index, target_index=idx, swap_resolution=512,
                        restorer=opts.identity_restorer,
                        blend=BlendOptions(lighting=0.9, restore_strength=0.7),
                    ),
                )
                result = locked.image
            else:
                warnings.append("The generated head has no detectable face, so identity lock was skipped. Try another seed.")
        return SwapResult(result, warnings)
