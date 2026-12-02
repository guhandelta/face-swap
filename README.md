# Fast Swap

A FastAPI app that puts the face from one photo onto the faces in another, with a small drag-and-drop web UI.

**Pipeline** (each step can be switched off):

1. **Detect** faces, 106 landmarks and head pose (InsightFace `buffalo_l`).
2. **Swap** with `inswapper_128`. The default 128 px setting uses the model's native output. At 256/512 px (or "Auto", which picks 512 for faces ~190 px or wider and 256 for smaller ones) the model runs on 4/16 sub-pixel-shifted samples and interleaves the outputs. This may improve apparent detail, but cannot add identity information the model did not produce; compare likeness before choosing a higher setting.
3. **Restore detail** with optional GPEN, GFPGAN, CodeFormer or RestoreFormer++ (ONNX, no PyTorch). The restorer is fed straight from the swap output, and "Auto" prefers GPEN 1024 (download with `--extras`). Restoration is off by default because it can change facial features while making the image look sharper.
4. **Mask** with face parsing (BiSeNet) and occlusion detection (XSeg), so hair, glasses, ears, hands and objects in front of the face stay from the original photo.
5. **Match** the original photo: skin tone (LAB statistics), lighting and shadows (the target's large-scale shading is transferred while the new face keeps its fine detail), focus (blurred to the photo's sharpness), and grain. Black-and-white and sepia photos get a matching monochrome face.
6. **Sharpen** the new face's luminance (unsharp mask, Light by default). While **Match focus** is on, both sharpening and focus matching keep the face at most ~15% crisper than the photo itself; turn Match focus off for the sharpest possible face.
7. **Blend** with a feathered edge or Poisson blending.
8. **Label** the output file as AI-edited in its metadata (PNG text/XMP or JPEG EXIF/XMP, using the IPTC "composite with trained algorithmic media" tag). The image pixels aren't marked.

The API also returns quality hints, for example when the source and target head angles differ a lot.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py          # ~1.7 GB; --core-only for just the swap model, --extras for more restorers
uvicorn app.main:app --reload
```

Open http://localhost:8000, drop a source photo and a target photo, click a face box to choose which face to use or replace, tick the consent box and press **Swap faces**. API docs are at `/docs`.

For best likeness, use a sharp source photo with a large face and a similar head angle and expression to the target. Start with 128 px and restoration off, then compare 256/512 and restorers on the same photos. Keep the result that looks most like the source person, not simply the sharpest result.

### GPU
Replace `onnxruntime` with `onnxruntime-gpu` (NVIDIA, CUDA 12). The app picks CUDA → CoreML → CPU automatically; force a choice with `FASTSWAP_PROVIDERS=CPUExecutionProvider`. On CPU a swap takes roughly 1–3 s per face.

### Speed (CPU, one face)
Measured on a cloud CPU, including face detection on both photos: basic ≈ 3 s, 256 px with everything on ≈ 8 s, 512 px (auto picks it for faces ≈190 px and up) ≈ 15 to 18 s. An NVIDIA GPU or Apple Silicon (CoreML) is much faster.

### Using it from an Android app
Keep the models on a server running this API and have the app upload the two photos to `/api/swap`. The full model set (~1.7 GB) is too large to bundle in an app.

### Docker
```bash
docker build -t fast-swap .
docker run -p 8000:8000 -v "$PWD/models:/srv/models" fast-swap
```

## API

| Method | Path | Body (multipart) | Returns |
|---|---|---|---|
| GET | `/health` | | model status, providers |
| POST | `/api/detect` | `image` | faces left-to-right: `index`, `bbox`, `score`, `gender`, `age` |
| POST | `/api/swap` | `source`, `target`, `consent=true`, optional `source_face_index` (0), `target_face_index` (-1 = all), `swap_resolution` (**128**/0 = auto/256/512), `restorer` (**none**/auto/gpen_1024/gpen_512/gfpgan/codeformer/restoreformer), `restore_strength` (1.0), `sharpen` (0 to 1, 0.3), `blend_mode` (**feather**/poisson/basic), `color_match`, `lighting` (0 to 1, 0.8), `occlusion`, `sharpness_match`, `grain_match`, `output_format` (png/jpg) | the swapped image; quality hints in the `X-FastSwap-Warnings` header (JSON list) |

```bash
curl -F source=@me.jpg -F target=@group.jpg -F consent=true -F target_face_index=2 \
     http://localhost:8000/api/swap -o out.png
```

Errors: 400 bad upload or missing consent, 413 too large, 422 no face / bad index, 503 models missing.

## Head swap mode (generative, optional)

Face swap only replaces the inner face, so the target's hair, beard and head shape stay. **Head swap** redraws the whole head (hair, beard, head shape) of one person in the target scene as the source person, lit by that scene. It uses FLUX.1 Kontext [dev], an image-editing model, running in [ComfyUI](https://github.com/comfyanonymous/ComfyUI):

1. Fast Swap cuts a square around the target's head and builds a mask of the head (face parsing, grown so a different hairstyle fits).
2. ComfyUI gets that crop plus a crop of the source head and redraws the head (`app/generative.py`).
3. Fast Swap re-aligns the result to the original crop, pastes it back inside the mask, then (with **identity lock**, on by default) runs the regular face swap over the new head so the likeness is exact.

Needs an NVIDIA GPU with 12 GB+ memory (tested settings target 16 GB) and ~25 GB disk. Roughly 1 to 3 minutes per image on an RTX 2000 Ada.

### Windows setup (e.g. Shadow PC)
```powershell
# in the fast-swap folder, after installing Python 3.12 and Git:
#   winget install -e --id Python.Python.3.12
#   winget install -e --id Git.Git
powershell -ExecutionPolicy Bypass -File windows\setup.ps1
windows\start_comfy.bat        # leave running
windows\start_fastswap.bat     # then open http://127.0.0.1:8000 and pick "Head swap"
```
`setup.ps1` installs Fast Swap with GPU ONNX Runtime, ComfyUI + ComfyUI-GGUF with PyTorch (CUDA), and downloads the Kontext Q5 GGUF model, text encoders and VAE. It can be re-run safely.

### Settings
| Variable | Default | |
|---|---|---|
| `FASTSWAP_HEAD_BACKEND` | (off) | `comfy-kontext` turns head swap on |
| `FASTSWAP_COMFY_URL` | `http://127.0.0.1:8188` | ComfyUI can also run on another machine |
| `FASTSWAP_KONTEXT_UNET` | `flux1-kontext-dev-Q5_K_M.gguf` | any Kontext GGUF or `.safetensors` in `ComfyUI/models/unet` (Q4 for 12 GB cards, Q8 for 24 GB) |
| `FASTSWAP_KONTEXT_T5` / `_CLIP` / `_VAE` | `t5xxl_fp8_e4m3fn_scaled.safetensors` / `clip_l.safetensors` / `ae.safetensors` | |
| `FASTSWAP_COMFY_TIMEOUT` | `900` | seconds |

API: `POST /api/headswap` with `source`, `target`, `consent=true`, optional `source_face_index`, `target_face_index` (one face), `prompt` (e.g. "short curly black hair and a trimmed beard"), `steps` (24), `guidance` (2.5), `seed`, `identity_lock` (true), `output_format`.

Tips: results vary by seed, so try a few and reuse the seed you like. Describing the source's hair and beard in `prompt` helps. FLUX.1 Kontext [dev] is **non-commercial** (FLUX.1 [dev] Non-Commercial License).

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `FASTSWAP_MODELS_DIR` | `./models` | where weights live |
| `FASTSWAP_PROVIDERS` | auto | comma-separated ONNX Runtime providers |
| `FASTSWAP_DET_SIZE` | `640` | detector input size; raise (e.g. 1024) only if small faces in big group photos are missed |
| `FASTSWAP_MAX_UPLOAD_MB` | `20` | per-file upload limit |
| `FASTSWAP_MAX_SIDE` | `4096` | larger images are downscaled first (this also caps the output size) |
| `FASTSWAP_CODEFORMER_FIDELITY` | `0.7` | 0 = most detail added, 1 = closest to the swap output |
| `FASTSWAP_SWAPPER_URL` | see script | alternative download location for the swap model |

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
The tests swap in a fake model, so they run without any weights.

## Model licensing (read before using commercially)
The download script fetches all weights from the FaceFusion assets mirror on GitHub. Their licences are separate from this project's code:

| Model | Used for | Licence |
|---|---|---|
| inswapper_128, buffalo_l (InsightFace) | swap, detection | **non-commercial research only**; InsightFace sells commercial licences |
| CodeFormer | detail restore | **S-Lab License 1.0, non-commercial** |
| GFPGAN v1.4 | detail restore | Apache-2.0 |
| GPEN-BFR 512/1024 (`--extras`) | detail restore | research release; check the GPEN repo's terms before commercial use |
| RestoreFormer++ (`--extras`) | detail restore | check the RestoreFormer repo's terms before commercial use |
| BiSeNet face parsing | mask | MIT |
| XSeg (DeepFaceLab) | occlusion mask | GPL-3.0 |
| FLUX.1 Kontext [dev] (head swap, optional) | generative head redraw | **FLUX.1 [dev] Non-Commercial License** |

A commercial app (including a paid Android app) needs an InsightFace commercial licence or a different swap model, and GFPGAN instead of CodeFormer.

## Responsible use
Face swapping can hurt real people. By running this software you agree to:
- Only use photos of people who have **given consent**, and only for the purpose they agreed to.
- Never create content that **impersonates** someone, deceives viewers, harasses, or is sexual in nature without explicit consent; non-consensual intimate imagery is illegal in many places.
- **Label** swapped media as altered when you share it.
- Follow the laws where you live (likeness, privacy and deepfake laws vary).

The API refuses to swap unless `consent=true` is sent, and every output file carries an "AI-edited" metadata label. Please keep that label when you build on this. Images are processed in memory and never written to disk.
