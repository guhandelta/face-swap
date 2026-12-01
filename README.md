# Virtual Staging

This branch turns the image-processing app into a virtual staging service. Upload an empty room and choose a style; optionally upload a furniture reference image and a black-and-white placement mask. The API returns a PNG labeled as virtually staged.

It uses Stable Diffusion 1.5 with a depth ControlNet, a DPT depth map, masked inpainting, and an IP-Adapter when a reference image is supplied. The room outside the placement mask is copied from the original photo pixel for pixel. The default mask covers a lower central area; use a custom mask when windows or fixed architectural features overlap that area. Model output inside the mask can still make design mistakes and requires visual review.

## Setup

The AI libraries and weights are large. A CUDA or Apple Silicon accelerator is recommended. The app starts without them but `/api/stage` returns a setup error until they are installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ai.txt
python scripts/download_models.py
uvicorn app.main:app --reload
```

The download script caches the Stable Diffusion, depth ControlNet, depth estimator and IP-Adapter weights. Normal requests use cached files only. Override model IDs with `STAGING_BASE_MODEL`, `STAGING_CONTROLNET_MODEL`, `STAGING_DEPTH_MODEL`, or `STAGING_ADAPTER_MODEL`. Set `STAGING_LOCAL_FILES_ONLY=false` to permit downloading at request time.

Open http://localhost:8000 and upload a room photo. The first request loads the models into memory and may take a while. The result is an illustration, not evidence that furniture exists in the property.

## API

- `GET /health`: dependency and loaded-model status.
- `GET /api/styles`: supported style IDs.
- `POST /api/stage`: multipart fields `room` (required), `reference` (optional), `mask` (optional), `style` (default `modern`), `seed` (0), `steps` (30), `strength` (0.9), and `reference_scale` (0.5). Returns `image/png`.

The optional mask must have the same dimensions as the room photo. White pixels are editable; black pixels are preserved. The response includes a virtual-staging header and the PNG includes a description label.

```bash
curl -F room=@empty-room.jpg -F style=scandinavian -F reference=@furniture.jpg \
  http://localhost:8000/api/stage -o staged.png
```

`STAGING_MAX_UPLOAD_MB` defaults to 15 per file, `STAGING_MAX_PIXELS` to 24 million, and `STAGING_GENERATION_SIDE` to 768. Output uses the original room dimensions and keeps original pixels outside the mask.

## Tests and functionality checks

```bash
python -m unittest discover -s tests -v
python scripts/check_coverage.py
node --test --experimental-test-coverage --test-coverage-include=app/static/app.js --test-coverage-lines=100 --test-coverage-branches=100 --test-coverage-functions=100 tests/test_ui.test.cjs
```

The automated tests use stand-in model objects for repeatable API and image-processing checks. A complete photorealism and architecture-preservation check requires downloading the actual model weights and comparing outputs on real empty-room photos. Code coverage does not establish visual quality.

After installing the models, run a real generation check with your photo:

```bash
python scripts/check_generation.py empty-room.jpg --style modern --output staged-check.png
```

This command verifies that pixels outside the placement mask are preserved and writes the generated image for visual review.

Model licenses are separate from this app. Check the licenses and terms of every downloaded checkpoint before commercial use.

Pipeline references: [Diffusers ControlNet guide](https://huggingface.co/docs/diffusers/using-diffusers/controlnet), [ControlNet inpainting API](https://huggingface.co/docs/diffusers/api/pipelines/controlnet), and [IP-Adapter guide](https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter).
