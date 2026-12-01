"""Download and verify model weights in the local Hugging Face cache."""
import os
from pathlib import Path
import sys

from PIL import Image

os.environ["STAGING_LOCAL_FILES_ONLY"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.staging import StageEngine, StagingError  # noqa: E402

engine = StageEngine(settings)
try:
    engine._load()
    engine._set_reference(Image.new("RGB", (64, 64)), 0.5)
except StagingError as exc:
    raise SystemExit(str(exc)) from exc
print("Base model, depth ControlNet, depth estimator and reference adapter are cached.")
