"""Run a real-model staging check on an empty-room photo."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.staging import (StageEngine, StageOptions, StagingError, decode_image,
                         encode_png, prepare_mask)  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("room", type=Path, help="Empty-room JPEG, PNG or WebP")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--style", default="modern")
    parser.add_argument("--output", type=Path, default=Path("staged-check.png"))
    args = parser.parse_args()
    try:
        room = decode_image(args.room.read_bytes(), settings.max_pixels)
        reference = decode_image(args.reference.read_bytes(), settings.max_pixels) if args.reference else None
        mask = decode_image(args.mask.read_bytes(), settings.max_pixels) if args.mask else None
        effective_mask = prepare_mask(room, mask)
        output = StageEngine(settings).stage(room, reference, mask, StageOptions(style=args.style))
    except (OSError, StagingError) as exc:
        raise SystemExit(str(exc)) from exc
    outside = np.asarray(effective_mask) == 0
    if not np.array_equal(np.asarray(room)[outside], np.asarray(output)[outside]):
        raise SystemExit("Preservation check failed: pixels outside the mask changed.")
    args.output.write_bytes(encode_png(output))
    print(f"Generated {args.output}; original pixels outside the mask were preserved.")
    print("Inspect the result for furniture realism and architectural mistakes before using it.")


if __name__ == "__main__":
    main()
