#!/usr/bin/env python3
"""Generate the Pillow resample fixtures used by `ResampleTests` (QISEngineTests).

Each case is a deterministic synthetic image (seeded noise plus gradients, RGB or a single plane) resized by Pillow with
BICUBIC or LANCZOS to a given size. Inputs and Pillow's outputs are stored as raw interleaved bytes next to a manifest.

    build/ideo46-venv/bin/python tools/goldens/resample_fixtures.py
"""
import json
import pathlib

import numpy as np
import PIL
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[2] / "src/engine/Tests/QISEngineTests/Fixtures/resample"

# (name, source size, destination size): both pass orders, upscale and equal.
SIZES = [
    ("vshrink_strong", (40, 96), (36, 20)),
    ("hshrink_strong", (96, 40), (20, 36)),
    ("vshrink_hgrow", (30, 80), (45, 30)),
    ("hshrink_vgrow", (80, 30), (30, 45)),
    ("both_shrink", (64, 64), (30, 28)),
    ("vonly_shrink", (32, 64), (32, 20)),
    ("honly_shrink", (64, 32), (20, 32)),
    ("upscale", (20, 16), (50, 40)),
    ("equal", (24, 24), (24, 24)),
]
FILTERS = {"bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}
CHANNELS = {"rgb": 3, "plane": 1}


def synthetic(width, height, channels, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    grad = np.stack([xx * 255 // max(width - 1, 1), yy * 255 // max(height - 1, 1), (xx + yy) * 255 // max(width + height - 2, 1)], axis=-1)
    noise = rng.integers(0, 256, size=(height, width, 3))
    img = ((grad + noise) // 2).astype(np.uint8)
    # a hard edge so ringing and clipping show up
    img[height // 3 : height // 3 + 2, :, :] = 255
    img[:, width // 2 : width // 2 + 1, :] = 0
    return img if channels == 3 else img[:, :, 0].copy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    seed = 1
    for name, (sw, sh), (dw, dh) in SIZES:
        for chname, ch in CHANNELS.items():
            arr = synthetic(sw, sh, ch, seed)
            seed += 1
            img = Image.fromarray(arr, "RGB" if ch == 3 else "L")
            for fname, flt in FILTERS.items():
                case = f"{name}_{chname}_{fname}"
                out = np.asarray(img.resize((dw, dh), flt), dtype=np.uint8)
                (OUT / f"{case}.in.bin").write_bytes(arr.tobytes())
                (OUT / f"{case}.out.bin").write_bytes(out.tobytes())
                cases.append({"name": case, "filter": fname, "channels": ch, "srcWidth": sw, "srcHeight": sh, "dstWidth": dw, "dstHeight": dh})
    (OUT / "manifest.json").write_text(json.dumps({"pillow": PIL.__version__, "cases": cases}, indent=1) + "\n")
    print(len(cases), "cases,", sum(p.stat().st_size for p in OUT.iterdir()), "bytes")


if __name__ == "__main__":
    main()
