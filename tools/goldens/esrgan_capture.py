#!/usr/bin/env python3
"""Capture Real-ESRGAN (x4plus photo + x4plus-anime illustration) goldens from QDS.

Outputs to $QUANTUM_DEV_DATA/QIS/goldens/esrgan/:
  - source_1024x576.png                  (real generated image, 1024x576 RGB)
  - stages_photo_64x48.safetensors       (untiled stage taps, 64x48 crop, fp16)
  - stages_illustration_64x48.safetensors (untiled stage taps, 64x48 crop, fp16)
  - tiled_photo_x4.png                   (1024x576 -> 4096x2304, tile=192, pad=10)
  - tiled_photo_x2.png                   (1024x576 -> 2048x1152, x4 then Lanczos)
  - tiled_illustration_x4.png            (1024x576 -> 4096x2304, tile=192, pad=10)
  - tiled_illustration_x2.png            (1024x576 -> 2048x1152, x4 then Lanczos)
  - meta.json                            (versions, paths, checksums, mirror diffs)

Run with:
  MLX_CONV_WINOGRAD=0 PYTHONPATH=src/server HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" \\
    build/goldens-venv/bin/python tools/goldens/esrgan_capture.py \\
    --out $QUANTUM_DEV_DATA/QIS/goldens/esrgan
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

# build/goldens-venv omits FastAPI; qds.upscale only needs APIError from qds.errors.
try:
    import qds.errors  # noqa: F401
except ModuleNotFoundError:
    import types

    _errors = types.ModuleType("qds.errors")

    class APIError(Exception):
        def __init__(self, message: str, *, status_code: int = 500, error_type: str = "server_error", code: str = "internal"):
            super().__init__(message)
            self.status_code = status_code
            self.error_type = error_type
            self.code = code

    _errors.APIError = APIError
    sys.modules["qds.errors"] = _errors

from qds.upscale.catalogue import SPECS, by_key
from qds.upscale.pipeline import upscale_png
from qds.upscale.rrdbnet import NEGATIVE_SLOPE, nearest_upsample_2x
from qds.upscale.weights import load_upscaler, resolve_file

DEFAULT_SOURCE_1920 = Path(
    "$QUANTUM_DEV_DATA/Projects/Quantum-Diffusion-Server/build/agents/s3-bench-1920x1072.png"
)

MODELS = [
    ("photo", "realesrgan-x4plus"),
    ("illustration", "realesrgan-x4plus-anime"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_source_1024x576(source_path: Path, out_path: Path) -> Image.Image:
    """Create a deterministic 1024x576 RGB PNG from a real generated image."""
    with Image.open(source_path) as im:
        rgb = im.convert("RGB")
        if rgb.size == (1024, 576):
            out = rgb.copy()
        elif rgb.width >= 1024 and rgb.height >= 576:
            # Center crop 1024x576 so real high-frequency generated detail is preserved
            # without introducing any synthetic resampling artifacts.
            x0 = (rgb.width - 1024) // 2
            y0 = (rgb.height - 576) // 2
            out = rgb.crop((x0, y0, x0 + 1024, y0 + 576))
        else:
            out = rgb.resize((1024, 576), Image.LANCZOS)
    out.save(out_path, format="PNG")
    return out


def _capture_stages(model, crop_rgb: np.ndarray, dtype: mx.Dtype) -> tuple[dict[str, mx.array], float]:
    """Run a 64x48 crop untiled through every stage and mirror-check against model(x)."""
    x = mx.array(crop_rgb[None].astype(np.float32)).astype(dtype)

    feat0 = model.conv_first(x)
    body = feat0
    block0 = None
    block_last = None
    for idx, block in enumerate(model.body):
        body = block(body)
        if idx == 0:
            block0 = body
        if idx == len(model.body) - 1:
            block_last = body

    body_conv = model.conv_body(body)
    feat_body = feat0 + body_conv
    up1 = nn.leaky_relu(model.conv_up1(nearest_upsample_2x(feat_body)), NEGATIVE_SLOPE)
    up2 = nn.leaky_relu(model.conv_up2(nearest_upsample_2x(up1)), NEGATIVE_SLOPE)
    hr = nn.leaky_relu(model.conv_hr(up2), NEGATIVE_SLOPE)
    last = model.conv_last(hr)

    ref = model(x)
    mx.eval(feat0, block0, block_last, feat_body, up1, up2, hr, last, ref)
    mirror_max_abs = float(mx.abs(last.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    if mirror_max_abs != 0.0:
        raise RuntimeError(f"Stage mirror mismatch: max_abs={mirror_max_abs}")

    tensors = {
        "input": x.astype(mx.float32),
        "conv_first": feat0.astype(mx.float32),
        "block_0": block0.astype(mx.float32),
        "block_last": block_last.astype(mx.float32),
        "conv_body": feat_body.astype(mx.float32),
        "up1": up1.astype(mx.float32),
        "up2": up2.astype(mx.float32),
        "hr": hr.astype(mx.float32),
        "last": last.astype(mx.float32),
    }
    mx.eval(tensors)
    return tensors, mirror_max_abs


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Real-ESRGAN goldens from QDS.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_1920, help="Source generated PNG")
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    source_png = out_dir / "source_1024x576.png"
    source_img = _prepare_source_1024x576(args.source, source_png)
    print(f"Prepared source: {source_png} ({source_img.size[0]}x{source_img.size[1]})")

    # 64x48 crop from the middle of the real generated image for untiled stage parity.
    crop_w, crop_h = 64, 48
    cx0 = (source_img.width - crop_w) // 2
    cy0 = (source_img.height - crop_h) // 2
    crop_img = source_img.crop((cx0, cy0, cx0 + crop_w, cy0 + crop_h))
    crop_rgb = np.asarray(crop_img, dtype=np.float32) / 255.0

    meta: dict = {
        "mlx_version": mx.__version__,
        "mlx_conv_winograd": os.environ.get("MLX_CONV_WINOGRAD"),
        "source_original": str(args.source),
        "source_png": source_png.name,
        "source_size": [source_img.width, source_img.height],
        "source_sha256": _sha256(source_png),
        "crop_box": [cx0, cy0, cx0 + crop_w, cy0 + crop_h],
        "crop_size": [crop_w, crop_h],
        "models": {},
    }

    for alias, spec_key in MODELS:
        spec = by_key(spec_key)
        assert spec is not None, f"Missing spec {spec_key}"
        weights_path = resolve_file(spec, allow_download=False)
        print(f"\n=== {alias} ({spec.key}, {spec.num_block} blocks, {spec.dtype}) ===")
        print(f"weights: {weights_path}")

        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        model = load_upscaler(spec, allow_download=False)
        load_s = time.perf_counter() - t0
        dtype = mx.float16 if spec.dtype == "float16" else mx.float32

        # 1. Untiled 64x48 stage taps
        stages, mirror_diff = _capture_stages(model, crop_rgb, dtype)
        stages_path = out_dir / f"stages_{alias}_64x48.safetensors"
        mx.save_safetensors(str(stages_path), stages)
        print(f"  saved {stages_path.name} ({len(stages)} tensors, mirror_max_abs={mirror_diff})")

        # 2. Full tiled x4 and x2 PNGs via QDS upscale_png
        model_meta = {
            "spec_key": spec.key,
            "repo": spec.repo,
            "num_block": spec.num_block,
            "tensor_count": spec.tensor_count,
            "dtype": spec.dtype,
            "tile": spec.tile,
            "tile_pad": spec.tile_pad,
            "weights_path": weights_path,
            "load_seconds": round(load_s, 4),
            "stages_file": stages_path.name,
            "stage_mirror_max_abs": mirror_diff,
            "tiled": {},
        }

        for scale in (4, 2):
            target = (source_img.width * scale, source_img.height * scale)
            mx.clear_cache()
            mx.reset_peak_memory()
            ts = time.perf_counter()
            png_bytes = upscale_png(model, source_png, spec=spec, target=target)
            elapsed = time.perf_counter() - ts
            peak_gb = mx.get_peak_memory() / 1e9
            out_png = out_dir / f"tiled_{alias}_x{scale}.png"
            out_png.write_bytes(png_bytes)
            print(
                f"  saved {out_png.name} ({target[0]}x{target[1]}, "
                f"{elapsed:.2f}s, peak={peak_gb:.3f} GB, {len(png_bytes)} bytes)"
            )
            model_meta["tiled"][f"x{scale}"] = {
                "file": out_png.name,
                "size": [target[0], target[1]],
                "seconds": round(elapsed, 4),
                "peak_memory_gb": round(peak_gb, 4),
                "bytes": len(png_bytes),
                "sha256": _sha256(out_png),
            }

        meta["models"][alias] = model_meta
        del model
        mx.clear_cache()

    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\nWrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
