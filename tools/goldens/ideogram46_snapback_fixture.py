"""Regenerates the OpenCV ground truth of the Swift snapback port (`Ideogram46Snapback`): three small PNGs under
src/engine/Tests/QISEngineTests/Fixtures/ideogram46-snapback/ (reference image, "output" with an edited ellipse plus a smooth drift everywhere,
and the result of the reference's `diff_snapback` on them).

Needs numpy, pillow and opencv-python-headless (CPU only, no torch). The reference module is loaded from its file so that the package import
(which pulls in torch) is not needed:

    python3 -m venv /tmp/cv && /tmp/cv/bin/pip install numpy pillow opencv-python-headless
    git -C <ref-repo> rev-parse HEAD    # 8d4685de27e2ba222dee8c757842c923f4cbb67d (a clone of github.com/ideogram-oss/ideogram4.6)
    /tmp/cv/bin/python tools/goldens/ideogram46_snapback_fixture.py --ref-repo <ref-repo>
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "src/engine/Tests/QISEngineTests/Fixtures/ideogram46-snapback"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-repo", type=Path, required=True, help="a clone of github.com/ideogram-oss/ideogram4.6")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("snapback", args.ref_repo / "src/ideogram4/snapback.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    w, h = 288, 192
    yy, xx = np.mgrid[0:h, 0:w]
    ref = np.stack([xx * 255 // (w - 1), yy * 255 // (h - 1), (xx + yy) * 255 // (w + h - 2)], -1).astype(np.uint8)
    out = ref.astype(int)
    blob = ((xx - 70) / 30.0) ** 2 + ((yy - 55) / 24.0) ** 2 < 1
    out[blob] = np.stack([255 - ref[..., 0], 200 - ref[..., 1] // 2, np.full((h, w), 230)], -1)[blob]
    drift = (5 * np.sin(xx / 9.0) + 4 * np.cos(yy / 7.0)).round().astype(int)  # sampler-like drift everywhere
    out = np.clip(out + drift[..., None], 0, 255).astype(np.uint8)

    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ref).save(OUT / "snapback_ref.png", optimize=True)
    Image.fromarray(out).save(OUT / "snapback_out.png", optimize=True)
    module.diff_snapback(Image.fromarray(out), Image.fromarray(ref)).save(OUT / "snapback_expected_cv2.png", optimize=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
