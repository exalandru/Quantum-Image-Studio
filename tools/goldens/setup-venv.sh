#!/bin/sh
# Build the goldens environment: mflux 0.19 on the exact MLX core that mlx-swift embeds.
#
# mlx-swift 0.33.0 (pinned in src/engine/Package.swift) builds MLX core 0.32.4
# (Source/Cmlx/mlx/mlx/version.h). Goldens dumped with another core differ in bf16: 0.32.1's
# Sigmoid used `metal::exp`, 0.32.4 uses `metal::precise::exp`, which moved the Krea 2 text
# encoder by 1-3 % (relL2). With 0.32.4 the Swift port is bit-exact. Bump both together.
#
# The QDS .venv is left alone (mflux 0.19 pins mlx<0.33 and resolves 0.32.1 there).
set -eu
cd "$(dirname "$0")/../.."
V=build/goldens-venv
uv venv -q "$V" --python 3.12
uv pip install -q --python "$V/bin/python" "mflux==0.19.0" "transformers>=5.17,<6" \
    "pillow==12.3.0" "numpy==2.5.1" "safetensors==0.8.0"
uv pip install -q --python "$V/bin/python" --no-deps "mlx==0.32.4" "mlx-metal==0.32.4"
"$V/bin/python" -c "import importlib.metadata as m; print('mlx', m.version('mlx'), 'mflux', m.version('mflux'))"

# Second goldens environment: mflux 0.24.0 (FLUX 3 Image Klein) on the same MLX 0.32.4 core.
# Keep build/goldens-venv (mflux 0.19) untouched for Krea 2 / Ideogram 4 / Qwen 2.1 goldens.
V24=build/goldens-venv-mflux024
uv venv -q "$V24" --python 3.12
uv pip install -q --python "$V24/bin/python" "mflux==0.24.0" "transformers>=5.17,<6" \
    "pillow>=12.3.0" "numpy==2.5.1" "safetensors==0.8.0"
uv pip install -q --python "$V24/bin/python" --no-deps "mlx==0.32.4" "mlx-metal==0.32.4"
"$V24/bin/python" -c "import importlib.metadata as m; print('mlx', m.version('mlx'), 'mflux', m.version('mflux'))"
