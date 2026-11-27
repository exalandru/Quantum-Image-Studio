# Engine Memory Footprints

Measured on Apple M3 Ultra (96 GB unified memory), macOS, release build (`swift build -c release --product qis-bench`), one GPU process at a time, zero swaps (`sysctl vm.swapusage` watched throughout).

- **Before**: baseline engine at end of S8 (full-graph VAE decode for `Flux2VAE`, `QwenImageVAE`, `QwenImage21VAE`; text encoders kept resident in Krea 2, Ideogram 4, Qwen 2.1, FLUX 3).
- **After**: row-strip + chunked-attention VAE decode (`stripRows = 128`, `attentionChunk = 4096`) in `Flux2VAE`, `QwenImageVAE`, and `QwenImage21VAE` (`H3ImageVAE` already uses 256×256 spatial tiling with 64 px overlap); text encoder released (`Memory.clearCache()`) before denoising in every pipeline; transient denoise buffers cleared (`Memory.clearCache()`) before VAE decode.

## Measured Footprints (Before → After)

| family | resolution | precision | steps | wall_before_s | wall_after_s | decode_before_s | decode_after_s | mlx_peak_before_gb | mlx_peak_after_gb | footprint_before_gb | footprint_after_gb |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flux3 | 1024x1024 | transformer:q8 text:bf16 vae:bf16 | 16 | 53.52 | 54.11 | 1.02 | 1.45 | 23.33 | 15.18 | 37.41 | 15.53 |
| flux3 | 2048x2048 | transformer:q8 text:bf16 vae:bf16 | 16 | 274.52 | 270.22 | 10.25 | 4.54 | 53.55 | 15.18 | 79.69 | 22.05 |
| krea2 | 1024x1024 | transformer:bf16 text:bf16 vae:f32 | 8 | 75.94 | 69.43 | 4.81 | 0.63 | 49.35 | 28.36 | 79.72 | 32.68 |
| krea2 | 2048x2048 | transformer:bf16 text:bf16 vae:f32 | 8 | 380.07 | 371.87 | 7.41 | 2.51 | 74.53 | 32.39 | 79.45 | 44.64 |
| qwen21 | 1024x1024 | transformer:q8 text:bf16 vae:bf16 | 40 | 171.85 | 181.84 | 1.61 | 1.46 | 42.03 | 16.74 | 70.62 | 21.77 |
| qwen21 | 2048x2048 | transformer:q8 text:bf16 vae:bf16 | 40 | 955.28 | 927.53 | 14.20 | 4.40 | 98.17 | 22.58 | 79.67 | 46.22 |
| ideogram4 | 1024x1024 | transformer:fp8 text:fp8 vae:bf16 | 20 | 259.38 | 258.89 | 0.71 | 1.08 | 38.74 | 27.64 | 65.58 | 34.01 |
| ideogram4 | 2048x2048 | transformer:fp8 text:fp8 vae:bf16 | 12 | 1416.29 | 1063.50 | 3.95 | 4.24 | 78.75 | 70.55 | 81.50 | 79.72 |
| h3image | 1024x1024 | transformer:q8 text:bf16 vae:f32 | 6 | 51.96 | 53.55 | 0.97 | 0.95 | 50.44 | 50.44 | 50.90 | 50.90 |
| h3image | 2048x2048 | transformer:q8 text:bf16 vae:f32 | 6 | 102.50 | 111.40 | 2.30 | 2.46 | 50.44 | 50.44 | 50.90 | 50.90 |

Notes:
- Units: `wall_*_s` from `/usr/bin/time -l` (`real`), `decode_*_s` from `qis-bench`, `mlx_peak_*_gb` = `Memory.peakMemory / 1e9`, `footprint_*_gb` = `/usr/bin/time -l` `peak memory footprint / 1e9`.
- `ideogram4` max supported dimension is `2048x2048` (`Ideogram4LatentCreator.maxDimension = 2048`); 1024² uses `V4_DEFAULT_20` (20 steps) and 2048² uses `V4_TURBO_12` (12 steps). Its 2048² peak (`70.55 GB` MLX / `79.72 GB` footprint) occurs during 16,384-token dual-transformer denoising, not VAE decode.
- `h3image` peak (`50.44 GB` MLX / `50.90 GB` footprint) occurs during the 51-layer Qwen3-VL-32B bf16 text conditioner pass (text-encoder quantization is the next brief).

## Commands Used

```sh
cd src/engine && swift build -c release --product qis-bench
BIN="src/engine/.build/release/qis-bench"

# FLUX 3 Image Klein (q8 transformer, 16 steps, seed 42)
/usr/bin/time -l "$BIN" flux3 --prompt "$FLUX3_PROMPT" --width 1024 --height 1024 --steps 16 --seed 42 --out out-flux3-1024.png
/usr/bin/time -l "$BIN" flux3 --prompt "$FLUX3_PROMPT" --width 2048 --height 2048 --steps 16 --seed 42 --out out-flux3-2048.png

# Krea 2 Turbo (bf16, 8 steps, er_sde, seed 42)
/usr/bin/time -l "$BIN" krea2 --prompt "a red ceramic mug on a wooden table, studio lighting" --width 1024 --height 1024 --steps 8 --seed 42 --scheduler er_sde --out out-krea2-1024.png
/usr/bin/time -l "$BIN" krea2 --prompt "a red ceramic mug on a wooden table, studio lighting" --width 2048 --height 2048 --steps 8 --seed 42 --scheduler er_sde --out out-krea2-2048.png

# Qwen-Image 2.1 (q8 transformer, 40 steps, guidance 1.0, seed 42)
/usr/bin/time -l "$BIN" qwen21 --prompt "$QWEN21_PROMPT" --width 1024 --height 1024 --steps 40 --guidance 1.0 --seed 42 --out out-qwen21-1024.png
/usr/bin/time -l "$BIN" qwen21 --prompt "$QWEN21_PROMPT" --width 2048 --height 2048 --steps 40 --guidance 1.0 --seed 42 --out out-qwen21-2048.png

# Ideogram 4 (FP8, seed 42)
/usr/bin/time -l "$BIN" ideogram4 --prompt-file build/agents/s5-caption.json --width 1024 --height 1024 --preset V4_DEFAULT_20 --seed 42 --out out-ideogram4-1024.png
/usr/bin/time -l "$BIN" ideogram4 --prompt-file build/agents/s5-caption.json --width 2048 --height 2048 --preset V4_TURBO_12 --seed 42 --out out-ideogram4-2048.png

# MiniMax-H3-Image (q8 DiT, 6 steps, min-area 1024, seed 42)
/usr/bin/time -l "$BIN" h3image --prompt "$H3_PROMPT" --width 1024 --height 1024 --seed 42 --min-area 1024 --out out-h3image-1024.png
/usr/bin/time -l "$BIN" h3image --prompt "$H3_PROMPT" --width 2048 --height 2048 --seed 42 --min-area 1024 --out out-h3image-2048.png
```
