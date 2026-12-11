# Wan 2.2 port notes (TI2V-5B, T2V-A14B, I2V-A14B, Lightning)

Reference: `Wan-Video/Wan2.2` @ `1ea34ff48f87168174e12956e200b1d908b1c5ff` (official code, run unmodified on CPU fp32 as the oracle; the
SDPA fallback `attention()` of the official file stands in for `flash_attn`). Models: `Wan-AI/Wan2.2-TI2V-5B` @ `921dbaf3`, `Wan2.2-T2V-A14B`
@ `c8c270b1`, `Wan2.2-I2V-A14B` @ `206a9ee1`; Lightning `lightx2v/Wan2.2-Distill-Loras` @ `57adea58`. Sources, hashes: `build/agents/wan/PUBLISH-FACTS.md`.
Prior art `Blaizzy/mlx-video` (MIT) was a reading aid only; nothing was copied; the xocialize Swift repos (no licence) were not read.

## Layout (`Sources/QISEngine/Wan22/`)

| Folder | Contents |
|---|---|
| `Core/` | `WanLinear` (dense or MLX affine q8 group 64; runtime LoRA pairs; dtype cast once), `WanOps` (fused MLX ops, float64 CPU twins for evidence), `WanGoldens` |
| `DiT/` | `WanRoPE` (3-axis tables in Double -> Float32), `WanDiT` (`WanBlock`: 6-way modulation, qk RMSNorm, self-attention with RoPE, cross-attention to the umT5 context, GELU(tanh) FFN; head; `WanTimeSegment`: per-token-run timestep, used by the TI2V first-frame rule) |
| `Text/` | `UMT5Encoder` (umT5-XXL encoder, q8), `WanTokenizer` (ftfy-style cleaning, HTML unescape, whitespace collapse, 512 ids) |
| `VAE/` | `WanVAE` for both kinds (`v21`: 16 ch stride 4x8x8; `v22`: 48 ch stride 4x16x16, patchify, `AvgDown3D` / `DupUp3D`): frame-cache encode and decode; every 3-D convolution is a sum of per-temporal-tap 2-D convolutions (the LTX25 `ConvOps` technique), `MLX_CONV_WINOGRAD=0` |
| `Sampler/` | `FlowUniPC` (official `FlowUniPCMultistepScheduler`), `WanDistillEuler` (lightx2v `WanStepDistillScheduler`), `WanSampling` (`ti2v`: single expert, first-frame blend; `a14b`: expert switch at the boundary, per-expert guidance, optional CFG; `WanExperts`: one expert resident at a time), `WanImagePrep` (first-frame resize/crop, torch-exact bicubic, `i2vConditioning`) |
| `Convert/` | `WanConverter` (one source file per call: q8 group 64 for DiT block Linears + `text_embedding.{0,2}` and umT5 block Linears; time embedding/projection, patch embedding, head, norms, biases, modulation as shipped; VAE as shipped), `WanLoRA` (Lightning merge) |
| `Pipeline/` | `WanPipeline` (text -> first-frame encode -> denoise -> decode; releases each component before the next), `WanSource` (reads the variant from the denoiser's `patch_embedding` channels) |

Server: `QISEngineServer/EngineRunner+Wan22.swift`, request validation `parseAndValidateWan22` (`PROTOCOL.md`). Bench: `qis-bench convert wan --source <file> --component ... --out ... [--first-shard N]`,
`qis-bench convert wan --finalize <model dir> --model-id ... --source-repo ... --source-revision ...`, `qis-bench wan --dir <model dir> --prompt ... --out clip.mp4 [--image f.png --max-area N | --width --height] --frames N [--steps] [--lightning] [--fp32] [--vae-fp32]`.
Goldens: `tools/goldens/wan_capture.py` (`t5`, `tokens`, `dit`, `dita14`, `unipc`, `vae`, `e2e5b`, `e2ea14`, `cond`), `wan_dequant.py` (exact twin).

## Decisions

- **Exact twin** parity: the official code runs on the weights dequantized from the converted q8 bytes (float32), so quantization error is excluded and the Swift fp32 path is compared with the official fp32 forward on identical numbers. Dense F32 original weights were also compared (TI2V-5B) to show the twin is the right oracle.
- **q8, q6, q4** (group 64, predicate version 1; q6 and q4 added 2026-12-11 with `qis-bench convert wan --bits 6|4`, same tensors at every width, render check against q8 pending). The converter streams: the F32 sources are 20 GB (5B) and 57 GB per A14B expert; each shard is downloaded, hashed, converted (8 s per 10 GB shard) and deleted (`build/agents/wan/stream_convert.sh`).
- **Lightning is applied at run time**, never fused into the q8 weights: one base file serves Lightning and CFG runs; the LoRA is rank 64 (about 2.5 % extra FLOPs); `diff` / `diff_b` / `diff_m` entries (I2V file and T2V file: norm weights, biases, modulation, head, patch embedding) are folded into the small unquantized tensors they name. Parity is against the lightx2v merge semantics (`W + up @ down`) applied to the twin in fp32.
- **Lightning sampling** = lightx2v: `denoising_step_list [1000, 750, 500, 250]` over the shifted 1000-step table at shift 5, an Euler step `x + (sigma_next - sigma) v` (last sigma_next 0), CFG 1 (one forward), boundary 0.9 (I2V) / 0.875 (T2V): 2 steps on each expert. The T2V shift of 5 under Lightning is the recommended setting of the I2V card and the lightx2v pipeline default; it is not stated separately for T2V (not proven).
- **Experts**: switch when `t >= boundary * 1000` (official `_prepare_model_for_timestep`), one resident (15 GB q8), the other released first (`WanExperts`). The switch happens once per run.
- **VAE precision**: bf16 compute in production, fp32 weights path available (`--vae-fp32`); the fp32 decode of 1280x704 peaks at 53.8 GB against 31.7 GB bf16 and looked identical, so bf16 is the default.
- **Qwen-Image VAE sharing**: not done. The Wan 2.1 VAE config equals Qwen-Image's but QIS's `QwenImageVAE` is an image (T = 1) decoder with Qwen's weights (a fine-tune, not the same bytes) and no per-tap video path; extending it would touch Qwen-Image's outputs for no saving. `WanVAE` is a separate module; Qwen outputs are untouched. (No Qwen-Image VAE file is on this Mac to compare tensor values: not verified.)
- **Image conditioning**: TI2V-5B resizes (Lanczos, cover) and centre-crops the image to the requested canvas (identical to the official `best_output_size` path when the canvas is that size); A14B centre-crops to the canvas aspect then bicubic-resizes exactly as `torch.nn.functional.interpolate` (A = -0.75, no antialias), encodes [frame, zeros] with the Wan 2.1 VAE and concatenates the 4-channel mask. The official derives the canvas from the image; a host asking for another aspect gets the crop (deviation, documented in `PROTOCOL.md`).
- Frames matter: a 9-frame clip (3 latent frames) is speckled at any precision, with the original F32 weights as well; 33+ frames are clean. Not a port issue (the official code at 320x192 is not clean either).

## Parity (official fp32 CPU vs Swift fp32, relative L2)

| Module | Result | Bound and why |
|---|---|---|
| umT5-XXL encoder (dense and q8 twin) | 5.6e-7 .. 1.1e-6 per layer | 2e-5; official fp32 vs fp64 3.8e-6 |
| Tokenizer + cleaning | identical ids on 15 prompts (512 truncation, Chinese negative prompt) | exact |
| VAE 2.1 encode / decode (clip, image) | 0.5 .. 1.4e-6 | 5e-6 |
| VAE 2.2 encode / decode (clip, image) | 0.9 .. 2.1e-6 | 5e-6 |
| FlowUniPC 50/40/4/2 steps | worst step 4.8e-7 | float32 round-off |
| TI2V-5B DiT, whole model (T2V, I2V, 3x4x4 and 5x24x48 patch grids) | 9.2e-6 / 9.5e-6 (small), 4.6e-6 / 5.3e-6 (large grid) | 1.5e-5 = official fp32 vs exact 8.0e-6 combined with Swift fp32 vs exact 5.1e-6 (float64 chain test) + 60 % |
| T2V-A14B experts (output / block 20 / block 39) | high 3.1e-6, low 2.0e-6 / <= 1.1e-5 | output 1.5e-5; mid-network 3.2e-5 (float64 evidence: official 1.6e-5, Swift 1.2e-5 from exact at block 20) |
| I2V-A14B experts | high 1.8e-6, low 1.7e-6 / <= 1.1e-5 | same |
| Lightning experts, I2V | 3.5e-6, 5.2e-6 | same |
| Lightning experts, T2V | 1.9e-5 (high), 1.4e-5 (low) | 3.5e-5: float64 evidence puts the official fp32 output 1.8e-5 and Swift 1.3e-5 from exact |
| Bicubic resize (down, up) | 1.9e-6, 5.7e-7 | 2e-6 |
| Distill Euler schedule, shifts 5 and 12 | 1.0e-7 | 2e-6 |
| TI2V-5B end to end, 160x160, 6 steps | video 1.3e-4 (T2V), 2.5e-5 (I2V) | 2.5e-4 |
| TI2V-5B end to end, 320x192, 20 steps | video 1.26e-2 | the official moves 1.20e-2 when its noise is perturbed by 1e-6: bound = base + 2 x response |
| I2V-A14B end to end (4 UniPC steps, switch, CFG 3.5, `y` 1.4e-6) | video 4.1e-3 | base 2.5e-4 + 1.5 k x response (k = 2.64 measured at step 0) |
| T2V-A14B end to end (3 high + 1 low steps, CFG 4/3) | video 8.3e-5 | same rule (k = 0.67) |

Everything above runs in `Tests/QISEngineTests/Wan*Tests.swift`; goldens in `$QUANTUM_DEV_DATA/QIS/goldens/wan/` (producer `qis-wan-capture`).
**Not proven**: bf16 production output against torch bf16; 720p x 81 frames fidelity (attention at 74k tokens is measured for time and memory only); the quality of Lightning beyond the math (judged by eye on real renders); the T2V Lightning shift; 50-step TI2V-5B at 121 frames end to end.

## Measured (M3 Ultra 96 GB; MLX active peak per stage; `MLX_MAX_OPS_PER_BUFFER=8 MLX_MAX_MB_PER_BUFFER=16`)

| Run | Size, frames, steps | Stages (s) | Peak GB | Total |
|---|---|---|---|---|
| TI2V-5B T2V | 320x192, 9, 20 | text 2.7, denoise 9.4, decode 1.9 | 9.1 | 14 s |
| TI2V-5B T2V | 640x352, 17, 30 | denoise 45.6 (1.5 s/step), decode 3.4 | 14.4 | 51 s |
| TI2V-5B T2V | 832x480, 33, 30 | denoise 150 (5.0 s/step), decode 11.3 | 14.8 | 166 s |
| TI2V-5B I2V | 832x480, 33, 30 | encode 0.5, denoise 151, decode 11.4 | 14.8 | 166 s |
| TI2V-5B T2V | 1280x704, 9, 30 / 50 | denoise 110 / 183 (3.7 s/step), decode 7.8 | 31.7 | 120 / 194 s |
| I2V-A14B Lightning | 832x464, 33, 4 | encode 21.9, denoise 202 (steps 64/47/47/43 incl. two 15 GB expert loads), decode 14.9 | 19.7 | 244 s |
| T2V-A14B Lightning | 832x480, 33, 4 | denoise 149 (37 s/step), decode 10.9 | 19.8 | 165 s |
| I2V-A14B CFG (UniPC) | 496x288, 17, 10 | denoise 105 (10.5 s/step, 2 forwards), decode 1.8 | 16.5 | 112 s |
| TI2V-5B T2V, product length | 1280x704, 121, 4 (of 50) | denoise 285 (71.5 s/step with CFG: 50 steps = 60 min), decode 100.5 | 32.4 (decode) | 397 s |
| I2V-A14B Lightning, product size | 1248x720, 81, 4 | encode 51.3 (26.1 GB), denoise 2092 (517 / 526 / 535 / 515 s per step, 74k tokens, expert loads included), decode 69.5 | 34.5 | 2221 s (37 min) |

The scout's estimate for I2V-A14B Lightning at 720p x 81 frames (20 min) was 1.8x too low: at 74k tokens attention dominates and runs below the LTX-measured 23 TFLOP/s. Resident sets: TI2V-5B 5.1 GB DiT (+ 6 GB umT5 during text only); A14B one 15 GB expert + 0.6 GB LoRA. Renders: `$QUANTUM_DEV_DATA/QIS/renders/wan/`.
