# QISEngine port notes (LTX-2.5 distilled, brief P1a)

> **Reading note (2026-12-10).** The sections below are chronological briefs; each "Open points" list is the state at the end of
> that brief. Later sections and the code supersede them: image-to-video (first / last frame) is ported (`LTX25/Pipeline/ImageConditioning.swift`);
> the DiffVAE decoder is ported, tiled under a memory budget and selected per job (`LTX25/VAE/DiffusionVideoDecoder+Tiled.swift`,
> `LTXDistilledPipeline.swift` `decoderKind`); the model stays resident between requests (`LTX25/Pipeline/LTXResidency.swift`,
> `FamilyResidency.swift`). Still not ported: duration head, temporal upscaler, IC-LoRAs, A2V.
> File names in this document: `QUANT-TABLE.md` = `LTX25-QUANT-TABLE.md`, `FOOTPRINTS.md` = `LTX25-FOOTPRINTS.md`.

Truth: Lightricks/LTX-2 @ c3a7efb. Goldens: $QUANTUM_DEV_DATA/QFM/goldens/ltx25 (producer-marked meta.json), made with
the official PyTorch code on CPU (fp32 for per-block parity; the official pipeline in bf16 for sampler/e2e),
MLX core 0.32.4. Tests run with MLX_CONV_WINOGRAD=0, upstream no-fast-math metallib, fp32 compute on bf16 weights.

## Parity (relL2; fp32 compute unless noted)
| block | relL2 | bound |
|---|---|---|
| Gemma 4 12B hidden states [1,24,47,48] | 6.7e-7 / 3.8e-6 / 3.8e-7 / 1.8e-7 | 5e-3 |
| feature extractor v/a, connector ctx v/a | 6.7e-6, 8.4e-7 / 7.9e-7 | 5e-3 |
| tokenizer ids+masks (Swift vs Python, 3 prompts) | exact | exact |
| bf16 Gemma padded-1024 vs unpadded | exact (finite) | 2e-2 |
| DiT patchify 0; timestep sinusoid 5.5e-8, freq table exact; RoPE tables ~4e-8 | | |
| DiT blocks 0/47 and head velocity (video/audio) | 3.2e-6 / 1.4e-6 | 1e-5 |
| sampler: 8 stage-1 + 3 stage-2 steps, fed noise, bf16, video+audio | bit-exact | exact |
| spatial upsampler x2 | 5.8e-6 | 1e-5 |
| conv video decoder | 2.0e-6 | 4e-6 |
| audio VAE decoder mel | 3.8e-7 | 1e-6 |
| vocoder + BWE waveform | 1.6e-5 | 3e-5 |
| chunked video decode, ctx covers clip | exact; ctx 4 latent frames: 7.9e-4 (random worst case) | 2e-3 |
| bf16 DiT blocks 0/47 vs ref bf16 distance (ratio) | 1.09/1.34/1.03/0.96 | 1.5x |
| bf16 full 48-layer DiT, 11 calls, vs Swift fp32 anchor: ratio to ref-bf16's own distance | max 1.54 | 2.0x (set after observing; see below) |

## Findings worth keeping
- bf16 GELU must be one rounding (torch evaluates in fp32): composing it in bf16 tripled block-0 video error.
- Additive mask -Float.greatestFiniteMagnitude rounds to -inf in bf16: padded rows -> NaN. Use -3e38.
- Torch CPU `exp` is not correctly rounded: the fp32 timestep-sinusoid table is pinned as bit patterns.
- First latent frame's tokens get keyframes_abs_pos_embedding (official, ported).
- Reference bf16 vs fp32 is itself noisy (up to 0.2 relL2 on video x0 at sigma~1): bf16 is judged against it.

## Mutation
DiT theta 10000 -> 10100 (x1.01): DiTParityTests 26 failures (testBlocksWithResidualDelta, testVelocityHead, ...). Reverted by
anchored exact inverse (build/agents/p1a/mutate.py).

## Open points
- Video VAE: the CONV decoder is ported (official lighter alternative). The official default diffusion decoder
  (NADiffusionDecoder) is NOT ported.
- Image-to-video (first-frame conditioning) not ported. Duration head, temporal upscaler, prompt enhancer not ported.
- bf16 full-model bound 2.0x was chosen after seeing max 1.54x; remaining gap to the reference's rounding is unexplained.
- e2e golden capture (official pipeline small shape) was killed after its last stage hung at 100% CPU; all transformer
  call inputs/outputs, noise and sigma goldens for 8+3 steps had been written and are used; no final-decode golden from it.
- Audio level follows the prompt: the fox prompt (silent scene) gives mean -54.6 dB / peak -40 dB; a loud prompt
  (street drummer, crowd cheering, seed 7) gives mean -12.7 dB / peak 0.0 dB (Hermes check 2026-12-02,
  `build/agents/p1a/check-audio.mp4`). Not a level bug. No listening test yet.
- The MP4 has not been watched; only 3 frames viewed (coherent fox).
- Bench is a single run, no repeat variance.

## Bench (M3 Ultra 96 GB, release, 768x512 / 121 frames / 24 fps, bf16 resident DiT, seed 42)
text encoder 9.9 s (MLX peak 24.5 GB) | DiT load 4.9 s (38.0 GB) | stage 1 8 steps 25.2 s (3.1 s/step, 1536 tok) |
upscale 0.5 s | stage 2 3 steps 37.0 s (12.3 s/step, 6144 tok, peak 39.9 GB) | audio decode 0.8 s | video decode
25.3 s (peak 18.2 GB, DiT freed) | total 104.4 s wall; /usr/bin/time: max RSS 40.1 GB, peak footprint 42.3 GB.

# Brief P1b additions (video VAE encoder, image conditioning, `--serve`, conversion)

Docs: `PROTOCOL.md` (final shapes), `MODEL-FORMAT.md`, `QUANT-TABLE.md` (measured per-module decisions), `FOOTPRINTS.md` (measured, single run).

## Parity (relL2; fp32 compute unless noted)
| block | relL2 | bound |
|---|---|---|
| video VAE encoder: random 17 frames -> 3 latent frames; one image frame | 5.3e-6; 2.5e-6 | 1e-5 |
| image preprocess (resize + centre crop + range) vs official, 2 images x 2 sizes | 7e-8 .. 9e-8 | 1e-6 |
| encoded PNG -> latent (first / last frame) | 2.5e-6 / 3.4e-6 | 2e-5 |
| conditioned state, stage 1 (noised latent, clean latent, mask, positions, per-token timesteps) | bit-exact | exact |
| conditioned state, stage 2 (upsampled latent, noise scale 0.909375) | 3e-8 (mask/clean/positions exact) | 1e-6 |
| first transformer call with conditioning (blocks 0+47, real weights): patchify_proj + keyframe embedding / K=2 modulation / video velocity / audio velocity / x0 / post-process blend | 5.6e-8 / 7.7e-7 / 8.8e-6 / 1.5e-6 / 4.4e-6 / 4.4e-6 | 1e-6 / 5e-6 / 1.5e-5 / 1e-5 / 1e-5 / 1e-5 |
| q8-converted blocks 0+47 video / audio velocity vs fp32 reference | 1.49e-2 / 2.55e-3 | 2.3e-2 / 4e-3 (1.5x measured) |
| q8-converted Gemma hidden[48] / video context / audio context vs fp32 reference | 4.6e-3 / 1.08e-3 / 8.1e-4 | 7e-3 / 1.7e-3 / 1.3e-3 |
| converted tensors vs at-load `quantized(w, 64, 8)` (DiT x4, Gemma q_proj) | bit-exact | exact |

## Findings
- Official image conditioning = `ImageConditioningInput.at(path, 0)` (frame 0 replaces latent 0, mask 0) and `.at(path, frames-1)` (keyframe guide: K appended tokens,
  positions [fi, fi+1)/fps, mask 0, noisy part zero); per-token timesteps are `sigma * mask` over a compact table of the distinct mask values; after every ancestral step the
  fp32 result is blended with the clean latent by the mask (`post_process_latent`); `clear_conditioning` drops the appended tokens. The first latent frame's tokens get the keyframe
  embedding in every case (already ported in P1a).
- Official stills are re-compressed with H.264 at CRF 18 (LTX-2.4+ default) before encoding; libx264 is not available without ffmpeg, so the engine uses CRF 0 (the official API allows it):
  encoded-latent relL2 0.043 / 0.066 vs CRF 18 on the test stills. Not visually evaluated beyond the two MP4s.
- `quantize(model:)` on the whole Gemma model crashes (`mismatchedContainers layers`) because layers 40-47 have no `v_proj` (sparse array); quantize per layer instead.
- At the output of a single Linear, 8-bit affine error is 1.5x-5x the bf16 rounding of that Linear for EVERY block Linear (q6: 3.6x-14x): the "exceeds the bf16 reference distance" rule only
  has content at model-output level (see `QUANT-TABLE.md`).
- MLX peak (active buffers) at 1408x768 video decode reads 47.9 GB while the kernel footprint high-water of the whole process is 31.5 GB (q8): large lazily-touched buffers. Use the kernel number.

## Mutation (P1b)
Conditioning mask dropped (conditioned tokens treated as noisy): `ConditioningParityTests` 15 failures in 3 tests (stage-1 state, stage-2 state, first transformer call), reverted by the exact
inverse (`build/agents/p1b/mutate.py fwd|rev`).

## Open points
- Cancel is honoured at step / chunk / load boundaries, not inside one transformer step.
- The model is loaded per request (nothing stays resident between requests; DiT load 0.6-10 s depending on the page cache).
- The DiffVAE decoder is ported untiled (section below) and wired into the pipeline as a per-job choice (section "Video decoder selection"). Duration head, temporal upscaler, IC-LoRAs, A2V, keyframes beyond first/last are not ported.
- No quality study beyond the single-probe tables; the q6 / q8 videos were not compared visually.

## P4 decode notes

- The video VAE decodes each 3D conv as per-temporal-tap 2D convs (MLX `small_kd_conv_3D`). Those 2D 3x3 convs take MLX's Winograd path (C and O multiples of 32) unless `MLX_CONV_WINOGRAD=0`: Winograd allocates 2-3x the activations in temporaries and rounds differently from the direct conv the goldens use. The engine sets `MLX_CONV_WINOGRAD=0` at start (an explicit value in the environment wins): the production numerics are now the tested ones (the parity tests always ran Winograd off).
- Decode window = chunk + 2 x 3 context latent frames; chunk 2 decoded ~3.5x the clip. `DistilledPipeline.decodeChunk` budgets the window (whole clip at 768x512, 8 frames at 1344x768). A larger chunk is closer to the whole-clip decode (chunk >= clip is exact).
- `VAEOps.pixelNormSiluEps8` (compiled) is bit-identical to `silu(pixelNorm(x))` (tests). `QIS_LTX_VAE_NOFUSE=1` selects the old graph.
- Tried and dropped: compiled elementwise chains (modulate, gated residual, GELU cast) in the DiT block: stage-2 step 13.1 s fused vs 13.5 s unfused, total 39.5 / 41.3 vs 40.4 / 41.7 s: inside the run-to-run drift, reverted.

## DiffVAE decoder (D2-D6, untiled)

`QISEngine/LTX25/VAE/DiffusionVideoDecoder.swift` (+ `DiffVAEConfig`, `DiffVAEBlocks`, `NeighborhoodAttention3D`): the official COMBINED
path of `CausalDiffusionVAE` (file `ltx-2.5-video-vae-bf16.safetensors`), whole clip. `DiffusionVideoDecoder(url:computeDtype:)`,
`decode(latent (1,128,T,H,W), noise:) -> [F,H*32,W*32,3]` float32 in [0,1].

**Ported:** header config (`__metadata__.config.vae`: stage channels/depths/kernels, upsamples, stage-5 kernel, patch size, head_dim,
timestep scale, steps, output type; no shipped number is hard-coded) with a check of every expected tensor (missing key / wrong shape
named); fused `qkv` split into q|k|v; interleaved 3-axis RoPE (split 16/24/24 from head_dim, integer local positions, host fp32 tables,
rotation in fp32); neighborhood attention as a Metal kernel (one thread per query/head, fp32 online softmax, window shifted inward at the
borders, `K = min(K, L)`; Q arrives pre-scaled as with `na3d(scale=1.0)`); `NABlock` stages 1-4 with Linear + pixel-shuffle upsamples (first
frame dropped at temporal stride 2); latent size floor (edge pad, crop after), ghost last-frame pad (2 frames) and its crop from the
context; stage 5 (8 combined blocks: context inject, AdaLN from `t_embedder` + shared AdaLN + per-block table, ungated residuals); single
step at t=1 returning x0; the Euler loop of D0 §1.6 when the header asks for more steps or `v` output (NOT exercised: the shipped file is 1 step x0);
`norm_out`, `conv_out`, unpatchify, `(x+1)/2` clamp (in float32, the official one is in the latent dtype), content crop.
SwiGLU is token-chunked from a byte budget (`mlpBudgetBytes`, 1 GiB for gate+up+product); RoPE runs in T slabs of 256 MiB fp32 temporaries.
Noise is an input (`noise:` channels-first, shape `noiseShape(forLatentShape:)` = the stage-5 canvas); nil draws from `MLXRandom`
(seeded, NOT the torch generator stream).

**Not ported:** keyframe decoding, the CHUNKED pathway (it differs from COMBINED by 0.3 at the W borders in the official code, root cause not
analysed), batch > 1. Tiling is in the next section (D7); pipeline integration in "Video decoder selection" (D8a) and D7.

**Parity** (`LTXDiffVAEParityTests`, fp32 compute vs fp32 CPU goldens, latent 1x128x4x8x8 -> 25x256x256, fed noise): every per-block
tensor within relL2 2e-6 (NA kernel 1.4e-7 on the goldens, 8.7e-7 at K=11^3); final frames maxAbs 3.2e-6 / relL2 4.5e-7.
bf16 compute: relL2 3.38e-3 vs the fp32 golden, the torch bf16 reference is 3.53e-3 from the same golden (ratio 0.96; bound 1.5x). The torch bf16
witness comes from `tools/goldens/diffvae_bf16_witness.py` (CPU, same fed noise), stored as `goldens/ltx25/diffvae_bf16/out_fhwc_bf16.npy`.

**Bench** (768x512x121, latent 16x16x24, random bf16 latent, M3 Ultra, release, `MLX_CONV_WINOGRAD=0`, `qis-bench ltx25 --diffvae-decode --which diff|conv|conv-chunked`):
DiffVAE 21.5 s (MLX peak 16.0 GB, process footprint 17.9 GB); conv whole clip 7.4 s (14.6 GB, 15.7 GB); conv chunked as the pipeline decodes it (chunk 2, context 3)
24.2 s (8.5 GB, 9.9 GB). The 8 stage-5 NA blocks were estimated at 14.7 s in the D4 spike; they dominate.

## Video decoder selection (D8a)

- Job field `videoDecoder: "diffusion" | "conv"` (`LTXVideoDecoderKind`, PROTOCOL.md). Absent: `diffusion` when the model has the DiffVAE file, else `conv`, so the published models (conv file only) behave as before.
- `LTXSource` finds the video VAE files by header, never by name: `LTXVideoDecoderKind.detect(file:)` reads `__metadata__.config` and calls a file DiffVAE when `vae._class_name == "CausalDiffusionVAE"`; every other file (or unreadable header) is conv. `diffusionVideoVAE` / `convVideoVAE` expose both; `videoVAE` (video encoder for image conditioning, latent statistics, upscaler stats) is the conv file when present, else the DiffVAE one (encoder + statistics are byte-identical in both, 86/86 tensors).
- `resolveVideoDecoder` runs at the start of `generate`, before any load: a kind whose file is absent is a `weights` error naming the missing file.
- `diffusion` decodes with `DiffusionVideoDecoder.decodeTiled` under a memory budget (D7 section; untiled when the clip fits); the stage-5 noise is `MLXRandom.normal(key: key(seed * 1_000_003 + 0xD1FF))`, i.e. the engine RNG from the clip seed, NOT torch-identical (parity with torch is only at fed noise, D2). `conv` keeps the chunked path.
- Residency keeps the decoder that was used: `LTXResidency.prepareVideoDecoder(_:)` drops the other one (`diffusionDecoder` / `videoDecoder` slots). The fingerprint includes the two video VAE file paths.
- Bench: `qis-bench ltx25 ... --video-decoder diffusion|conv [--video-vae <file>]` (`--video-vae` only with `--converted`; the file is classified by header like the model's own and wins over it). It prints the decoder, the file, the decode wall time and the MLX peak of the decode stage.

## DiffVAE tiled decode with a memory budget (D7)

Untiled DiffVAE at 1344x768x241 is 123.5 s and 82.9 GB MLX peak; the transformer stays resident in the app, so the decode takes a byte budget.
`DiffusionVideoDecoder.decodeTiled(_:noise:budgetBytes:isCancelled:onFrames:)` (`VAE/DiffusionVideoDecoder+Tiled.swift`, schedule + planner in
`VAE/DiffVAETiling.swift`); `planTiling(latentShape:budgetBytes:)` gives the plan. Frames stream out in float32 slices of at most 256 MB, in order.

**Official scheme, reproduced** (`diffusion_video_decoder.py:1460`, `diffusion_tiling.py`, `tiling.py` @ c3a7efb1; file:line in `build/agents/d7/REPORT.md`):
stages 1-3 once on the whole volume; stages 4-5 per tile on the stage-4 INPUT grid (one cell = 2 frames x 8 x 8 px). Overlaps derived from the header
like the official code: halos stage 4 (2,4,4), stage 5 (20,20,20) cells -> **40 frames / 160 px** (20 cells); min tile (6,6,6); `split_by_size` with the grown
short last tile; causal temporal propagation (non-origin tiles start one frame early, the leading duplicate frame is dropped only on the origin tile; the
last tile also takes the ghost cells and crops them after the up3 hop); trapezoid masks `i/(r+1)`; temporal groups share a full-HxW accumulator
(fp16 for bf16 compute as the official `accumulator_dtype_for`, fp32 for fp32), only the exclusive frames are emitted and the trailing overlap is kept as a stub.
When the masks are not complementary (official `masks_are_complementary`; e.g. a grown short last tile) a float32 weight buffer and a division at emit are used.

**Noise:** one whole-clip pixel volume (the stage-5 canvas, `noiseShape(forLatentShape:)`, bf16 from the pipeline); every tile takes its slice
(`x_t_init[out_coords]`, edge-extended to the stage-5 canvas), so a seed gives the same noise whatever the tiling. (The shipped 1-step-x0 official
code draws fresh per-tile torch noise instead; the capture stage runs the official function with only that switch forced off so the noise can be fed.)

**Budget model** (`DiffVAEMemoryModel`, derived from the stage shapes, nothing per resolution): resident stage-4 feature + whole-clip noise + accumulators
(`H*W*3*accBytes*(tile frames + overlap)`) + 256 MB emit slice + one tile = `tokens5 * c5 * dtypeBytes * 8` + the 1 GiB MLP chunk (8 = measured
6.6-8.9 per token-channel, official `chunked_eager` uses 5 with its own kernels); stages 1-3 (never tiled) = input + 2 x projection output + MLP chunk per hop. Tile sizes
are searched on the official grid (multiples of 4 cells = 8 frames / 32 px, above the overlap), minimum overlap waste (`processed / unique volume`) among
those whose modelled peak fits. The whole clip is decoded untiled (identical to `decode`) when its estimate x 1.1 fits. If even the smallest tile exceeds the budget
the plan says `fits == false` and uses it.

**Pipeline budget rule** (`LTXDistilledPipeline.diffusionDecodeBudget`): `0.8 x RAM - MLX memory live at decode time - 10 GB`, clamped to [6, 36] GB. The conv path
sizes its window from a constant (`decodeChunk`, 8100 tokens per frame); the DiffVAE cost is dominated by what is resident, so the rule reads `Memory.activeMemory`
(a q8 model keeps DiT + text encoder + VAEs, ~45 GB, on a 96 GB machine: 21 GB; the bf16 snapshot has released the DiT: 36 GB cap). The log line `[decode] DiffVAE budget ...`
prints the budget and the plan.

**Parity** (`LTXDiffVAEParityTests`, fp32, latent 1x128x9x12x12 -> 65x384x384, fed noise, official `TileSizeConfig` 56 f / 272 px tiles with the official 40 f / 160 px overlaps = 2x2x2 tiles):
tiled frames vs the official tiled decode maxAbs 5.7e-6, relL2 4.3e-7 (bounds 5e-4 / 1e-5); tile coordinates exactly equal and masks <= 6e-8 on four schedules
(incl. 1344x768x241 = 56 tiles and a grown last tile); one-tile layout == untiled decode exactly. Information: tiled vs untiled (Swift and official alike) maxAbs 2.6e-2, relL2 1.6e-3 at this
small shape (reported, not analysed), so a tiled decode is a close, not identical, render.
Golden stage: `ltx25_capture.py diffvae_tiled` (CPU fp32, peak RSS 12.9 GiB, 245 s).

**Bench** (release, M3 Ultra, one process each under `/usr/bin/time -l`, `qis-bench ltx25 --diffvae-decode --which diff --budget-gb N`, bf16, MLX peak includes ~0.8 GB weights):


| clip | budget | plan | wall | MLX peak | footprint |
|---|---|---|---|---|---|
| 768x512x121 | 12 GB | 2 tiles (61x64x60 cells, waste 1.25) | 25.9 s | 11.7 GB | 13.2 GB |
| 768x512x121 | 20 GB | untiled | 21.6 s | 16.0 GB | 18.1 GB |
| 1344x768x241 | 12 GB | 36 tiles (56x40x72, waste 2.98) | 293.9 s | 12.5 GB | 14.1 GB |
| 1344x768x241 | 20 GB | 10 tiles (72x96x52, waste 1.84) | 186.6 s | 20.5 GB | 21.5 GB |

Untiled 1344x768x241: 123.5 s, 82.9 GB. Every run stays within budget + weights (~0.8 GB) + 2 GB.

