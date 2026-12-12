# qis-engine `--serve` protocol, version 1

The app (`QISCore.EngineHost`) talks to one persistent `qis-engine --serve` process over pipes.
One JSON object per line, UTF-8, `\n`-terminated. **stdout carries protocol lines only**; every log
line goes to stderr (the host redirects it to `logs/engine.log`).

## Lifetime

- Started by the host with `posix_spawn` in its own process group (`POSIX_SPAWN_SETPGROUP`).
- On start it prints `ready` before reading anything.
- It exits (status 0) on `quit`, on EOF on stdin, when its parent disappears (`getppid() == 1`, polled
  every 2 s), and after `--idle-exit SEC` seconds without a request (default: never; the host owns the
  idle policy). It never outlives the app.
- The host stops it with `quit`, then `SIGTERM` to the group after 3 s, then `SIGKILL` 10 s after the `SIGTERM`
  (`EngineHost.stop`, `escalateTermination`). On app quit the host sends `quit`, closes stdin and does not wait
  (`AppModel.shutdownOnQuit`): the engine's own EOF and parent checks above are what end it, within about 2 s.
- Environment: `QIS_MLX_METALLIB` (absolute path of an alternative `mlx.metallib`, e.g. upstream MLX's no-fast-math build for parity runs; the one name for every family, `ltx25` included). For an `ltx25` request the engine sets `MLX_CONV_WINOGRAD=0` for the duration of the request unless the environment already sets it (the video VAE's 3x3 convs otherwise allocate 2-3x the activations and round differently from the goldens); other families are unaffected by the engine, but the app's host starts every engine with `MLX_CONV_WINOGRAD=0` unless the environment sets it (`EngineHost.swift:1216`), so in the app the setting holds for every family.
- System memory pressure releases the resident models (see **Residency**).

## Requests (stdin)

| `cmd` | Fields | Meaning |
|---|---|---|
| `generate` | see below | Run one prompt for one or more seeds: images (the image families) or clips (`ltx25`, video with sound). Rejected with `error` (`code: "busy"`) while another `generate`, `convert`, or `rewrite` runs. |
| `convert` | see below | On-device conversion (`h3image`, `anima` only; `ltx25` is published ready-made and refused): stream-convert the upstream files, given as a file map, to MLX affine prequantized components plus the converter's `qis-model.json` record in `out` (`MODEL-FORMAT.md`). Rejected with `error` (`code: "busy"`) while a `generate`, `convert`, or `rewrite` runs (one GPU job). Unloads any resident model (including any resident rewriter) first. |
| `rewrite` | see below | Expand a user prompt for a target image model using the local rewriter LLM (the store Stylus 4B, or a developer folder model). Rejected with `error` (`code: "busy"`) while a `generate`, `convert`, or `rewrite` runs. |
| `cancel` | `id` | Cooperative: honoured between load phases, between denoising steps, between tensors during `convert`, and between tokens during `rewrite`. A stale id is ignored. |
| `unload` | — | Release every loaded model including any resident rewriter (`Memory.clearCache()`), answer `unloaded`. Rejected while busy. |
| `quit` | — | Exit after the current step/tensor boundary (a running request ends with `cancelled`). |

Any other `cmd` (the former `upscale` included: upscaling belongs to Quantum Upscaler) is answered with `error`, `code: "invalid"`, `message: "unknown command '<cmd>'"` and the request's `id` when it has one.

`generate` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"krea2"` \| `"ideogram46"` \| `"h3image"` \| `"qwen21"` \| `"flux3"` \| `"anima"` \| `"fibo2"` \| `"moss"` \| `"ltx25"` \| `"wan22"` | yes | `ltx25` and `wan22` are the video families: they take `clips` instead of `images` and their own fields, see **`ltx25`: video** and **`wan22`: video** below. The rest of this table is for the image families. |
| `weights` | object | yes | Production: `{"models": [{modelId, variant, bits, groupSize, files}, ...]}`, files by logical path (see **`weights`: the job contract** below). The old `{"converted": <dir>}` form is refused with `code: "invalid"`. Original unquantized snapshots (`{"root": <snapshot dir>}`, H3 also `"textEncoder": <dir>`, Anima/Fibo 2.0 also optional `"companion": <dir>`) remain supported only for parity tests. Paths are absolute; the engine never downloads. |
| `prompt` | string | yes | Fibo 2.0: a JSON caption or plain text, as its pipeline accepts. Ideogram 4.6: plain text, or a JSON caption (text-to-image schema, or the edit schema with one top-level `instruction_caption`) that passes `Ideogram46CaptionVerifier` (a JSON prompt with issues is `invalid`; a prompt that does not start with `{` is not checked). The prompt reaches the text encoder verbatim. MOSS-Image accepts natural language, tag sequences, and JSON layouts (English & Chinese text). |
| `width`, `height` | int | yes | Validated per family (multiples, bounds; `qwen21` requires >= 32 and multiples of 32; `flux3` requires >= 16 and multiples of 16; `anima` requires 512..1536 and multiples of 16; `fibo2` and `moss` require 16..8192 and multiples of 16; `ideogram46` requires each side 256..8192, multiples of 16, at most 4096 × 4096 pixels in total and an aspect ratio of at most 6:1); invalid → `error` `code: "invalid"`. |
| `images` | array of `{"seed": uint64, "out": string}` | yes (image families; refused for `ltx25`) | 1..16 entries. Seeds are always concrete (the app draws them). `out` is an absolute `.png` path, written atomically (`<out>.part` then rename). The prompt is encoded **once** for all entries. |
| `steps` | int | no | Not accepted for `ideogram46` (the preset sets the 12 steps; `invalid`). Krea 2 (default 8), Qwen-Image 2.1 (default 40), FLUX 3 Image Klein (default 16), Anima (default 30 for `aesthetic`, 10 for `turbo`), Fibo 2.0 (default 50 for `dev`, 4 for `turbo`), or MOSS-Image (default 50; validated in `1...218` on its trained 1000-step snapped schedule). |
| `sampler` | `"er_sde"` \| `"euler"` | no | Krea 2 only (default `er_sde`). |
| `preset` | string | no | Ideogram 4.6 (`V4_6_TURBO_12` only, which is also the default: 12 steps, CFG-free, mu 1.25, std 2.25, alpha 0.25). Other families ignore it. |
| `variant` | `"aesthetic"` \| `"turbo"` (Anima), `"dev"` \| `"turbo"` (Fibo 2.0) | Anima & Fibo 2.0 (required) | Required for `anima` (`aesthetic` \| `turbo`) and `fibo2` (`dev` \| `turbo`), rejected for other families. Selects the default steps/guidance and, for Anima, which transformer of the one Anima model runs (`transformer_aesthetic/` or `transformer_turbo/`). Fibo 2.0 models carry a single `transformer/` (`fibo-2-dev`, `fibo-2-edit-turbo`); `variant` does not choose a component there. |
| `minArea` | int | no | H3-Image only (default as the pipeline). |
| `negativePrompt` | string | no | Qwen-Image 2.1, Anima, Fibo 2.0, and MOSS-Image only (rejected for other families, `ideogram46` included: it has no unconditional branch). For `fibo2` `dev`, defaults to Bria's T2I/edit negative caption when omitted; ignored for `fibo2` `turbo`. For `moss`, defaults to `""` (empty negative prompt with chat template; negative CFG branch skips transformer layer 22). |
| `guidance` | float | no | Qwen-Image 2.1, Anima, Fibo 2.0, and MOSS-Image only (rejected for other families; finite float >= 0; defaults: `1.0` for `qwen21`, `anima` `turbo`, and `fibo2` `turbo`; `3.0` for `moss`; `4.5` for `anima` `aesthetic`; `5.0` for `fibo2` `dev`). |
| `init` | `{"image": string, "strength": float}` | no | Image-to-image initialization, supported for `krea2` and `anima` only (refused with `code: "invalid"` for `qwen21`, `flux3`, `ideogram46`, `h3image`, `fibo2`, and refused if combined with `references`). `image` is an absolute path to an existing PNG (resized with Lanczos-3 to `width × height` if dimensions differ and VAE-encoded once across batched seeds). `strength` is in `[0, 1]` and follows mflux `--image-strength` retention semantics: `0` starts from pure noise (all `steps` run); `strength > 0` starts at schedule index `start = max(1, floor(steps * strength))` with `(1 - sigma[start]) * clean + sigma[start] * noise`, running `actualSteps = steps - start` denoising steps (higher strength retains more of the input image; e.g. Krea 2 `steps: 8, strength: 0.4` → `start = 3`, 5 steps; Anima Turbo `steps: 10, strength: 0.4` → `start = 4`, 6 steps). `step` and `preview` events report `1..actualSteps` out of `actualSteps`. |
| `references` | array of string | no | Reference-image editing, supported for `qwen21` (1..10 PNGs), `flux3` (1..10 PNGs), `fibo2` (1..5 PNGs), and `ideogram46` (no count limit: a **token budget**, see below) only (refused with `code: "invalid"` for `krea2`, `anima`, `h3image`, if empty or exceeding the per-family limit, if any path is missing/non-absolute, or if combined with `init`). Combinable with batched `images` (seeds) and `preview: true`. Reference images are preprocessed and encoded once across all seeds in the batch. |
| `preview` | bool | no | Optional (default `false`). When `true`, after each denoising step the engine projects the predicted clean latent to latent-resolution RGB via a per-family linear map (no VAE decode), writes a small JPEG to a request-scoped temporary directory, and emits a `preview` event. The temporary directory is removed before the terminal event (`done` \| `cancelled` \| `error`). |
| `loras` | array of `{"modelId": string, "weight": float, "files": {logical: abs}}` | no | `krea2` only (`invalid` for any other family). Style LoRAs applied at run time; see **`loras`: Krea 2 LoRAs** below. Empty array = none. |
| `contentFilter` | `{"weights": string, "threshold": float?}` | no | Every family, images and clips (ADR 0008). `weights` is the absolute path of the classifier's `model.safetensors` (store model `content-filter-freepik`, or its folder), `threshold` in `(0, 1]` (default 0.5). When present, the engine scores each output right after writing it (images: the written PNG; clips: the first, the last and every 8th frame of the written MP4, the whole clip counts as flagged if any sampled frame is, a frame that cannot be decoded counts as flagged) and puts the verdict on that output's `image` / `clip` event and in `done.clips[]`. The classifier is loaded on the first score and stays resident with the other models (released by `unload`, memory pressure and `convert`). A malformed object is `invalid` before any weight is touched. The engine only measures; the app decides what is shown or saved (QIS writes `out` into a quarantine folder and moves an output into the library only when it passed). |

`ideogram46` (Ideogram 4.6 dev, edit model; family code `Ideogram46*` in the engine, reference ideogram-oss/ideogram4.6 @ `8d4685de`):

- One preset, `V4_6_TURBO_12`; 12 Euler steps, one transformer pass per step, no CFG, no negative prompt, no `guidance`, no `steps`.
- Text-to-image without `references`; with `references` it edits. Each reference is read as RGB (alpha dropped), its sides snapped **down** to multiples of 32
  (bicubic resize; larger than 4096 × 4096 pixels is scaled down first), VAE-encoded and grouped 4 × 4 into 512-dim tokens: **one reference token covers
  32 × 32 pixels**. All references of one request share a budget of **20 480 tokens** (a 1024² image is 1 024 tokens, a 2048² image 4 096). Over budget,
  or a snapped reference outside the output size rules (each side 256..8192, ≤ 4096² pixels, ≤ 6:1) → `error` `code: "invalid"` naming the sizes and
  `exceeding max_reference_tokens=20480`, before any weight is loaded. The prompt of an edit has no assistant prefix in its chat template.
- `width` and `height` are required by this protocol (the engine itself can derive them from the first reference). If the output has exactly the size of
  the first reference, **snapback** (default on in the reference, plan I-D5) restores the unchanged pixels from that reference: Gaussian blur σ = 8,
  change threshold 15, feather 60, Lab shade match, CPU only.
- `images[].out` is written from the final 8-bit image (`round((x + 1) · 127.5)`), after snapback.
- Weights: the converted layout only (`weights.models[]`); the upstream diffusers checkpoint is converted first (`qis-bench convert ideogram46`), which fuses
  `attention.to_q/to_k/to_v` into `attention.qkv` (rows [q; k; v]) and renames `attention.to_out.0` to `attention.o`. `weights.root` is refused (`invalid`).
- The vision tower of the text encoder is not loaded and not stored; the final norm is not loaded.

Example (two references, batched seeds; `…` stands for the other shards):

```json
{"cmd":"generate","id":"g8","family":"ideogram46","prompt":"{\"instruction_caption\":{\"high_level_instruction\":\"Make the sky a deep purple sunset.\",\"content_change_instructions\":[{\"type\":\"recolor\",\"desc\":\"The sky becomes deep purple.\"}],\"content_that_stay_the_same\":[],\"style_change_instructions\":[],\"style_that_stay_the_same\":[]}}",
 "width":1024,"height":768,"preset":"V4_6_TURBO_12","references":["/abs/photo.png","/abs/style.png"],"preview":true,
 "images":[{"seed":1,"out":"/abs/1.png"},{"seed":2,"out":"/abs/2.png"}],
 "weights":{"models":[{"modelId":"ideogram-4.6-dev","variant":"q8","bits":8,"groupSize":64,"files":{
   "text_encoder/model-00001-of-00002.safetensors":"/store/blobs/…","text_encoder/model.safetensors.index.json":"…",
   "tokenizer/tokenizer.json":"…","tokenizer/tokenizer_config.json":"…","tokenizer/chat_template.jinja":"…",
   "transformer/diffusion_pytorch_model-00001-of-00002.safetensors":"…","transformer/diffusion_pytorch_model.safetensors.index.json":"…",
   "vae/diffusion_pytorch_model.safetensors":"/store/blobs/…"}}]}}
```

`ltx25` (LTX-2.5 distilled text/image-to-video with joint audio; reference: Lightricks LTX-2 at `c3a7efb`; code in `LTX25/`):

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id`, `family` (`"ltx25"`), `prompt`, `weights`, `preview` | | | As above. `prompt` is non-empty text. `weights`: the store job (`weights.models[]`, below). |
| `width`, `height` | int | yes | Multiples of 64 (official two-stage path: `assert_resolution` divisor 64; stage 1 runs at half size). |
| `frames` | int | yes | `8k+1`, >= 9 (the host turns a duration into frames). |
| `fps` | int | yes | 1...120 (LTX default 24). |
| `videoDecoder` | `"diffusion"` \| `"conv"` | no | Which video decoder turns the final latent into pixels. `diffusion`: the DiffVAE (`CausalDiffusionVAE`) decoder, tiled as the official code tiles it (stages 4-5, 40-frame / 160-px overlaps, trapezoid blend) when the clip does not fit a memory budget derived from the machine RAM and the resident weights, whole clip otherwise; its stage-5 noise is drawn from the clip seed through the engine RNG (not torch-identical). `conv`: the chunked conv decoder. Absent: `diffusion` when the model has the DiffVAE file, else `conv` (published models without it are unchanged). The files are found by header (`__metadata__.config` vae `_class_name`), not by name, among `video_vae/*.safetensors`. Asking for a kind whose file the model lacks is `error weights` naming the missing file, before any work. The video encoder (image conditioning) reads the conv file when present, else the DiffVAE one. One decoder stays resident; switching drops the other. |
| `firstFrame` | string | no | Absolute path of an existing image (PNG/JPEG, anything ImageIO reads). Pixel frame 0 is replaced by its latent (`ImageReplace`). |
| `lastFrame` | string | no | Closing frame, appended as a keyframe guide at pixel frame `frames - 1` (`ImageGuide`). Requires `firstFrame`. |
| `audio` | bool | no | Default true: decode the soundtrack into the MP4 (the joint audio latent is denoised either way). JSON `1` is not a bool. |
| `clips` | array of `{"seed": uint64, "out": string, "poster": string?}` | yes | 1..8 entries, one clip per seed (the prompt is encoded once). `out` = absolute `.mp4`; `poster` (optional) = absolute `.jpg`, frame 0 of the clip with its long edge scaled down to at most 640 px. All paths are unique and their parent directories are created; each file is written `<path>.part` and renamed. |

Rejected with `error invalid` (the distilled schedule is fixed, there is no CFG and no reference slot): `steps`, `guidance`, `negativePrompt`, `references`, `init`, `loras`, `sampler`, `preset`, `variant`, `minArea`, `images`; bad sizes or frame counts; `lastFrame` without `firstFrame`; an image path that is not absolute or does not exist; 0 or more than 8 clips; duplicate output paths; `out` that is not `.mp4`, `poster` that is not `.jpg`. A job whose files are missing, or whose stored widths disagree with its `bits`, is `error weights` naming the logical path. `convert` refuses `ltx25` (it is published ready-made; the publishing CLI is `qis-bench convert ltx25`).

Image conditioning follows the official `DistilledPipeline`: the still is decoded, resized so that it covers the target and centre-cropped (bilinear, torch semantics), mapped to [-1, 1], encoded by the video VAE encoder at stage-1 and stage-2 size, injected as clean latent with denoise mask 0 (per-token timesteps = sigma x mask, conditioned tokens blended back after every step). **Deviation**: the official code re-compresses the still with H.264 at CRF 18 before encoding (libx264 via PyAV); the engine encodes the 8-bit still as is (CRF 0, which the official API allows). Output file: MP4, H.264 High, yuv420p, BT.709 tags, the requested fps (12 Mb/s target); AAC 48 kHz stereo when `audio`. Written with AVFoundation, no ffmpeg.

Weights: the store job only. Logical layout of the model `ltx-2.5-distilled` (`bits` 8, 6 or 4, `groupSize` 64; every `.safetensors` file below a prefix belongs to that component, shards in logical order): `transformer/*.safetensors` (22B DiT + the two text connectors), `text_encoder/*.safetensors` (Gemma 4 12B text backbone + `text_embedding_projection.*`; the shard metadata carries `gemma_config`), `video_vae/*.safetensors` (one or both video VAE files, bf16: the conv file = conv decoder + encoder + per-channel statistics; the DiffVAE file = diffusion decoder + the same encoder and statistics, byte-identical; see `videoDecoder`), `audio_vae/*.safetensors` (audio VAE + vocoder, bf16), `upscaler/*.safetensors` (x2 latent spatial upscaler, bf16), `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json` (+ `tokenizer/chat_template.jinja`). Mixed precision is the converter's business and is read from the tensors, not from a table: the job's `bits` is the model's width; inside a 6- or 4-bit model some kinds are stored at 8 bits, and the connectors, the Gemma `o_proj` and the embeddings stay bf16 (`LTX25-QUANT-TABLE.md`). Every quantized Linear's width is derived from its stored shapes (`packed.cols x 32 / (scales.cols x groupSize)`) and must be the job's `bits` (or 8 inside a model below 8 bits); a "quantized" job with no quantized Linear is `code: "weights"`. The parity-only form `weights: {"root": <official snapshot dir>, "tokenizer": <dir>?}` (bf16; `tokenizer` defaults to `<root>/../LTX-2.5-Diffusers/tokenizer`) exists for tests and is never resident.

Example (image-to-video, two seeds; `…` stands for the other files):

```json
{"cmd":"generate","id":"v1","family":"ltx25","prompt":"A red fox walking through fresh snow at dawn, soft golden light.",
 "width":768,"height":512,"frames":121,"fps":24,"audio":true,"preview":true,"firstFrame":"/abs/first.png",
 "clips":[{"seed":42,"out":"/abs/42.mp4","poster":"/abs/42.jpg"},{"seed":43,"out":"/abs/43.mp4"}],
 "weights":{"models":[{"modelId":"ltx-2.5-distilled","variant":"q8","bits":8,"groupSize":64,"files":{
   "transformer/model-00001.safetensors":"/store/blobs/…","text_encoder/model-00001.safetensors":"…",
   "video_vae/ltx-2.5-video-vae-conv-bf16.safetensors":"…","audio_vae/ltx-2.5-audio-vae-bf16.safetensors":"…",
   "upscaler/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors":"…",
   "tokenizer/tokenizer.json":"…","tokenizer/tokenizer_config.json":"…"}}]}}
```

The pipeline is two-stage: Gemma 4 -> connectors -> 8 half-resolution steps -> x2 latent upscale -> 3 full-resolution steps (euler-ancestral, no CFG) -> conv video VAE decode in temporal chunks, audio VAE + vocoder.

`wan22` (Wan 2.2: TI2V-5B, T2V-A14B, I2V-A14B; reference: Wan-Video/Wan2.2 at `1ea34ff`; and SkyReels V3 R2V, reference images to video, reference: SkyworkAI/SkyReels-V3 at `28c771e`; code in `Wan22/`). The variant is not a request field: it is read from the model's files (`patch_embedding.weight` of the denoiser: 48 input channels = TI2V-5B, 16 with the two expert folders = T2V-A14B, 36 = I2V-A14B, 16 with one `transformer/` folder = SkyReels R2V). No sound.

| Field | Type | Req. | Notes |
|---|---|---|---|
| `id`, `family` (`"wan22"`), `prompt`, `weights`, `preview` | | | As above. `weights`: the store job only (no `root` form). `preview` is accepted and ignored (no preview map for the Wan latents yet: no `preview` events). |
| `width`, `height` | int | yes | Multiples of 32 for TI2V-5B (VAE stride 16 x patch 2), of 16 for the A14B models (stride 8 x patch 2). |
| `frames` | int | yes | `4k+1`, >= 5 (official: 121 for TI2V-5B, 81 for the A14B models). |
| `fps` | int | yes | 1...120; the MP4 timing only (official: 24 for TI2V-5B, 16 for A14B). |
| `firstFrame` | string | no | Absolute path of an existing image. TI2V-5B: optional (image-to-video; the frame is resized to cover the canvas and centre-cropped, `best_output_size` rule when the canvas is the official one); I2V-A14B: required; T2V-A14B: refused. A14B: the frame is centre-cropped to the canvas aspect, bicubic-resized, encoded together with zeros for the other frames, and concatenated with a 4-channel mask as the 20 extra input channels. |
| `references` | array of string | no | SkyReels R2V only (required there, 1...4 entries; refused for the other variants): absolute paths of existing images, the subject(s) to keep: they are **not** first frames. Each image is fitted inside the canvas keeping its aspect (Lanczos) on a white background, encoded by the VAE to one latent frame, zero-padded to 4 slots, and appended to the video latents on the frame axis; the video does not start from them. |
| `negativePrompt` | string | no | Default: the official Chinese negative prompt (`sample_neg_prompt`). Unused with `lightning`. |
| `steps` | int | no | 1...100; default 50 (TI2V-5B) / 40 (A14B) / 8 (SkyReels R2V). Refused with `lightning`. |
| `guidance` | number | no | 1...20; default 5 (TI2V-5B), (3, 4) low/high-noise expert for T2V-A14B, 3.5 for I2V-A14B, 1 for SkyReels R2V (no CFG: one forward per step; above 1 the pipeline's text guidance runs 3 forwards per step with the image guidance fixed at 1, so 2 effective). Refused with `lightning`. |
| `lightning` | bool | no | A14B only: the 4-step Lightning schedule of lightx2v (`denoising_step_list` [1000, 750, 500, 250], shift 5, Euler, no CFG: one forward per step, 2 steps per expert) with the Lightning LoRA pair of each expert (`lora_high_noise/`, `lora_low_noise/` in the job) applied at run time on the q8 weights. Refused when the job has no LoRA files or the model is TI2V-5B. |
| `clips` | array | yes | As for `ltx25`. |

Rejected with `error invalid`: `audio`, `lastFrame`, `videoDecoder`, `init`, `loras`, `sampler`, `preset`, `variant`, `minArea`, `images`; sizes or frame counts off the grid; a missing first frame for I2V-A14B, a first frame for T2V-A14B; `references` for any variant but SkyReels R2V, none or more than 4 for it, a first frame for it; `lightning` with `steps` / `guidance` or on TI2V-5B; a path that is not absolute or does not exist; bad `clips`. A job whose files are missing is `error weights`.

Events: `loading` / `loaded` for `text_encoder`, `vae` (first-frame / reference-image encoder and decoder), `transformer` (SkyReels R2V: one denoiser; A14B: `high-noise expert`, then `low-noise expert`, loaded when the timestep crosses the boundary, so exactly one expert is resident); `stage` per clip: `encode` (prompt, first frame / reference images), `denoise`, `decode`, `write`; `step` with `stage: "denoise"` and the actual step count (`4` with `lightning`). `clip` events have `hasAudio: false`.

Weights: the store job only. Logical layout of the model folders (`bits` 8, `groupSize` 64, q8 as `qis-model.json` records): `text_encoder/*.safetensors` (umT5-XXL encoder, q8 block Linears, bf16 embeddings and norms), `vae/*.safetensors` (one file: Wan 2.2 VAE 48 ch for TI2V-5B, Wan 2.1 VAE 16 ch for A14B), `tokenizer/{tokenizer.json,tokenizer_config.json,...}` (umT5), and either `transformer/*.safetensors` (TI2V-5B, SkyReels R2V: the Wan 2.1 14B denoiser, original Wan tensor names) or `transformer_high_noise/*.safetensors` + `transformer_low_noise/*.safetensors` (A14B) with optional `lora_high_noise/*.safetensors` + `lora_low_noise/*.safetensors` (the Lightning files, bf16 as published).

Memory: one denoiser resident at a time (TI2V-5B 5.1 GB q8; one A14B expert 15 GB q8 plus a 0.6 GB LoRA; SkyReels R2V 15.4 GB q8, the whole 14B denoiser); the text encoder (6 GB q8) is released before the denoiser loads and the denoiser before the VAE decode. Measured peaks (MLX active, `WAN-PORT-NOTES.md`) are in the table there. Output file: MP4, H.264, yuv420p, the requested fps, no audio track (`MP4Writer`).

Example (image-to-video, Lightning, one clip):

```json
{"cmd":"generate","id":"w1","family":"wan22","prompt":"The fox turns toward the camera and trots forward through the snow.",
 "width":832,"height":464,"frames":33,"fps":16,"lightning":true,"firstFrame":"/abs/first.png",
 "clips":[{"seed":3,"out":"/abs/3.mp4","poster":"/abs/3.jpg"}],
 "weights":{"models":[{"modelId":"wan-2.2-i2v-a14b","variant":"q8","bits":8,"groupSize":64,"files":{
   "text_encoder/model-00001.safetensors":"/store/blobs/…","vae/Wan2.1_VAE.safetensors":"…","tokenizer/tokenizer.json":"…",
   "transformer_high_noise/model-00001.safetensors":"…","transformer_low_noise/model-00001.safetensors":"…",
   "lora_high_noise/model.safetensors":"…","lora_low_noise/model.safetensors":"…"}}]}}
```

`convert` fields (on-device conversion; `h3image` and `anima` only, every other family is published ready-made and is refused with `code: "invalid"`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"h3image"` \| `"anima"` | yes | |
| `weights` | `{"files": {upstreamPath: absolutePath}}` | yes | The upstream files as a file map; the key is the path in the upstream repo, the value any absolute file (a store blob has no extension). No directory is listed and `root` / `textEncoder` / `companion` are refused. `h3image`: `transformer_diffusers/*.safetensors` (shards in logical order; optional `config.json`), `vae_diffusers/diffusion_pytorch_model.safetensors` (optional `config.json`), `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json` (+ `vocab.json`, `merges.txt`, ...). `anima`: `split_files/diffusion_models/anima-aesthetic-v1.1.safetensors`, `split_files/diffusion_models/anima-turbo-v1.0.safetensors`, `split_files/text_encoders/qwen_3_06b_base.safetensors`, companion `vae/diffusion_pytorch_model.safetensors` (optional `vae/config.json`), `tokenizer/tokenizer.json` (+ siblings), `t5_tokenizer/tokenizer.json` (+ siblings). A missing key or a file not on disk → `code: "weights"` naming the logical path. |
| `bits` | `8` \| `6` \| `4` | yes | Target MLX affine bit width (group size 64). Every family offers all three. At 4 bits `anima` and `ltx25` are **mixed 4-bit** (sensitive kinds stay at 8 bits inside the model, see the Anima row of `MODEL-FORMAT.md` and `LTX25-QUANT-TABLE.md`; the width of each Linear is read from its stored shapes, nothing in the request changes). A width other than 8, 6 or 4 is refused with `code: "invalid"`. |
| `out` | string | yes | Absolute output directory (inside the store's tmp). Written to `<out>.partial/` and renamed atomically on completion; removed on cancel or error. |
| `modelId`, `sourceRepo`, `sourceRevision` | string | no | Recorded in `qis-model.json`. |

There is no `variant`: Anima converts **both** transformers (`transformer_aesthetic/`, `transformer_turbo/`) plus the shared text encoder, `text_conditioner/`, tokenizers and VAE in one run (one model with a toggle); `h3image` converts transformer + VAE + tokenizer and **no text encoder** (the published `qwen3-vl-32b-text-encoder` is used, ADR 0006). `out` then holds the component folders and `qis-model.json` (paths, bytes, sha256, bits, groupSize, per component), which the app turns into a store manifest. Progress: `convert_progress` events; cancel honoured between tensors; terminal `converted`.

`rewrite` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `weights` | object | yes | `{"models": [one entry]}` for the rewriter: `stylus-4b` (the store) or `custom-rewriter` (a developer folder). `files` holds `model/config.json`, `model/*.safetensors` (+ index), `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json` (+ `tokenizer/chat_template.jinja`, `tokenizer/generation_config.json` when the folder ships them) and `model/stylus.json` when the model is a Stylus. `bits` / `groupSize` are checked against one quantized Linear of the shards before loading. The engine links the files, flattened, into a per-engine view directory because mlx-swift-lm only loads from a folder; the view is removed on unload and on engine exit. |
| `target` | `"krea2"` \| `"qwen21"` \| `"flux3"` \| `"h3image"` \| `"anima"` \| `"ideogram46"` \| `"fibo2"` \| `"moss"` \| `"ltx25"` \| `"wan22"` | yes | Selects the system prompts and output guarantees. `ltx25` is the LTX-2.5 video target: the generic format uses `ltx25.txt` (the official `gemma4_t2v_system_prompt.txt` of Lightricks/LTX-2, verbatim; text-only, so the t2v prompt serves every clip), the user turn `user prompt: <idea>`, greedy decoding, 600 tokens (as the official helper); Stylus uses target `ltx` (`Target: ltx, 5 s`) with a 1,100-token budget. Generic format (no `model/stylus.json` marker, a custom folder): the canonical prompt under `Resources/rewrite/` (`general.txt` + QDS register rule for `krea2`/`flux3`/`h3image`/`moss`, `qwen21.txt`, `anima.txt`, `ideogram4.txt`, `fibo2.txt`). Stylus (`model/stylus.json` with `promptFormat: 1`): the verbatim Stylus system prompt plus a `Target: <name>` line (HF-USAGE), greedy decoding, the per-target token budgets, and the `anima` repetition penalty. An unknown `promptFormat` is an error. |
| `prompt` | string | yes | Non-empty user prompt to expand. |
| `durationSeconds` | number | no | The clip length of a video target (`ltx25`, `wan22`); Stylus rounds it to whole seconds (min 1) and appends it to the target line (`Target: ltx, 5 s`). Positive; ignored by the generic format and by image targets. |
| `referenceSubject` | boolean | no | `wan22` only (any other target: `error invalid`); default false. The clip's subject comes from reference images the rewriter cannot see (SkyReels V3 R2V, 1-4 reference images): the engine adds a fixed English note to the **system prompt** (`StylusPrompts.referenceSubjectInstruction`: *The subject comes from reference images the reader cannot see: refer to it only in the words of the idea, and never describe or add its appearance, species, age, clothing, hair or colours; describe action, motion, camera, setting and light.*), after the silent model note (below), each after one blank line, exactly once; the user turn (`Target: wan, 5 s` + the idea) never carries a note. Same for the Stylus and the generic format (appended to the canonical system prompt). The output guarantees check the user's original prompt, not the notes. The app sets it for a SkyReels job with enhance on; plain Wan 2.2 jobs never do. |

**`wan22` is silent.** Stylus's `wan` target is trained for the audio Wan 3.0 (and writes `No dialogue.` / `Sound: ...` lines); Wan 2.2 and SkyReels V3 R2V have no audio. So for target `wan22` (always, no flag) the engine sends the frozen Stylus system prompt verbatim, then one blank line and `StylusPrompts.silentModelNote` (*Model note: this Wan 2.2 model has no audio track, so the output has no dialogue, sound, music or audio lines of any kind, not even a line saying there is none; describe only what is seen.*), then the reference-subject note when `referenceSubject` is set. Other targets get no note. As a deterministic backstop, the `wan22` output guarantee drops whole sentences that are only about sound or dialogue (`RewriteGuarantees.dropSoundSentences`: sentences starting `No dialogue`, `No background music`, `No sound effects`, `Sound:`, `Sound of`, `Sound design`, `Dialogue:`, `Audio:`, `Music:`), never any other sentence and never one with a quote character.

Guarantees enforced in Swift before returning `done` (each failure triggers at most one deterministic retry carrying the exact validation errors back to the model, then returns `error`):
- Strips a single surrounding markdown code fence before verifying; rejects residual fences, `<think>` tags, or conversational preambles.
- `ideogram46`: the text-to-image JSON caption of Ideogram 4.6 (a text-only rewriter cannot write its edit schema, so an edit is sent as the user wrote it): passes `Ideogram46CaptionVerifier` and returns the compact normalized JSON string in `caption`. The Stylus target name is `ideogram-4.6`.
- `qwen21`: unwraps `{"rewritten_prompt": "..."}` into `prompt`.
- Verbatim text: every quoted string (`"…"`, `“…”`, `«…»`) in the user prompt appears verbatim in the output.
- Language: output is in English (stop-word ratio check matching `tools/bench/enhance_eval.py`).

### `check`: re-score existing files (ADR 0008)

`{"cmd":"check","id":…,"contentFilter":{"weights":…,"threshold":0.5?},"files":[{"path":"/abs/file","frames":n?,"fps":n?}]}`. The app asks it to re-check outputs it hid because the filter was not installed or gave no verdict. A file with `frames` is a clip (sampled frames as in `contentFilter`), otherwise an image. Answer: one `checked` event, `{"event":"checked","id":…,"results":[{"path":…,"contentFilter":{"score","flagged"} | {"error"}}]}`, in request order; a file or classifier that cannot be read gives an `error` verdict for that file. `busy` while another request runs. No generation, no residency change beyond the classifier.

## `weights`: the job contract

Every request that loads model files (`generate` for every family including img2img, edit and references,
`rewrite`) carries `weights` as a list of **store models**, each with a map from **logical path** to an
absolute file. The engine knows nothing about how the store lays bytes out: a file may have no extension, a
hash for a name, and nothing next to it. Code asks for `"transformer/diffusion_pytorch_model-00001-of-00002.safetensors"`
and gets the path the job gave for exactly that logical path.

```json
"weights": { "models": [
  { "modelId": "krea-2-turbo",          // store model id
    "variant": "q8",                    // store variant (q8 | q6 | q4 | native); informational
    "bits": 8, "groupSize": 64,         // the manifest's quantization; 0 / 0 for native (unquantized) models
    "files": { "<logical path>": "/abs/path/of/the/file", ... } }
] }
```

Rules:

- `models` is a non-empty array; `modelId` is unique per job; `bits` ∈ {0, 4, 6, 8}, `groupSize` ∈ {32, 64, 128} (0 allowed
  only with `bits: 0`); `files` is a non-empty object, keys are relative logical paths (no leading `/`, no `.` / `..`),
  values are absolute paths. `models` cannot be combined with other keys of `weights`. Anything else is `code: "invalid"`.
  The old `{"converted": <dir>}` form is refused (`invalid`); so is any `weights` that is not this shape, except the parity-only
  `{"root": …}` form on `generate`.
- **Several models for one family** (H3: the local conversion `minimax-h3-image` plus the published `qwen3-vl-32b-text-encoder`): the
  engine merges the file maps into one lookup. The same logical path in two models with different absolute paths is refused
  (`code: "weights"`); the same path with the same file (one content-addressed blob) is fine. Each component uses the
  `bits` / `groupSize` of the model its files came from, and one component cannot be spread over two models.
- **Files are found by logical path only.** A logical path the job lacks, or whose file is not on disk, is `code: "weights"`
  and the message names the logical path. The store verified sha256 and sizes; the engine does not re-check them.
- **`bits` / `groupSize` are facts about the tensors.** After a quantized component loads, one quantized Linear's
  `.scales` shape must agree (`scales.cols × groupSize == packed.cols × 32 / bits`); a mismatch, or a "quantized" job with no
  quantized Linear, is `code: "weights"`. Mixed-precision models (LTX-2.5 at 6 and 4 bits, Anima at 4 bits) are the one
  exception: each of their Linears' widths is derived from its own shapes and must be the job's `bits` or 8.
- Weights are read with one loader on `mlx_load_safetensors`, whatever the file is called. The only folder-shaped API is
  mlx-swift-lm's `loadContainer(from:)` for the rewriter, served by a view directory `<engine temp dir>/views/<key>/`
  of symlinks; tokenizers are built from the file contents, with no folder.

### `loras`: Krea 2 LoRAs

`generate` for `krea2` accepts `loras`, a list of store LoRA models. Each entry is `{ "modelId": string, "weight": float, "files": { "<logical path>": "<abs path>" } }`.
`modelId` is the adapter's identity (residency key, error messages), not necessarily a store model id: the nine Krea styles are ONE
store model `krea-2-styles` holding `lora/<style>.safetensors`, and the app sends one entry per applied style as
`{"modelId": "krea-2-styles/<style>", "files": {"lora/model.safetensors": <blob of lora/<style>.safetensors>}}`.

- **Runtime low-rank path, no merge.** Every Linear of the Krea 2 transformer (264 modules: `first`, `last.linear`, `tmlp.0/2`, `tproj.1`, `txtmlp.1/3`,
  `txtfusion.projector`, and the 8 Linears of each of the 28 blocks and 4 text-fusion blocks) gets `y = base(x) + Σᵢ weightᵢ · (x·Aᵢᵀ)·Bᵢᵀ`, computed
  in bf16 beside the base (which stays q8/q6/q4). Several LoRAs stack in job order. The file carries no alpha, so the scale is exactly `weight`.
  No `loras` (or an empty array, or only `weight: 0` entries) leaves the code path and the output identical to a job without it.
- **Store form of a LoRA** (one model, one component `lora/`): `lora/model.safetensors`, bf16, keys in ENGINE module names,
  `<module>.lora_A.weight` `[r, in]` and `<module>.lora_B.weight` `[out, r]` (e.g. `blocks.3.attn.wq.lora_A.weight`). The engine never maps
  diffusers/PEFT names while generating and reads no sidecar: `modelId`, `weight` and `files` all come in the job. The file map follows the
  `weights` rules (logical keys, absolute values, extension-less blobs); the engine asks for exactly `lora/model.safetensors`.
- **Producing it**: `qis-bench convert krea2-lora --in <peft.safetensors> --out <dir> [--model-id ID]` maps the PEFT keys
  `transformer.<diffusers module>.lora_{A,B}.weight` to engine names (`transformer_blocks.N.attn.to_q` → `blocks.N.attn.wq`, `to_k/to_v/to_gate` →
  `wk/wv/gate`, `to_out.0` → `wo`, `ff.{gate,up,down}` → `mlp.*`, `text_fusion.{layerwise,refiner}_blocks.N.*` → `txtfusion.*`, `img_in` → `first`,
  `final_layer.linear` → `last.linear`, `time_embed.linear_{1,2}` → `tmlp.{0,2}`, `time_mod_proj` → `tproj.1`, `txt_in.linear_{1,2}` → `txtmlp.{1,3}`,
  `text_fusion.projector` → `txtfusion.projector`), casts F32 → bf16 (round to nearest even) and writes `<dir>/lora/model.safetensors` plus the converter record
  `<dir>/qis-model.json` (component `lora`: path, bytes, sha256; `bits` / `groupSize` 0). A key with no engine counterpart fails the conversion, listing every such key.
- **Validation** (`code: "invalid"`, before anything loads): `loras` not an array of objects; `modelId` empty, listed twice or equal to a `weights.models` id;
  `weight` not a finite number in `0…2`; `files` empty or not a logical-path → absolute-path object; unknown keys; `loras` on a family other than `krea2`.
- **Errors** (`code: "weights"`): `lora/model.safetensors` missing from `files` or not on disk (the message names the logical path); a key that is not a Linear of the
  transformer, a `lora_A` without its `lora_B`, a shape that does not fit the module (`A` must be `[r, in]`, `B` `[out, r]`, same `r`), or an unreadable file. The
  message names the LoRA's `modelId` and the key. The files are checked (header only) before any base weight loads.
- **Residency**: loaded adapters are kept by `modelId` with the base pipeline (same `weights` → same pipeline) and are released with it (`unload`, another family).
  A job with another LoRA set drops the adapters it no longer names and loads only the new ones; a changed `weight` reloads nothing. Memory: the bf16 file
  (rank 32 ≈ 235 MB per LoRA).

```json
{"cmd":"generate","id":"g9","family":"krea2","prompt":"a lighthouse at dusk","width":1024,"height":1024,"steps":8,
 "images":[{"seed":7,"out":"/abs/1.png"}],
 "weights":{"models":[{"modelId":"krea-2-turbo","variant":"q8","bits":8,"groupSize":64,"files":{"text_encoder/model.safetensors":"/store/blobs/9f86…","…":"…"}}]},
 "loras":[{"modelId":"krea-2-styles/retroanime","weight":1.0,"files":{"lora/model.safetensors":"/store/blobs/8693…"}},
          {"modelId":"krea-2-styles/sunsetblur","weight":0.6,"files":{"lora/model.safetensors":"/store/blobs/c0de…"}}]}
```

Logical paths each family reads (a model may hold more files, e.g. `config.json`, `LICENSE`, which the engine ignores):

| Family | Store model(s) | Logical paths read |
|---|---|---|
| `krea2` | `krea-2-turbo` | `text_encoder/*.safetensors`, `tokenizer/{tokenizer,tokenizer_config}.json`, `transformer/*.safetensors`, `vae/*.safetensors` |
| `ideogram46` | `ideogram-4.6-dev` | as `krea2` (no `unconditional_transformer/`; `text_encoder/` holds the language tower only, `language_model.*` keys; `transformer/` holds the fused `attention.qkv` / `attention.o` layout, `reference_latent_indicator` and `ref_latent_proj` in bf16) |
| `qwen21` | `qwen-image-2.1` | as `krea2` (the text encoder includes the Qwen3-VL vision tower used for `references`) |
| `flux3` | `flux-3-image-klein` | as `krea2` |
| `fibo2` | `fibo-2-dev` or `fibo-2-edit-turbo` | as `krea2`; one `transformer/` per model, `dev` vs `turbo` comes from the request's `variant` |
| `moss` | `moss-image-sft` | as `krea2` |
| `h3image` | `minimax-h3-image` (local conversion) + `qwen3-vl-32b-text-encoder` (published) | `transformer/`, `vae/`, `tokenizer/` from the first, `text_encoder/` from the second (the tokenizer files are the same blobs in both) |
| `anima` | `anima` (local conversion, both DiTs) | `text_encoder/`, `text_conditioner/`, `transformer_aesthetic/` and `transformer_turbo/` (the request's `variant` picks one), `vae/`, `tokenizer/`, `t5_tokenizer/` |
| rewrite | `stylus-4b` (the store), or `custom-rewriter` (a developer folder) | `model/config.json`, `model/*.safetensors`, `model/stylus.json` (Stylus only), `tokenizer/{tokenizer,tokenizer_config}.json` |

One example per family (abridged: a real job lists every shard; `…` stands for the rest of one component's files):

```json
// krea2 — one model
{"cmd":"generate","id":"g1","family":"krea2","prompt":"…","width":1024,"height":1024,"images":[{"seed":1,"out":"/abs/1.png"}],
 "weights":{"models":[{"modelId":"krea-2-turbo","variant":"q8","bits":8,"groupSize":64,"files":{
   "text_encoder/model.safetensors":"/store/blobs/9f86…","tokenizer/tokenizer.json":"/store/blobs/a1b2…","tokenizer/tokenizer_config.json":"/store/blobs/c3d4…",
   "transformer/diffusion_pytorch_model-00001-of-00003.safetensors":"/store/blobs/e5f6…","…":"…","vae/diffusion_pytorch_model.safetensors":"/store/blobs/0718…"}}]}}

// qwen21 (also img2img-free edit with "references") — flux3 is the same shape with modelId "flux-3-image-klein"
{"cmd":"generate","id":"g3","family":"qwen21", …,"weights":{"models":[{"modelId":"qwen-image-2.1","variant":"q8","bits":8,"groupSize":64,"files":{"text_encoder/…":"…","tokenizer/…":"…","transformer/…":"…","vae/…":"…"}}]}}

// fibo2 — one transformer/ per model; the request's variant says dev | turbo
{"cmd":"generate","id":"g4","family":"fibo2","variant":"turbo", …,"weights":{"models":[{"modelId":"fibo-2-edit-turbo","variant":"q8","bits":8,"groupSize":64,"files":{"text_encoder/model.safetensors":"…","tokenizer/…":"…","transformer/…":"…","vae/…":"…"}}]}}

// moss
{"cmd":"generate","id":"g5","family":"moss", …,"weights":{"models":[{"modelId":"moss-image-sft","variant":"q8","bits":8,"groupSize":64,"files":{"text_encoder/…":"…","tokenizer/…":"…","transformer/…":"…","vae/…":"…"}}]}}

// h3image — local conversion + published text encoder (two models, merged; different bits are fine)
{"cmd":"generate","id":"g6","family":"h3image", …,"weights":{"models":[
  {"modelId":"minimax-h3-image","variant":"q8","bits":8,"groupSize":64,"files":{"transformer/…":"…","vae/diffusion_pytorch_model.safetensors":"…","tokenizer/tokenizer.json":"/store/blobs/aaaa…","tokenizer/tokenizer_config.json":"…"}},
  {"modelId":"qwen3-vl-32b-text-encoder","variant":"q6","bits":6,"groupSize":64,"files":{"text_encoder/model-00001-of-00006.safetensors":"…","text_encoder/model.safetensors.index.json":"…","tokenizer/tokenizer.json":"/store/blobs/aaaa…"}}]}}

// anima — one model, both DiTs; the request's variant picks transformer_aesthetic/ or transformer_turbo/
{"cmd":"generate","id":"g7","family":"anima","variant":"turbo", …,"weights":{"models":[{"modelId":"anima","variant":"q8","bits":8,"groupSize":64,"files":{
   "text_encoder/…":"…","text_conditioner/…":"…","transformer_aesthetic/…":"…","transformer_turbo/…":"…","vae/…":"…","tokenizer/…":"…","t5_tokenizer/…":"…"}}]}}

// rewrite — the Stylus rewriter
{"cmd":"rewrite","id":"r1","target":"krea2","prompt":"a red mug","weights":{"models":[{"modelId":"stylus-4b","variant":"q8","bits":8,"groupSize":64,"files":{
   "model/config.json":"…","model/model-00001-of-00002.safetensors":"…","model/model-00002-of-00002.safetensors":"…","model/model.safetensors.index.json":"…",
   "tokenizer/tokenizer.json":"…","tokenizer/tokenizer_config.json":"…"}}]}}

// convert — upstream files by upstream repo path (h3image shown; anima uses split_files/…, vae/…, tokenizer/…, t5_tokenizer/…)
{"cmd":"convert","id":"c1","family":"h3image","bits":8,"out":"/store/tmp/h3-out","modelId":"minimax-h3-image",
 "weights":{"files":{"transformer_diffusers/diffusion_pytorch_model-00001-of-00012.safetensors":"/store/tmp/dl/1","…":"…",
   "vae_diffusers/diffusion_pytorch_model.safetensors":"/store/tmp/dl/v","tokenizer/tokenizer.json":"/store/tmp/dl/t1","tokenizer/tokenizer_config.json":"/store/tmp/dl/t2"}}}
```

Golden request fixtures (one per family, plus rewrite and both conversions) live in
`Tests/QISEngineTests/Fixtures/` and are decoded by `JobContractTests` and the server tests.

`qis-engine --self-check` (no weights, no GPU) checks that the packaged engine finds its run-time resources: the SwiftPM
resource bundles (`swift-transformers_Hub.bundle`, `swift-crypto_Crypto.bundle`) where the generated `Bundle.module`
accessors look (`Contents/Resources` of the app), the Hub tokenizer fallback configs, the rewrite prompt templates under
`Resources/rewrite`, and the Metal library. It prints `self-check ok` and exits 0, or names what is missing and exits 1; the
app build runs it on the packaged binary and fails on a non-zero exit.


## Events (stdout)

Every event has `"event"`. Request events also have `"id"`.

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families: [..]` (the image families, `ltx25` and `wan22`) | Once, at start. |
| `loading` | `id`, `component` (`text_encoder` \| `transformer` \| `vae` \| `rewriter`; `ltx25` also `audio_vae` \| `upscaler`) | Before loading a component that is not already resident. For `ltx25`, `vae` is the image encoder (only with images) and the video decoder; `text_encoder` covers the encoder and the connectors. |
| `loaded` | `id`, `component`, `seconds` | After it. |
| `stage` | `id`, `stage` (`encode` \| `denoise` \| `decode`; `ltx25`: `encode` \| `denoise` \| `upscale` \| `refine` \| `audio` \| `decode` \| `write`), `ltx25`: `clip` (0-based) | Phase changes. `ltx25`: `encode` once with clip 0; per clip `denoise` (half size, 8 steps), `upscale`, `refine` (full size, 3 steps), `audio` (when `audio`), `decode`, `write`. |
| `step` | `id`, `image` (0-based index in `images`), `step` (1-based), `steps`, `seconds` (this step); `ltx25`: `clip` and `stage` (`denoise` \| `refine`) instead of `image`, `step` is 1-based within the stage, `steps` is 8 or 3 | After each denoising step. |
| `preview` | `id`, `image` (0-based index in `images`), `step` (1-based), `steps`, `path` (absolute `.jpg` path); `ltx25`: `clip` instead of `image`, `step` / `steps` are **overall** (1...11: `denoise` then `refine`) | After each denoising step when `preview: true` was requested. Files live in a per-request temp dir (`ltx25`: `$TMPDIR/qis-engine-<pid>/<id>/`) and are removed before the terminal event, so the host reads or copies a preview when it arrives. `ltx25`: the JPEG is the projected x0 of the middle latent frame (latent grid x 8, bilinear) through one fitted 3 x 128 linear map (see "Live preview map of `ltx25`"). |
| `image` | `id`, `image`, `seed`, `out`, `seconds` (this image: denoise + decode), `contentFilter` (only when the request had one: `{"score": 0.12, "flagged": false}`, or `{"error": "..."}` when the classifier could not run, which the app treats as "hide") | One entry of `images` is written. |
| `clip` | `id`, `clip` (0-based index in `clips`), `seed`, `out`, `poster` (when requested), `seconds`, `frames`, `hasAudio`, `contentFilter` (as on `image`, when the request had one) | `ltx25` and `wan22`: one entry of `clips` is written (the MP4, and the poster, after the rename). |
| `done` | `id`, `seconds` (wall, request), `peakMemoryGB`, plus `width`/`height` (for `generate`), `frames`, `fps` and `clips` (`ltx25`: the finished `clip` entries `{clip, seed, out, poster?, frames, hasAudio}`; image families carry their results in the `image` events; for `ltx25` `peakMemoryGB` is the process' peak physical footprint, `ri_lifetime_max_phys_footprint`), or `prompt` (non-Ideogram `rewrite`) / `caption` (Ideogram `rewrite`), `promptTokens`, `generationTokens`, `retried` | Every entry of `generate` was written, or `rewrite` succeeded. |
| `convert_progress` | `id`, `component`, `tensor`, `tensors`, `bytesWritten` | After each tensor/file during `convert`. |
| `converted` | `id`, `out`, `bytes`, `seconds`, `peakMemoryGB` | `convert` completed and `<out>.partial/` was renamed to `<out>`. |
| `cancelled` | `id`, `completed` (present for `generate`: indices already written) | After a `cancel` (or `quit`) was honoured. For `generate`, completed files stay; for `convert`, `<out>.partial/` is removed. |
| `error` | `id` (absent for unparseable lines), `code` (`busy` \| `invalid` \| `weights` \| `internal`), `message`, `completed` (indices already written, when any) | Failure. Same file cleanup rule as `cancelled`. |
| `resident` | `model` (`"<family>-q<bits>"`, e.g. `"ltx25-q8"`, `"krea2-q8"`; `"<family>-original"` for the parity form; or `null`), `activeGB` (MLX active memory, decimal GB), `reason` (`load` \| `unload` \| `model_change` \| `memory_pressure`) | The resident generation family changed (see Residency). No `id`. |
| `unloaded` | — | Answer to `unload` (after its `resident`, if any). |

Exactly one terminal event (`done` | `cancelled` | `error`) per accepted `generate` or `rewrite`, and one
terminal event (`converted` | `cancelled` | `error`) per accepted `convert`.

The engine is free again BEFORE a `generate`'s terminal event is written, so a host that sends its next request on seeing `done` is accepted, not `busy`. `.part` files and the preview directory are removed before it.

Why batches: H3-Image cannot keep its conditioner and its DiT resident together on 96 GB, so every
request pays ~14 s of encoding and ~20 s of DiT loading; one request for n seeds pays it once.

## Residency

**One generation family is resident at a time, image or video.** Only the last family's models stay resident
between requests; a request for another family (or the same family with other weights) releases the
previous one (`Memory.clearCache()`) first, whatever the two are (an image family unloads `ltx25` and the
other way round). `convert` unloads any resident model before starting so peak memory stays bounded.

Every change is announced with a `resident` event (`model` = what is resident or `null`, `activeGB`, `reason`):
`model_change` (null, when a request needs another family or other weights, before it loads), `load` (the new
model, before the request's terminal event, when a request left something new resident; not repeated for the
same model), `unload` (null, on `unload` and on `convert`), `memory_pressure` (null, see below). A request that is
cancelled or fails after loading leaves what it loaded resident (announced as `load`). The host shows "loaded"
while the last `resident` event carried a model and owns the idle policy: after its idle delay (default 300 s, `Settings.defaultEngineIdleSeconds`) it stops the engine with `quit` (`EngineHost.checkIdle`), it does not send `unload`.

**Memory pressure** (the system's memory-pressure warning / critical) releases the resident generation family of
ANY kind and the rewriter: idle, at once; busy, when the running request ends, before its terminal event.

Every image pipeline releases its text encoder (`Memory.clearCache()`) immediately after prompt encoding,
before the denoising loop, so the text encoder never coexists with denoising or stays resident
between requests (each request reloads `text_encoder` and emits `loading`/`loaded` for it). Transient denoise buffers are also cleared (`Memory.clearCache()`) before VAE decode. The encoder is not loaded alone: on a warm request it loads while the family's resident `transformer` and `vae` are still in memory (e.g. `Krea2Pipeline.swift:121-123, 189-196`; `Ideogram46Pipeline.swift:21-22, 105-118`), so the peak of a warm request is encoder + resident components, not the peak of the largest stage (on a cold start the encoder runs before the transformer loads; `h3image` is the one family that frees its transformer after every request).

What stays resident between requests of the same family (emits no `loading` on the next request):

| Family | Resident components |
|---|---|
| `krea2` | `transformer` + `vae` |
| `ideogram46` | `transformer` + `vae` (the text encoder is released after encoding; the references are encoded once per request) |
| `qwen21` | `transformer` + `vae` |
| `flux3` | `transformer` + `vae` |
| `anima` | active variant's `transformer_aesthetic`/`transformer_turbo` + `vae` (switching `variant` swaps the DiT while keeping `vae` resident) |
| `fibo2` | `transformer` + `vae` (one model per `dev`/`turbo`; a job for the other model builds a new pipeline) |
| `moss` | `transformer` + `vae` (small-decoder FLUX.2 VAE) |
| `h3image` | `vae` only (`transformer` is released after each request so it never coexists with the conditioner on the next request) |
| `ltx25` | Everything, for a store job at 8, 6 or 4 bits (about 44 GB active for q8, `LTX25-FOOTPRINTS.md`): Gemma 4 + connectors, DiT, video encoder / decoder, audio VAE + vocoder, latent upsampler. The official bf16 snapshot (`weights.root`) keeps the load-encode-free rule (bf16 Gemma + DiT do not fit together with margin) and is never resident. A second request on the same job loads nothing and prints no `loading` / `loaded`. |
| `wan22` | Nothing is kept: a request takes the family slot (the previous family is released and announced, `resident` is not announced for `wan22`) and loads text encoder -> denoiser (A14B: expert by expert) -> VAE per request, releasing each before the next; a repeated request loads again (a 5-minute clip render makes the load a small share, and the A14B pair does not fit resident together with the VAE and activations at 720p). |

### Rewriter Resident Slot & Memory Policy

The local prompt rewriter LLM (Stylus 4B, 4.6-7.4 GB of weights by variant) occupies its own resident slot (`residentRewriter`), separate from the diffusion model:
- **Co-residency**: on Macs with ≥ 48 GB physical RAM, the rewriter stays resident across `rewrite` and image `generate` calls (every image family except `h3image`) so consecutive enhanced generations pay zero LLM load time.
- **Release under memory demand**: the engine releases `residentRewriter` (`Memory.clearCache()`) before any `h3image` generation (which peaks near 70+ GB), before any image `generate` on Macs with < 48 GB RAM, before `convert`, on `unload`, and when the engine exits on idle (`EngineRunner.releaseRewriterIfNeeded`, called from the image path only). An `ltx25` `generate` does **not** call it (`EngineRunner+LTX25.swift`): a resident rewriter stays loaded beside the video family.
- **Measured peaks (Stylus 4B q8; M3 Ultra 96 GB, release engine, a fresh `qis-engine --serve` per target, one standalone `rewrite` each, load included, `build/agents/gemma-out/measure.py` in QuantumPortal)**: MLX peak memory 8.18–8.20 GB across all 9 targets (`krea2` 8.19, `qwen21` 8.20, `flux3` 8.20, `h3image` 8.20, `anima` 8.18, `ideogram46` 8.20, `fibo2` 8.19, `moss` 8.18, `ltx25` 8.20 GB). The numbers before Stylus (Gemma 4 E4B 4-bit, 4.93–5.16 GB) are retired with that model.

## Live preview map of `ltx25`

`preview` = projected x0 of the middle latent frame -> RGB, one pixel per latent position, by one linear map (3 x 128 + bias) fitted by ridge
regression (lambda 3) on the goldens: the normalised video latents of the official e2e_small run (stage-1 and stage-2 final latents, 600 latent
positions) against the mean RGB of their 32 x 32 pixel blocks as decoded by the engine's parity-tested decoder (`tools/goldens/fit_preview_map.py`, which is not in the repository: `git ls-files tools/goldens` has no such file, so the map cannot be refitted from this tree;
generated `LTX25/Pipeline/PreviewMapData.swift`). Hold-out R2 (random 20 % of positions, same two clips, so optimistic) = 0.987. Colour and layout
are right, detail is not (the map sees 32-pixel blocks).
