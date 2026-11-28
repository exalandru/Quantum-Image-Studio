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
- The host stops it with `quit`, then `SIGTERM` to the group after 3 s, then `SIGKILL` after 10 s.

## Requests (stdin)

| `cmd` | Fields | Meaning |
|---|---|---|
| `generate` | see below | Run one prompt for one or more seeds. Rejected with `error` (`code: "busy"`) while another `generate`, `convert`, `upscale`, or `rewrite` runs. |
| `convert` | see below | Stream-convert an official snapshot to an MLX affine prequantized directory (`MODEL-FORMAT.md`). Rejected with `error` (`code: "busy"`) while a `generate`, `convert`, `upscale`, or `rewrite` runs (one GPU job). Unloads any resident model (including any resident upscaler and rewriter) first. |
| `upscale` | see below | Upscale a PNG with Real-ESRGAN (`photo` or `illustration`, scale `2` or `4`). May run while a diffusion model stays resident. Rejected with `error` (`code: "busy"`) while a `generate`, `convert`, `upscale`, or `rewrite` runs. |
| `rewrite` | see below | Expand a user prompt for a target image model using the local rewriter LLM (Gemma 4 E4B). Rejected with `error` (`code: "busy"`) while a `generate`, `convert`, `upscale`, or `rewrite` runs. |
| `cancel` | `id` | Cooperative: honoured between load phases, between denoising steps, between tensors during `convert`, between tiles during `upscale`, and between tokens during `rewrite`. A stale id is ignored. |
| `unload` | — | Release every loaded model including any resident upscaler and rewriter (`Memory.clearCache()`), answer `unloaded`. Rejected while busy. |
| `quit` | — | Exit after the current step/tensor boundary (a running request ends with `cancelled`). |

`generate` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"krea2"` \| `"ideogram4"` \| `"h3image"` \| `"qwen21"` \| `"flux3"` \| `"anima"` \| `"fibo2"` \| `"moss"` | yes | |
| `weights` | object | yes | Production: `{"converted": <dir>}` pointing to a directory with `qis-model.json` (`MODEL-FORMAT.md`). Original unquantized snapshots (`{"root": <snapshot dir>}`, H3 also `"textEncoder": <dir>`, Anima/Fibo 2.0 also optional `"companion": <dir>`) remain supported only for parity tests. Paths are absolute; the engine never downloads. |
| `prompt` | string | yes | Ideogram 4 and Fibo 2.0: a JSON caption or plain text, as each pipeline accepts. MOSS-Image accepts natural language, tag sequences, and JSON layouts (English & Chinese text). |
| `width`, `height` | int | yes | Validated per family (multiples, bounds; `qwen21` requires >= 32 and multiples of 32; `flux3` requires >= 16 and multiples of 16; `anima` requires 512..1536 and multiples of 16; `fibo2` and `moss` require 16..8192 and multiples of 16); invalid → `error` `code: "invalid"`. |
| `images` | array of `{"seed": uint64, "out": string}` | yes | 1..16 entries. Seeds are always concrete (the app draws them). `out` is an absolute `.png` path, written atomically (`<out>.part` then rename). The prompt is encoded **once** for all entries. |
| `steps` | int | no | Krea 2 (default 8), Qwen-Image 2.1 (default 40), FLUX 3 Image Klein (default 16), Anima (default 30 for `aesthetic`, 10 for `turbo`), Fibo 2.0 (default 50 for `dev`, 4 for `turbo`), or MOSS-Image (default 50; validated in `1...218` on its trained 1000-step snapped schedule). |
| `sampler` | `"er_sde"` \| `"euler"` | no | Krea 2 only (default `er_sde`). |
| `preset` | string | no | Ideogram 4 only (`V4_TURBO_12`, `V4_DEFAULT_20`, `V4_QUALITY_48`; default `V4_DEFAULT_20`). |
| `variant` | `"aesthetic"` \| `"turbo"` (Anima), `"dev"` \| `"turbo"` (Fibo 2.0) | Anima & Fibo 2.0 (required) | Required for `anima` (`aesthetic` \| `turbo`) and `fibo2` (`dev` \| `turbo`), rejected for other families. Selects which transformer (`transformer_aesthetic`/`transformer_dev`/`transformer_turbo`) and default steps/guidance. |
| `minArea` | int | no | H3-Image only (default as the pipeline). |
| `negativePrompt` | string | no | Qwen-Image 2.1, Anima, Fibo 2.0, and MOSS-Image only (rejected for other families). For `fibo2` `dev`, defaults to Bria's T2I/edit negative caption when omitted; ignored for `fibo2` `turbo`. For `moss`, defaults to `""` (empty negative prompt with chat template; negative CFG branch skips transformer layer 22). |
| `guidance` | float | no | Qwen-Image 2.1, Anima, Fibo 2.0, and MOSS-Image only (rejected for other families; finite float >= 0; defaults: `1.0` for `qwen21`, `anima` `turbo`, and `fibo2` `turbo`; `3.0` for `moss`; `4.5` for `anima` `aesthetic`; `5.0` for `fibo2` `dev`). |
| `init` | `{"image": string, "strength": float}` | no | Image-to-image initialization, supported for `krea2` and `anima` only (refused with `code: "invalid"` for `qwen21`, `flux3`, `ideogram4`, `h3image`, `fibo2`, and refused if combined with `references`). `image` is an absolute path to an existing PNG (resized with Lanczos-3 to `width × height` if dimensions differ and VAE-encoded once across batched seeds). `strength` is in `[0, 1]` and follows mflux `--image-strength` retention semantics: `0` starts from pure noise (all `steps` run); `strength > 0` starts at schedule index `start = max(1, floor(steps * strength))` with `(1 - sigma[start]) * clean + sigma[start] * noise`, running `actualSteps = steps - start` denoising steps (higher strength retains more of the input image; e.g. Krea 2 `steps: 8, strength: 0.4` → `start = 3`, 5 steps; Anima Turbo `steps: 10, strength: 0.4` → `start = 4`, 6 steps). `step` and `preview` events report `1..actualSteps` out of `actualSteps`. |
| `references` | array of string | no | Reference-image editing, supported for `qwen21` (1..10 PNGs), `flux3` (1..10 PNGs), and `fibo2` (1..5 PNGs) only (refused with `code: "invalid"` for `krea2`, `anima`, `ideogram4`, `h3image`, if empty or exceeding the per-family limit, if any path is missing/non-absolute, or if combined with `init`). Combinable with batched `images` (seeds) and `preview: true`. Reference images are preprocessed and encoded once across all seeds in the batch. |
| `preview` | bool | no | Optional (default `false`). When `true`, after each denoising step the engine projects the predicted clean latent to latent-resolution RGB via a per-family linear map (no VAE decode), writes a small JPEG to a request-scoped temporary directory, and emits a `preview` event. The temporary directory is removed before the terminal event (`done` \| `cancelled` \| `error`). |

`convert` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"krea2"` \| `"ideogram4"` \| `"h3image"` \| `"qwen21"` \| `"flux3"` \| `"anima"` \| `"fibo2"` \| `"moss"` | yes | |
| `variant` | `"aesthetic"` \| `"turbo"` | Anima only (required) | Anima only (required for `anima`, rejected for other families). Both DiTs are converted into the single output directory when present in `weights.root`. |
| `weights` | object | yes | Official source snapshot: `{"root": <snapshot dir>}` (H3 also optional `"textEncoder": <dir>`, Anima also optional `"companion": <dir>`). |
| `bits` | `8` \| `6` \| `4` | yes | Target MLX affine bit width (group size 64). `anima` allows **8 and 6 only** (4 is refused with `code: "invalid"`). |
| `out` | string | yes | Absolute output directory path. Written to `<out>.partial/` and renamed atomically on completion; removed on cancel or error. |

`upscale` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `model` | `"photo"` \| `"illustration"` | yes | `photo` = `realesrgan-x4plus` (23 RRDB blocks, 33.5 MB); `illustration` = `realesrgan-x4plus-anime` (6 RRDB blocks, 9.0 MB). |
| `weights` | string | yes | Absolute directory path containing the shipped `model.safetensors` (NHWC, unquantized, no conversion). |
| `input` | string | yes | Absolute path to the input `.png` file. Refused with `code: "invalid"` if the native ×4 render exceeds `8192 × 8192` pixels (`67,108,864`, checked on rendered pixels regardless of `scale`). |
| `scale` | `2` \| `4` | yes | Output scale factor. The network always renders at native ×4 (`tile = 192`, `tile_pad = 10`); `scale: 2` resamples the ×4 result down with separable Lanczos-3. |
| `out` | string | yes | Absolute `.png` output path, written atomically (`<out>.part` then rename); `<out>.part` is removed on cancel or error. |

`rewrite` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `weights` | string | yes | Absolute directory path containing the local MLX LLM weights (`config.json`, `tokenizer.json`, `*.safetensors`, e.g. `gemma-4-e4b-it-4bit`). |
| `target` | `"krea2"` \| `"qwen21"` \| `"flux3"` \| `"h3image"` \| `"anima"` \| `"ideogram4"` \| `"fibo2"` \| `"moss"` | yes | Selects the canonical system prompt under `Resources/rewrite/` (`general.txt` + QDS register rule for `krea2`/`flux3`/`h3image`/`moss`, `qwen21.txt`, `anima.txt`, `ideogram4.txt`, `fibo2.txt`) and output guarantees. |
| `prompt` | string | yes | Non-empty user prompt to expand. |

Guarantees enforced in Swift before returning `done` (each failure triggers at most one deterministic retry carrying the exact validation errors back to the model, then returns `error`):
- Strips a single surrounding markdown code fence before verifying; rejects residual fences, `<think>` tags, or conversational preambles.
- `ideogram4`: passes `Ideogram4CaptionVerifier` and returns the compact normalized JSON string in `caption`.
- `qwen21`: unwraps `{"rewritten_prompt": "..."}` into `prompt`.
- Verbatim text: every quoted string (`"…"`, `“…”`, `«…»`) in the user prompt appears verbatim in the output.
- Language: output is in English (stop-word ratio check matching `tools/bench/enhance_eval.py`).

## Events (stdout)

Every event has `"event"`. Request events also have `"id"`.

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families: [..]` | Once, at start. |
| `loading` | `id`, `component` (`text_encoder` \| `transformer` \| `vae` \| `rewriter`) | Before loading a component that is not already resident. |
| `loaded` | `id`, `component`, `seconds` | After it. |
| `stage` | `id`, `stage` (`encode` \| `denoise` \| `decode`) | Phase changes. |
| `step` | `id`, `image` (0-based index in `images`), `step` (1-based), `steps`, `seconds` (this step) | After each denoising step. |
| `preview` | `id`, `image` (0-based index in `images`), `step` (1-based), `steps`, `path` (absolute `.jpg` path) | After each denoising step when `preview: true` was requested. Files live in a per-request temp dir and are removed before the terminal event. |
| `image` | `id`, `image`, `seed`, `out`, `seconds` (this image: denoise + decode) | One entry of `images` is written. |
| `done` | `id`, `seconds` (wall, request), `peakMemoryGB`, plus `width`/`height` (for `generate`/`upscale`), or `prompt` (non-Ideogram `rewrite`) / `caption` (Ideogram `rewrite`), `promptTokens`, `generationTokens`, `retried` | Every entry of `generate` was written, `upscale` completed, or `rewrite` succeeded. |
| `progress` | `id`, `tile` (1-based), `tiles` | After each tile during `upscale`. |
| `convert_progress` | `id`, `component`, `tensor`, `tensors`, `bytesWritten` | After each tensor/file during `convert`. |
| `converted` | `id`, `out`, `bytes`, `seconds`, `peakMemoryGB` | `convert` completed and `<out>.partial/` was renamed to `<out>`. |
| `cancelled` | `id`, `completed` (present for `generate`: indices already written) | After a `cancel` (or `quit`) was honoured. For `generate`, completed files stay; for `convert`, `<out>.partial/` is removed; for `upscale`, `<out>.part` is removed. |
| `error` | `id` (absent for unparseable lines), `code` (`busy` \| `invalid` \| `weights` \| `internal`), `message`, `completed` (indices already written, when any) | Failure. Same file cleanup rule as `cancelled`. |
| `unloaded` | — | Answer to `unload`. |

Exactly one terminal event (`done` | `cancelled` | `error`) per accepted `generate` or `upscale`, and one
terminal event (`converted` | `cancelled` | `error`) per accepted `convert`.

Why batches: H3-Image cannot keep its conditioner and its DiT resident together on 96 GB, so every
request pays ~14 s of encoding and ~20 s of DiT loading; one request for n seeds pays it once.

## Residency

Only the last family's models stay resident between requests; a request for another family releases
the previous family (`Memory.clearCache()`) first. `convert` unloads any resident model before
starting so peak memory stays bounded.

Every pipeline releases its text encoder (`Memory.clearCache()`) immediately after prompt encoding,
before the denoising loop, so the text encoder never coexists with denoising or stays resident
between requests (each request reloads `text_encoder` and emits `loading`/`loaded` for it). Transient
denoise buffers are also cleared (`Memory.clearCache()`) before VAE decode.

What stays resident between requests of the same family (emits no `loading` on the next request):

| Family | Resident components |
|---|---|
| `krea2` | `transformer` + `vae` |
| `ideogram4` | `transformer` (cond + uncond) + `vae` |
| `qwen21` | `transformer` + `vae` |
| `flux3` | `transformer` + `vae` |
| `anima` | active variant's `transformer` + `vae` (switching `variant` swaps the DiT while keeping `vae` resident) |
| `fibo2` | active variant's `transformer` + `vae` |
| `moss` | `transformer` + `vae` (small-decoder FLUX.2 VAE) |
| `h3image` | `vae` only (`transformer` is released after each request so it never coexists with the conditioner on the next request) |

### Upscaler Second Resident Slot & Memory Budget

`upscale` may run while any diffusion model above remains resident — it does **not** unload the resident diffusion model. The upscaler occupies a separate resident slot holding at most one `RRDBNet` (`photo`: 33.5 MB, `illustration`: 9.0 MB; catalogue cap 200 MB).

- **MLX activation peak**: bounded by `tile = 192`, `tile_pad = 10` (~1.5 GB regardless of input resolution); `Memory.clearCache()` runs after each `upscale` to return transient tile buffers to the OS.
- **Host image buffer**: each tile is quantised to `uint8` as it lands (1 byte per channel = 3 bytes/pixel), capped by `MAX_RENDER_PIXELS = 8192 × 8192` (~201 MB at the limit, ~28 MB at `1024×576 → 4096×2304`, ~99 MB at `1920×1072 → 7680×4288`).
- `unload` releases the resident diffusion model, any resident upscaler, and any resident rewriter. `convert` calls `unload` before starting.

### Rewriter Resident Slot & Memory Policy

The local prompt rewriter LLM (`gemma-4-e4b-it-4bit`, ~4.9 GB weights) occupies its own resident slot (`residentRewriter`), separate from the diffusion model and upscaler:
- **Co-residency**: on Macs with ≥ 48 GB physical RAM, the rewriter stays resident across `rewrite` and `generate` calls for `krea2`, `qwen21`, `flux3`, `anima`, and `ideogram4` so consecutive enhanced generations pay zero LLM load time.
- **Release under memory demand**: the engine releases `residentRewriter` (`Memory.clearCache()`) before any `h3image` generation (which peaks near 70+ GB), before any diffusion `generate` on Macs with < 48 GB RAM, before `convert`, on `unload`, and when the engine exits on idle.
- **Measured peaks (M3 Max 96 GB, `gemma-4-e4b-it-4bit`)**: standalone `rewrite` peak 4.93–5.16 GB MLX memory across all 6 targets (`krea2` 5.04 GB, `qwen21` 5.06 GB, `flux3` 5.16 GB, `h3image` 5.16 GB, `anima` 5.05 GB, `ideogram4` 4.93 GB).
