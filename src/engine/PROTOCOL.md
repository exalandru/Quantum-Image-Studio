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
| `generate` | see below | Run one prompt for one or more seeds. Rejected with `error` (`code: "busy"`) while another `generate` or `convert` runs. |
| `convert` | see below | Stream-convert an official snapshot to an MLX affine prequantized directory (`MODEL-FORMAT.md`). Rejected with `error` (`code: "busy"`) while a `generate` or `convert` runs (one GPU job). Unloads any resident model first. |
| `cancel` | `id` | Cooperative: honoured between load phases, between denoising steps, and between tensors during `convert`. A stale id is ignored. |
| `unload` | — | Release every loaded model (`Memory.clearCache()`), answer `unloaded`. Rejected while busy. |
| `quit` | — | Exit after the current step/tensor boundary (a running request ends with `cancelled`). |

`generate` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"krea2"` \| `"ideogram4"` \| `"h3image"` \| `"qwen21"` \| `"flux3"` | yes | |
| `weights` | object | yes | Production: `{"converted": <dir>}` pointing to a directory with `qis-model.json` (`MODEL-FORMAT.md`). Original unquantized snapshots (`{"root": <snapshot dir>}`, H3 also `"textEncoder": <dir>`) remain supported only for parity tests. Paths are absolute; the engine never downloads. |
| `prompt` | string | yes | Ideogram 4: a JSON caption or plain text, as its pipeline accepts. |
| `width`, `height` | int | yes | Validated per family (multiples, bounds; `qwen21` requires >= 32 and multiples of 32; `flux3` requires >= 16 and multiples of 16); invalid → `error` `code: "invalid"`. |
| `images` | array of `{"seed": uint64, "out": string}` | yes | 1..16 entries. Seeds are always concrete (the app draws them). `out` is an absolute `.png` path, written atomically (`<out>.part` then rename). The prompt is encoded **once** for all entries. |
| `steps` | int | no | Krea 2 (default 8), Qwen-Image 2.1 (default 40), or FLUX 3 Image Klein (default 16). |
| `sampler` | `"er_sde"` \| `"euler"` | no | Krea 2 only (default `er_sde`). |
| `preset` | string | no | Ideogram 4 only (`V4_TURBO_12`, `V4_DEFAULT_20`, `V4_QUALITY_48`; default `V4_DEFAULT_20`). |
| `minArea` | int | no | H3-Image only (default as the pipeline). |
| `negativePrompt` | string | no | Qwen-Image 2.1 only (rejected for other families). Used for true CFG when `guidance > 1.0` and non-empty. |
| `guidance` | float | no | Qwen-Image 2.1 only (rejected for other families; finite float >= 0, default 1.0). |

`convert` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"krea2"` \| `"ideogram4"` \| `"h3image"` \| `"qwen21"` \| `"flux3"` | yes | |
| `weights` | object | yes | Official source snapshot: `{"root": <snapshot dir>}` (H3 also optional `"textEncoder": <dir>`). |
| `bits` | `8` \| `6` \| `4` | yes | Target MLX affine bit width (group size 64). |
| `out` | string | yes | Absolute output directory path. Written to `<out>.partial/` and renamed atomically on completion; removed on cancel or error. |

## Events (stdout)

Every event has `"event"`. Request events also have `"id"`.

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families: [..]` | Once, at start. |
| `loading` | `id`, `component` (`text_encoder` \| `transformer` \| `vae`) | Before loading a component that is not already resident. |
| `loaded` | `id`, `component`, `seconds` | After it. |
| `stage` | `id`, `stage` (`encode` \| `denoise` \| `decode`) | Phase changes. |
| `step` | `id`, `image` (0-based index in `images`), `step` (1-based), `steps`, `seconds` (this step) | After each denoising step. |
| `image` | `id`, `image`, `seed`, `out`, `seconds` (this image: denoise + decode) | One entry of `images` is written. |
| `done` | `id`, `width`, `height`, `seconds` (wall, request), `peakMemoryGB` | Every entry of `generate` was written. |
| `convert_progress` | `id`, `component`, `tensor`, `tensors`, `bytesWritten` | After each tensor/file during `convert`. |
| `converted` | `id`, `out`, `bytes`, `seconds`, `peakMemoryGB` | `convert` completed and `<out>.partial/` was renamed to `<out>`. |
| `cancelled` | `id`, `completed` (present for `generate`: indices already written) | After a `cancel` (or `quit`) was honoured. For `generate`, completed files stay; for `convert`, `<out>.partial/` is removed. |
| `error` | `id` (absent for unparseable lines), `code` (`busy` \| `invalid` \| `weights` \| `internal`), `message`, `completed` (indices already written, when any) | Failure. Same file cleanup rule as `cancelled`. |
| `unloaded` | — | Answer to `unload`. |

Exactly one terminal event (`done` | `cancelled` | `error`) per accepted `generate`, and one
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
| `h3image` | `vae` only (`transformer` is released after each request so it never coexists with the conditioner on the next request) |
