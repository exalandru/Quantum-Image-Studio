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
| `generate` | see below | Run one image. Rejected with `error` (`code: "busy"`) while another request runs. |
| `cancel` | `id` | Cooperative: honoured between load phases and between denoising steps. A stale id is ignored. |
| `unload` | — | Release every loaded model (`Memory.clearCache()`), answer `unloaded`. Rejected while busy. |
| `quit` | — | Exit after the current step boundary (a running request ends with `cancelled`). |

`generate` fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `id` | string | yes | Echoed on every event of this request. |
| `family` | `"krea2"` \| `"ideogram4"` \| `"h3image"` | yes | |
| `weights` | object | yes | `{"root": <snapshot dir>}`; H3 also `"textEncoder": <dir>`. Paths are absolute; the engine never downloads. |
| `prompt` | string | yes | Ideogram 4: a JSON caption or plain text, as its pipeline accepts. |
| `width`, `height` | int | yes | Validated per family (multiples, bounds); invalid → `error` `code: "invalid"`. |
| `seed` | uint64 | yes | Always concrete (the app draws it). |
| `steps` | int | no | Krea 2 only (default 8). |
| `sampler` | `"er_sde"` \| `"euler"` | no | Krea 2 only (default `er_sde`). |
| `preset` | string | no | Ideogram 4 only (`V4_TURBO_12`, `V4_DEFAULT_20`, `V4_QUALITY_48`; default `V4_DEFAULT_20`). |
| `minArea` | int | no | H3-Image only (default as the pipeline). |
| `out` | string | yes | Absolute `.png` path. Written atomically (`<out>.part` then rename). |

## Events (stdout)

Every event has `"event"`. Request events also have `"id"`.

| `event` | Fields | When |
|---|---|---|
| `ready` | `protocol: 1`, `pid`, `families: [..]` | Once, at start. |
| `loading` | `id`, `component` (`text_encoder` \| `transformer` \| `vae`) | Before loading a component that is not already resident. |
| `loaded` | `id`, `component`, `seconds` | After it. |
| `stage` | `id`, `stage` (`encode` \| `denoise` \| `decode`) | Phase changes. |
| `step` | `id`, `step` (1-based), `steps`, `seconds` (this step) | After each denoising step. |
| `done` | `id`, `out`, `width`, `height`, `seed`, `seconds` (wall, request), `peakMemoryGB` | Success; the PNG exists at `out`. |
| `cancelled` | `id` | After a `cancel` (or `quit`) was honoured; no file at `out`. |
| `error` | `id` (absent for unparseable lines), `code` (`busy` \| `invalid` \| `weights` \| `internal`), `message` | Failure; no file at `out`. |
| `unloaded` | — | Answer to `unload`. |

Exactly one terminal event (`done` | `cancelled` | `error`) per accepted `generate`.

## Residency

The last family's models stay loaded between requests of that family (the second request of the
same family emits no `loading`). A request of another family releases the resident one first. Families
whose pipeline releases a component by design (H3-Image releases its conditioner before the DiT) keep
doing so; they then reload it on the next request and emit `loading` for it.
