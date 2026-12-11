# Footprints, LTX-2.5 distilled (measured)

M3 Ultra 96 GB, release build, `qis-engine --serve` driven by `build/agents/p1b/serve_client.py` (command: `build/agents/p1b/run_fp.sh <bf16|q8|q6> <w> <h>`), one T2V clip, 121 frames at 24 fps, **with sound**, seed 42, fox prompt, `/usr/bin/time -l` around the engine process. **Every number is a single run (no repeats, no variance); the first run of a precision reads its weights cold from disk, later ones partly from the page cache** (text encoder / DiT load seconds especially). bf16 = the official snapshot loaded as it is; q8 / q6 = the converted directories (`MODEL-FORMAT.md`). Stage times are wall seconds of that stage as logged by the engine; MLX peak = max over the stages of `Memory.peakMemory` (active buffers only); the peak footprint is the kernel's `phys_footprint` high-water mark of the whole process: the number the install sheet needs.

## 768x512x121 (stage 1 1536 video tokens at half size, stage 2 6144 at full size)

| precision | size | text enc. (s) | DiT load (s) | stage 1 x8 (s) | upscale (s) | stage 2 x3 (s) | audio (s) | video decode (s) | wall (s) | MLX peak (GB) | `/usr/bin/time -l` peak footprint (GB) | max RSS (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 71.1 GB | 10.1 | 9.9 | 25.1 | 0.5 | 37.0 | 0.8 | 24.9 | 109.2 | 39.9 | 42.3 | 39.4 |
| q8 | 44.2 GB | 3.2 | 0.6 | 24.6 | 0.3 | 36.8 | 0.8 | 25.3 | 92.3 | 22.5 | 24.9 | 22.7 |
| q6 | 38.6 GB | 7.4 | 4.2 | 25.1 | 0.5 | 37.6 | 0.8 | 26.0 | 102.3 | 18.2 | 20.3 | 18.1 |

Per-stage MLX peak (GB): bf16: text 24.5, DiT load 38.0, stage 1 38.8, stage 2 39.9, video decode 18.2; q8: text 15.1, DiT load 20.6, stage 1 21.6, stage 2 22.5, video decode 18.2; q6: text 14.1, DiT load 16.0, stage 1 16.9, stage 2 17.9, video decode 18.2

## 1408x768x121 (stage 1 4224 video tokens at half size, stage 2 16896 at full size)

| precision | size | text enc. (s) | DiT load (s) | stage 1 x8 (s) | upscale (s) | stage 2 x3 (s) | audio (s) | video decode (s) | wall (s) | MLX peak (GB) | `/usr/bin/time -l` peak footprint (GB) | max RSS (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 71.1 GB | 10.1 | 9.9 | 65.9 | 0.9 | 131.2 | 0.8 | 75.0 | 294.6 | 47.9 | 45.1 | 39.4 |
| q8 | 44.2 GB | 7.6 | 5.4 | 65.7 | 0.9 | 126.4 | 0.8 | 77.6 | 285.3 | 47.9 | 31.5 | 22.7 |
| q6 | 38.6 GB | 7.4 | 2.2 | 67.0 | 0.9 | 128.0 | 0.8 | 77.8 | 284.9 | 47.9 | 31.5 | 18.2 |

Per-stage MLX peak (GB): bf16: text 24.5, DiT load 38.0, stage 1 39.5, stage 2 42.2, video decode 47.9; q8: text 15.1, DiT load 20.6, stage 1 22.0, stage 2 24.8, video decode 47.9; q6: text 14.2, DiT load 16.0, stage 1 17.4, stage 2 20.1, video decode 47.9

Size on disk: bf16 = the five official files the engine reads (71.1 GB; the snapshot also holds files the engine does not use); q8 = 44.2 GB and q6 = 38.6 GB converted directories (including the byte-copied VAEs, upscaler and tokenizer).

## Quality: converted DiT velocity vs bf16 (first call of the goldens)

e2e_small stage-1 first call (6x4x5 latent, sigma 1.0, fox contexts), the whole 48-block converted DiT (`qis-bench ltx25 --measure-quant velocity-compare`). Single probe. The bf16 row is the reference's own rounding: the bound a converted model is judged against (`QUANT-TABLE.md`).

| Comparison | video velocity relL2 | audio velocity relL2 | fp32-compute converted vs fp32 anchor (video) | (audio) |
|---|---|---|---|---|
| bf16 (official) vs fp32 anchor | 1.122e-01 | 1.714e-02 |  |  |
| q8 converted vs bf16 (both bf16 compute) | 8.345e-02 | 3.457e-02 | 4.452e-02 | 5.104e-03 |
| q6 converted vs bf16 (both bf16 compute) | 1.195e-01 | 4.259e-02 | 9.696e-02 | 1.485e-02 |


Per-module quantization quality (relL2 of the DiT velocity with one Linear kind quantized, per kind, q8 and q6): `QUANT-TABLE.md`.

## Warm engine and faster decode (brief P4; supersedes the decode and load columns above for the shipped engine)

Same machine and request (121 frames, 24 fps, with sound), release `qis-engine --serve` (`build/agents/p4/warm_client.py`), **single runs**, page cache warm. The converted q8 / q6 components now stay resident between requests (`PROTOCOL.md`, "Residency"); the decode runs with MLX's Winograd conv off and a decode window sized by a budget (whole clip at 768x512, 8 latent frames at 1344x768) instead of 2 + 6 context frames; `silu(pixelNorm(x))` runs as one compiled kernel.

| precision | size | request | wall (s) | video decode (s) | MLX peak in decode (GB) | process peak footprint (GB) | resident set, MLX active (GB) |
|---|---|---|---|---|---|---|---|
| q8 before (loads per request) | 768x512 | 1, 2, 3 | 92.9 / 90.0 / 90.3 (warm residency, before the decode change) | 25.0 / 24.6 / 24.9 | 61.3 | 58.8 | 43.9 |
| q8 after | 768x512 | 1, 2 | 83.3 / 72.6 | 7.4 / 7.2 | 57.6 | 59.1 | 43.8 |
| q6 after | 768x512 | 1, 2 | 89.2 / 79.3 | 8.0 / 7.9 | 52.1 | 53.5 | 38.3 |
| q8 before | 1344x768 | 1 | 261.7 | 71.0 | 88.8 | 73.1 | 44.0 |
| q8 after | 1344x768 | 1 | 216.9 | 25.6 | 68.2 | 67.8 | 44.0 |

Times drifted upward by 5-10 % between runs of the same configuration later in the session (the machine, not the code); compare within a row only.

Warm resident set (MLX active memory with Gemma, connectors, DiT, video encoder/decoder, audio VAE, vocoder and upsampler held, q8): **43.9 GB** after request 1 at 768x512 (43.85 GB `resident` event; 44.0 GB in the 1344x768 run); q6 38.3 GB. Process peak footprint = resident set + the working set of the request (59.1 GB at 768x512, 67.8 GB at 1344x768 for q8).

Stage seconds after the P4 changes, q8, single runs (`build/agents/p4/warmB768.stderr`, `warmB1344.stderr`; these are the figures `LTXEstimate` is built from; 768x512 = request 2 of the warm run, 1344x768 = one request, 1344 not 1408 wide):

| size | text enc. (s) | DiT load (s) | stage 1 x8 (s) | upscale (s) | stage 2 x3 (s) | audio (s) | video decode (s) | wall (s) |
|---|---|---|---|---|---|---|---|---|
| 768x512 (6144 tokens), request 2 | 2.4 | 0.0 | 24.6 | 0.3 | 36.8 | 0.8 | 7.2 | 72.6 |
| 1344x768 (16128 tokens), request 1 | 7.1 | 0.7 | 62.5 | 0.8 | 118.8 | 0.8 | 25.6 | 216.9 |

## q4 (mixed 4-bit) estimates: `measured: false`

Nothing below was run (GPU busy, no conversion of real models). Derived from the measured q8 / q6 rows above and the tensor shapes of `LTX25-QUANT-TABLE.md`: from q6 to q4 exactly the DiT block Linears (18.55 G parameters, summed from the table's shapes x 48 blocks) and the Gemma `q_proj` / `gate_proj` (3.85 G, the remainder of the 5.6 GB that q8 -> q6 saves at 0.25 B per parameter) lose 0.25 B per parameter (4 bits + the bf16 scale and bias of each group of 64 = 0.5625 B instead of 0.8125), 22.4 G x 0.25 = **5.6 GB**. The Gemma k / v / up / down kinds are at 8 bits in both, the connectors, `o_proj`, embeddings, VAEs, upscaler and tokenizer are unchanged.

| precision | size | warm resident set (MLX active, GB) | process peak footprint 768x512 (GB) | DiT load peak (GB) | `measured` |
|---|---|---|---|---|---|
| q8 | 44.2 GB | 43.9 | 59.1 | 20.6 | true |
| q6 | 38.6 GB | 38.3 | 53.5 | 16.0 | true |
| **q4 (estimate)** | **33.0 GB** | **32.7** | **47.9** | **11.4** | **false** |

The q4 row is q6 minus 5.6 GB in every size column (the q8 -> q6 step moves all four columns by 5.6 GB, 5.6 GB, 5.6 GB and 4.6 GB: the DiT load by the DiT's 18.55 G parameters only). Per-stage MLX peaks at 768x512 would be about text 13.1 (Gemma's q / gate save 1 GB), DiT load 11.4, stage 1 12.3, stage 2 13.3, video decode 18.2 (unchanged: it does not depend on the weights). Speed: q6 was not faster than q8 (the stage times above), so no speed claim is made for q4. Quality: not measured.

## Real conversions and q4 check (2026-12-10, publication)

`qis-bench convert ltx25` on the official snapshot (pinned revision, sha256 verified), M3 Ultra, `/usr/bin/time -l`:

| Variant | Bytes written | Wall | Peak memory footprint |
|---|---|---|---|
| q8 | 44,206,806,922 | 58 s | 72.6 GB |
| q6 | 38,641,226,602 | 51 s | 72.6 GB |
| q4 | 33,075,646,482 | 46 s | 71.1 GB |

- The q4 size confirms the estimate above (33.0 GB). The conversion peak is about 72 GB, not the 7-8 GB the publication notes assumed: plan the conversion as a GPU-alone job on a 96 GB Mac.
- The new q8 is tensor-for-tensor identical (names, dtypes, shapes, data bytes) to the q8 written by the earlier converter; the byte copies are identical.
- Velocity vs bf16 (same probe as the quality section; video / audio relL2): q6 1.194e-01 / 4.259e-02, **q4 2.847e-01 / 1.789e-01**; peak 65.6 GB.
- Cold `qis-bench ltx25` clip 768x512x121 with sound, seed 42: peak footprint q8 25.0 GB, q6 20.4 GB, q4 16.2 GB; about 80-86 s each.
- Rendering is deterministic: the same q4 clip rendered twice has identical video and audio frames (framemd5).
- Same-seed clips of q8, q6 and q4 (fox seed 42, street musician seed 7): the user judged q4 usable and q8 barely better; the music drifts between variants (quantization changes the trajectory). q4 published on that basis.
