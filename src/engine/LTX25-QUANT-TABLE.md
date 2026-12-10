# Quantization decisions (predicateVersion 1)

Measured on the M3 Ultra with `qis-bench ltx25 --measure-quant dit-model|dit|text` (release, upstream no-fast-math metallib), one probe each: the e2e_small stage-1 first call (6x4x5 latent, sigma 1.0, fox prompt contexts) for the DiT, the fox prompt for Gemma/connectors. **Single probe, single seed: ratios near 1.0 are noise-level.**

## Rule

A Linear kind (same module across all 48 blocks / layers) stays bf16 at a bit width when its quantization error exceeds the reference's bf16 distance on the video OR the audio output. **DiT two-level rule**: the per-kind check finds outliers; when ALL DiT block Linears quantized together stay within the reference bf16 distance (video and audio) at that width, no module exceeds it as a whole and every kind is quantized (this is the case at q8 and q6; at q6 `attn1.to_v` and `ff.net.0.proj` exceed 1.0 on the audio velocity alone, by 4 % and 8 %, one probe: noise-level, and excluding them would make q6 LARGER than q8 on disk, 49 GB vs 44 GB). Gemma and connectors have no joint pass at q6/q8, so their per-kind decisions stand. Always bf16, never measured as candidates: embeddings (`embed_tokens`), norms, scale/shift tables, timestep embedders + AdaLN heads, patchify/proj_out, `text_embedding_projection.*` (not a Linear of the engine), the vision/audio towers of the Gemma file (not used, dropped).

- **DiT**: both distances are at the DiT velocity output against an fp32-compute anchor; the quantized runs use fp32 compute (pure weight effect), the reference is the shipping bf16-compute DiT (video 1.122e-01, audio 1.714e-02).
- **Gemma / connectors**: distance of the final video/audio text contexts to the official fp32 golden, bf16 compute; reference = bf16 weights (1.012e-03 video, 9.494e-04 audio); the table shows the marginal weight effect sqrt(d^2 - d_bf^2) / d_bf.

## Why not the Linear-output level

At the output of a single Linear, 8-bit affine (group 64) error is 1.5x-5x the bf16 rounding of that Linear (q6: 3.6x-14x) for EVERY block Linear (table below, last section), so the literal rule would leave the whole model bf16 and the conversion would be empty. The bf16 reference distance is defined at the model output (as in the p1a parity work), and there every block Linear kind passes at 8 bits.

## Table (ratio = quantization distance / reference bf16 distance; > 1 stays bf16)

| Module kind | tensors | q8 video | q8 audio | q8 decision | q6 video | q6 audio | q6 decision |
|---|---|---|---|---|---|---|---|
| DiT `attn1.to_gate_logits` | 48 | 0.06 | 0.05 | quantized | 0.16 | 0.07 | quantized |
| DiT `attn1.to_k` | 48 | 0.10 | 0.08 | quantized | 0.25 | 0.08 | quantized |
| DiT `attn1.to_out.0` | 48 | 0.10 | 0.16 | quantized | 0.41 | 0.53 | quantized |
| DiT `attn1.to_q` | 48 | 0.10 | 0.09 | quantized | 0.32 | 0.21 | quantized |
| DiT `attn1.to_v` | 48 | 0.15 | 0.27 | quantized | 0.41 | 1.04 | quantized |
| DiT `attn2.to_gate_logits` | 48 | 0.27 | 0.17 | quantized | 0.37 | 0.77 | quantized |
| DiT `attn2.to_k` | 48 | 0.02 | 0.01 | quantized | 0.08 | 0.19 | quantized |
| DiT `attn2.to_out.0` | 48 | 0.06 | 0.05 | quantized | 0.15 | 0.14 | quantized |
| DiT `attn2.to_q` | 48 | 0.09 | 0.03 | quantized | 0.28 | 0.18 | quantized |
| DiT `attn2.to_v` | 48 | 0.03 | 0.01 | quantized | 0.12 | 0.07 | quantized |
| DiT `audio_attn1.to_gate_logits` | 48 | 0.00 | 0.02 | quantized | 0.01 | 0.05 | quantized |
| DiT `audio_attn1.to_k` | 48 | 0.00 | 0.04 | quantized | 0.01 | 0.07 | quantized |
| DiT `audio_attn1.to_out.0` | 48 | 0.01 | 0.05 | quantized | 0.02 | 0.18 | quantized |
| DiT `audio_attn1.to_q` | 48 | 0.00 | 0.02 | quantized | 0.01 | 0.10 | quantized |
| DiT `audio_attn1.to_v` | 48 | 0.01 | 0.10 | quantized | 0.03 | 0.29 | quantized |
| DiT `audio_attn2.to_gate_logits` | 48 | 0.01 | 0.02 | quantized | 0.02 | 0.09 | quantized |
| DiT `audio_attn2.to_k` | 48 | 0.00 | 0.02 | quantized | 0.01 | 0.10 | quantized |
| DiT `audio_attn2.to_out.0` | 48 | 0.01 | 0.04 | quantized | 0.03 | 0.07 | quantized |
| DiT `audio_attn2.to_q` | 48 | 0.00 | 0.05 | quantized | 0.01 | 0.13 | quantized |
| DiT `audio_attn2.to_v` | 48 | 0.00 | 0.02 | quantized | 0.03 | 0.16 | quantized |
| DiT `audio_ff.net.0.proj` | 48 | 0.01 | 0.13 | quantized | 0.02 | 0.29 | quantized |
| DiT `audio_ff.net.2` | 48 | 0.01 | 0.11 | quantized | 0.02 | 0.30 | quantized |
| DiT `audio_to_video_attn.to_gate_logits` | 48 | 0.02 | 0.05 | quantized | 0.06 | 0.05 | quantized |
| DiT `audio_to_video_attn.to_k` | 48 | 0.00 | 0.01 | quantized | 0.01 | 0.02 | quantized |
| DiT `audio_to_video_attn.to_out.0` | 48 | 0.01 | 0.03 | quantized | 0.03 | 0.06 | quantized |
| DiT `audio_to_video_attn.to_q` | 48 | 0.00 | 0.00 | quantized | 0.01 | 0.01 | quantized |
| DiT `audio_to_video_attn.to_v` | 48 | 0.02 | 0.01 | quantized | 0.03 | 0.02 | quantized |
| DiT `ff.net.0.proj` | 48 | 0.19 | 0.11 | quantized | 0.53 | 1.08 | quantized |
| DiT `ff.net.2` | 48 | 0.17 | 0.15 | quantized | 0.46 | 0.29 | quantized |
| DiT `video_to_audio_attn.to_gate_logits` | 48 | 0.00 | 0.02 | quantized | 0.01 | 0.02 | quantized |
| DiT `video_to_audio_attn.to_k` | 48 | 0.00 | 0.01 | quantized | 0.00 | 0.06 | quantized |
| DiT `video_to_audio_attn.to_out.0` | 48 | 0.00 | 0.03 | quantized | 0.02 | 0.10 | quantized |
| DiT `video_to_audio_attn.to_q` | 48 | 0.00 | 0.01 | quantized | 0.00 | 0.02 | quantized |
| DiT `video_to_audio_attn.to_v` | 48 | 0.01 | 0.08 | quantized | 0.02 | 0.24 | quantized |
| Gemma `self_attn.q_proj` | 48 (v_proj: 40) | 0.57 | 0.73 | quantized | 0.76 | 0.47 | quantized |
| Gemma `self_attn.k_proj` | 48 (v_proj: 40) | 0.57 | 0.00 | quantized | 1.33 | 1.35 | bf16 |
| Gemma `self_attn.v_proj` | 48 (v_proj: 40) | 0.00 | 0.00 | quantized | 1.56 | 0.93 | bf16 |
| Gemma `self_attn.o_proj` | 48 (v_proj: 40) | 1.02 | 1.12 | bf16 | 1.81 | 0.78 | bf16 |
| Gemma `mlp.gate_proj` | 48 (v_proj: 40) | 0.00 | 0.00 | quantized | 0.48 | 0.00 | quantized |
| Gemma `mlp.up_proj` | 48 (v_proj: 40) | 0.40 | 0.00 | quantized | 1.95 | 1.44 | bf16 |
| Gemma `mlp.down_proj` | 48 (v_proj: 40) | 0.61 | 0.00 | quantized | 2.38 | 1.91 | bf16 |
| text connectors (video+audio) | 16 blocks | 0.97 | 1.11 | bf16 | 4.22 | 3.29 | bf16 |

All DiT block Linears quantized together: q8 video 0.40x / audio 0.30x, q6 video 0.86x / audio 0.87x of the bf16 distance (before the q6 exclusions). All Gemma Linears together (marginal): q8 1.03x, q6 6.01x video.

Kept bf16 at q8: connectors, text_encoder:self_attn.o_proj

Exceed at q6 (and pass at q8): text_encoder:mlp.down_proj, text_encoder:mlp.up_proj, text_encoder:self_attn.k_proj, text_encoder:self_attn.v_proj — stored at **8 bits** inside the 6-bit directory (mixed precision; the loader derives each Linear's width from its stored shapes), so the q6 directory is never larger than the q8 one. Kept bf16 at q6: connectors, text_encoder:self_attn.o_proj.

## q4 (mixed 4-bit): a decision, not a measurement

q4 was NOT measured when this section was written (`--measure-quant` ran q8 and q6 only, the GPU was busy). **Update 2026-12-10:** the `velocity-compare` mode now takes `--q4` (`QISBench/LTX25QuantMeasure.swift:157`) and the q4 DiT velocity was measured against bf16 (video 2.847e-01, audio 1.789e-01 relL2), see `LTX25-FOOTPRINTS.md` "Real conversions and q4 check"; the per-kind decisions below remain the q6 decisions, not a per-kind q4 measurement. The suite rule (every quantized model offers q4, Portal `docs/VISION.md`) fixes the layout; the quality runs listed in the q4 report decide whether it ships. The `4` row of `LTXQuantTable` is therefore equal to the q6 row (the generator script is no longer in the repository; the row was written by hand and says so in its header):

| Kind | q4 storage | Reason |
|---|---|---|
| DiT block Linears (all 34 kinds, video and audio, 48 blocks each; 18.55 G parameters) | **4 bits** | the bulk of the size (the 6 GB the rule is about); the q6 joint check passed (0.86x video / 0.87x audio) but 4 bits quantize about 4x coarser than 6 (16 levels instead of 64), so the joint DiT distance will exceed the bf16 reference at q4: whether it is acceptable is a quality question for the GPU runs, audio reported separately |
| Gemma `self_attn.q_proj`, `mlp.gate_proj` | **4 bits** | the two Gemma kinds that passed at q6 (q6 ratios 0.76 / 0.47 video / audio, 0.48 / 0.00) |
| Gemma `self_attn.k_proj`, `v_proj`, `mlp.up_proj`, `mlp.down_proj` | **8 bits** | the q6 table's 8-bit kinds: they already exceeded the bf16 distance at 6 bits (1.33-2.38x), 4 bits would be worse |
| text connectors (`*_embeddings_connector`) | bf16 | 4.22x / 3.29x at q6 |
| Gemma `self_attn.o_proj` | bf16 | 1.81x at q6, 1.02x even at q8 |
| embeddings, norms, scale/shift tables, timestep embedders + AdaLN heads, patchify / proj_out, `text_embedding_projection.*` | bf16 | never candidates (see Rule) |
| audio VAE, vocoder, video VAE, latent upscaler | bf16, byte copies | not Linears of this table; unchanged at every width |

The loader needs nothing new: each Linear's width comes from its stored shapes and must be the job's `bits` (4) or 8. Size: **about 33.0 GB** (estimate: q6 38.6 GB minus 0.25 B per parameter x the 22.4 G parameters that go from 6 to 4 bits; q8 minus q6 gives the same 22.4 G from 5.6 GB, and the DiT block Linears alone count 18.55 G from the table's shapes, so the Gemma q / gate Linears are 3.85 G), see `LTX25-FOOTPRINTS.md`.

## Linear-output level (evidence for the section above)

Per-Linear-kind relL2 of the output at the real activations (bf16 compute vs fp32 compute). 'bf16 ref' = bf16 rounding of the Linear itself.

| kind | in x out | calls | bf16 ref | q8 | q6 | q8/bf16 | q6/bf16 |
|---|---|---|---|---|---|---|---|
| attn1.to_gate_logits | 4096x32 | 48 | 1.62e-03 | 3.76e-03 | 1.05e-02 | 2.3 | 6.5 |
| attn1.to_k | 4096x4096 | 48 | 1.61e-03 | 4.12e-03 | 1.17e-02 | 2.6 | 7.3 |
| attn1.to_out.0 | 4096x4096 | 48 | 1.66e-03 | 5.83e-03 | 1.74e-02 | 3.5 | 10.5 |
| attn1.to_q | 4096x4096 | 48 | 1.63e-03 | 4.69e-03 | 1.36e-02 | 2.9 | 8.4 |
| attn1.to_v | 4096x4096 | 48 | 1.66e-03 | 6.23e-03 | 1.85e-02 | 3.8 | 11.1 |
| attn2.to_gate_logits | 4096x32 | 48 | 1.43e-03 | 1.56e-03 | 2.31e-03 | 1.1 | 1.6 |
| attn2.to_k | 4096x4096 | 48 | 1.66e-03 | 2.53e-03 | 6.04e-03 | 1.5 | 3.6 |
| attn2.to_out.0 | 4096x4096 | 48 | 1.61e-03 | 2.60e-03 | 6.36e-03 | 1.6 | 3.9 |
| attn2.to_q | 4096x4096 | 48 | 1.65e-03 | 4.52e-03 | 1.31e-02 | 2.7 | 8.0 |
| attn2.to_v | 4096x4096 | 48 | 1.66e-03 | 2.89e-03 | 7.37e-03 | 1.7 | 4.4 |
| audio_attn1.to_gate_logits | 2048x32 | 48 | 1.67e-03 | 4.03e-03 | 1.17e-02 | 2.4 | 7.0 |
| audio_attn1.to_k | 2048x2048 | 48 | 1.60e-03 | 4.01e-03 | 1.14e-02 | 2.5 | 7.1 |
| audio_attn1.to_out.0 | 2048x2048 | 48 | 1.65e-03 | 4.79e-03 | 1.41e-02 | 2.9 | 8.6 |
| audio_attn1.to_q | 2048x2048 | 48 | 1.62e-03 | 4.55e-03 | 1.33e-02 | 2.8 | 8.2 |
| audio_attn1.to_v | 2048x2048 | 48 | 1.66e-03 | 6.90e-03 | 2.07e-02 | 4.2 | 12.5 |
| audio_attn2.to_gate_logits | 2048x32 | 48 | 1.66e-03 | 2.35e-03 | 5.46e-03 | 1.4 | 3.3 |
| audio_attn2.to_k | 2048x2048 | 48 | 1.66e-03 | 4.69e-03 | 1.35e-02 | 2.8 | 8.2 |
| audio_attn2.to_out.0 | 2048x2048 | 48 | 1.65e-03 | 4.96e-03 | 1.32e-02 | 3.0 | 8.0 |
| audio_attn2.to_q | 2048x2048 | 48 | 1.64e-03 | 7.77e-03 | 2.39e-02 | 4.7 | 14.6 |
| audio_attn2.to_v | 2048x2048 | 48 | 1.66e-03 | 5.17e-03 | 1.51e-02 | 3.1 | 9.1 |
| audio_ff.net.0.proj | 2048x8192 | 48 | 1.64e-03 | 3.15e-03 | 8.42e-03 | 1.9 | 5.1 |
| audio_ff.net.2 | 8192x2048 | 48 | 1.67e-03 | 5.18e-03 | 1.26e-02 | 3.1 | 7.6 |
| audio_to_video_attn.to_gate_logits | 4096x32 | 48 | 1.70e-03 | 2.31e-03 | 5.18e-03 | 1.4 | 3.0 |
| audio_to_video_attn.to_k | 2048x2048 | 48 | 1.61e-03 | 4.15e-03 | 1.21e-02 | 2.6 | 7.5 |
| audio_to_video_attn.to_out.0 | 2048x4096 | 48 | 1.65e-03 | 4.27e-03 | 1.20e-02 | 2.6 | 7.2 |
| audio_to_video_attn.to_q | 4096x2048 | 48 | 1.66e-03 | 6.30e-03 | 1.90e-02 | 3.8 | 11.5 |
| audio_to_video_attn.to_v | 2048x2048 | 48 | 1.66e-03 | 7.69e-03 | 2.36e-02 | 4.6 | 14.2 |
| ff.net.0.proj | 4096x16384 | 48 | 1.57e-03 | 2.40e-03 | 5.84e-03 | 1.5 | 3.7 |
| ff.net.2 | 16384x4096 | 48 | 1.66e-03 | 5.09e-03 | 1.29e-02 | 3.1 | 7.8 |
| video_to_audio_attn.to_gate_logits | 2048x32 | 48 | 1.69e-03 | 2.28e-03 | 4.99e-03 | 1.3 | 2.9 |
| video_to_audio_attn.to_k | 4096x2048 | 48 | 1.66e-03 | 5.29e-03 | 1.55e-02 | 3.2 | 9.4 |
| video_to_audio_attn.to_out.0 | 2048x2048 | 48 | 1.66e-03 | 5.38e-03 | 1.65e-02 | 3.2 | 9.9 |
| video_to_audio_attn.to_q | 2048x2048 | 48 | 1.65e-03 | 4.77e-03 | 1.44e-02 | 2.9 | 8.7 |
| video_to_audio_attn.to_v | 4096x2048 | 48 | 1.66e-03 | 7.03e-03 | 2.11e-02 | 4.2 | 12.7 |
