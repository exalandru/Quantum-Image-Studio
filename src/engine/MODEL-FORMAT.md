# QIS Converter Output Format (v2)

The QIS converter turns official HuggingFace model snapshots into prequantized MLX affine components
(8, 6, or 4 bits, group size 64). Two callers use it: `qis-bench convert` (the publishing CLI, every
family, directory input) and the `convert` request of `qis-engine --serve` (on-device conversion of
`h3image` and `anima` only, file-map input; see `PROTOCOL.md`).

**The engine never reads this layout back.** The directory below and its `qis-model.json` are the
converter's *output record*: the app (or QuantumPublish) turns the record into a store manifest (paths,
bytes, sha256, bits, group size) and the store holds the files. A `generate` job names files by their
logical path in `weights.models[].files` (`PROTOCOL.md`, "weights"); the engine does not open a
directory and does not look at `qis-model.json`. The logical paths of a store model are the paths
below, with one exception: a published Fibo 2.0 model has one `transformer/` component (the converter
writes `transformer_dev/` and `transformer_turbo/`; publishing renames the one it ships).

- **Format v2** (current): adds the Qwen3-VL vision tower (`model.visual.*`, 351 tensors) to
  `qwen21`'s `text_encoder/` component so reference-image editing works offline.

## Directory Layout

One output directory per conversion (`out`):

```text
<out>/
├── qis-model.json                          # Output record (version, metadata, bytes, SHA-256)
├── text_encoder/
│   ├── model-00001-of-NNNNN.safetensors    # Quantized shards (<= 5 GB each), or model.safetensors
│   ├── model.safetensors.index.json        # Present when > 1 shard
│   └── config.json                         # Copied from source (if present)
├── transformer/
│   ├── diffusion_pytorch_model-00001-of-NNNNN.safetensors  # (or diffusion_pytorch_model.safetensors)
│   ├── diffusion_pytorch_model.safetensors.index.json      # Present when > 1 shard
│   └── config.json
├── unconditional_transformer/              # Ideogram 4 only (same layout as transformer/)
├── transformer_aesthetic/                  # Anima only (Aesthetic v1.1 DiT, canonical keys)
├── transformer_turbo/                      # Anima only (Turbo v1.0 DiT, canonical keys)
├── text_conditioner/                       # Anima only (bf16 unquantized llm_adapter, 118 tensors)
├── vae/
│   ├── diffusion_pytorch_model.safetensors # Original dtype, byte-for-byte copy
│   └── config.json
├── tokenizer/
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── ...                                 # chat_template.*, vocab.json, merges.txt, etc.
└── t5_tokenizer/                           # Anima only (T5 vocabulary indexing llm_adapter)
```

Conversion writes to `<out>.partial/` and atomically renames to `<out>` only after every shard,
copied file, and `qis-model.json` has been finalized. Any cancellation or error removes
`<out>.partial/`.

## `qis-model.json` Schema

```json
{
  "bits": 8,
  "components": {
    "text_encoder": {
      "bits": 8,
      "files": [
        {
          "bytes": 4321098765,
          "path": "text_encoder/model.safetensors",
          "sha256": "..."
        }
      ],
      "groupSize": 64,
      "quantized": true,
      "totalBytes": 4321098765
    },
    "tokenizer": {
      "files": [ ... ],
      "quantized": false,
      "totalBytes": 12345678
    },
    "transformer": { ... },
    "vae": {
      "files": [ ... ],
      "quantized": false,
      "totalBytes": 254123456
    }
  },
  "family": "krea2",
  "formatVersion": 1,
  "groupSize": 64,
  "modelId": "krea/Krea-2-Turbo",
  "predicateVersion": 1,
  "sourceRepo": "krea/Krea-2-Turbo",
  "sourceRevision": "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
}
```

## Quantized Tensor Layout

Each quantized `.safetensors` shard stores MLX affine quantized tensors (`mode = .affine`,
`groupSize = 64`, `bits ∈ {8, 6, 4}`):

- For a quantized linear weight `<prefix>.weight` of original shape `[outFeatures, inFeatures]`:
  - `<prefix>.weight`: `U32` (`uint32`), shape `[outFeatures, (inFeatures * bits) / 32]` (packed)
  - `<prefix>.scales`: `BF16` (`bfloat16`), shape `[outFeatures, inFeatures / groupSize]`
  - `<prefix>.biases`: `BF16` (`bfloat16`), shape `[outFeatures, inFeatures / groupSize]`
- If the linear layer also has an additive bias, it stays under `<prefix>.bias` (singular, 1D
  `[outFeatures]`), distinct from `<prefix>.biases` (plural, 2D quantization zero-points).
- Unquantized tensors stay in their original dtype (or `F32` for H3-Image `_keep_in_fp32_modules`;
  `BF16` for dequantized Ideogram 4 FP8 non-quantized weights).
- Quantized triplets (`weight`, `scales`, `biases`) are never split across shard boundaries.
- Each quantized shard header includes `__metadata__`:
  `qis_format_version`, `qis_quantized`, `qis_bits`, `qis_group_size`, `qis_predicate_version`.

## Per-Family Quantization Predicates (`predicateVersion = 1`)

Common rule: only 2D `.weight` tensors with `shape[1] % 64 == 0` are eligible. VAEs are always kept
in their original dtype. Unused Qwen3-VL keys (`lm_head.*`, truncated tail layers beyond each
family's `Qwen3TextConfig.numHiddenLayers`, and `visual.*` / `model.visual.*` for text-only families)
are omitted during conversion. For `qwen21` (v2), `model.visual.*` is retained in `text_encoder/`
with its 2D linears (`shape[1] % 64 == 0`) quantized and `pos_embed.weight`, `patch_embed.proj.*`,
`mlp.linear_fc2.*` (`in=4304`), norms, and biases kept in bf16.

| Family | Component | Quantized | Kept Unquantized (and why) | Divergence vs mflux 0.24 |
|---|---|---|---|---|
| All 6 | `text_encoder` (Qwen3) | All 7 decoder-layer linears (`q/k/v/o_proj`, `gate/up/down_proj`) | `embed_tokens.weight` (bf16), all RMSNorms (1D) | mflux's generic `hasattr(module, "to_quantized")` also quantizes `nn.Embedding`; we keep `embed_tokens.weight` in bf16 per Brief Q1 ("exceptions: embeddings, norms, ..."). |
| `krea2` | `transformer` | `blocks.*`, `txtfusion.{layerwise,refiner}_blocks.*`, `txtmlp.*` | `first.*`, `tmlp.*`, `tproj.*`, `last.*`, `txtfusion.projector.weight` (`in=12`), all norms/mod vectors | mflux 0.24 (`krea2_weight_definition.py`) quantizes every linear with `shape[-1] % 64 == 0`. We additionally exclude `first`, `tmlp`, `tproj`, `last` (~0.5 GB total) to preserve timestep/modulation/output accuracy at 6-bit and 4-bit. |
| `qwen21` | `transformer` | Every 2D `.weight` with `shape[1] % 64 == 0` | All norms and biases | Matches `Qwen21WeightDefinition.quantization_predicate` (`tools/goldens/reference/qds/qwen21/weights.py` (the frozen reference port)) and existing `Qwen21Transformer` bit-for-bit. |
| `flux3` | `transformer` | Every 2D `.weight` with `shape[1] % 64 == 0` | All norms | Matches `Flux3KleinWeightDefinition.quantization_predicate` (`mflux 0.24`) and existing `Flux3Transformer` bit-for-bit. |
| `anima` | `transformer_aesthetic` + `transformer_turbo` (8, 6 bits uniform; **4 bits mixed**, see below) | Every 2D `.weight` with `shape[1] % 64 == 0` (canonical Cosmos keys translated from `model.diffusion_model.*`); at 4 bits only the bulk Linears (`attn1.*`, `ff.*` of blocks 1-26) are stored at 4, the protected set below at 8 | `patch_embed.proj.weight` (`in=68`), all RMSNorms (1D), and `text_conditioner/` (`llm_adapter`, 118 tensors kept bf16 unquantized) | Matches `AnimaWeightDefinition.quantization_predicate` (`tools/goldens/reference/qds/anima/weights.py` (the frozen reference port)) bit-for-bit. One directory holds shared `text_encoder/`, `text_conditioner/`, `vae/`, `tokenizer/`, `t5_tokenizer/` once plus both DiTs (`transformer_aesthetic/` and `transformer_turbo/`), so switching Aesthetic/Turbo never reconverts. |
| `h3image` | `transformer` | `transformer_blocks.*`, `token_refiner.refiner_blocks.*` 2D `.weight` with `shape[1] % 64 == 0` | `proj_in.*`, `time_embedder.*`, `pdd_proj_out.*` (`F32`); `context_embedder.*`, `norm_out.*` (`BF16`); all norms | Matches existing `H3ImageTransformer.shouldQuantizeWeight` bit-for-bit (mflux has no H3-Image). |
| `ideogram4` | `transformer` + `unconditional_transformer` | FP8 dequantized to bf16, then requantized: `llm_cond_proj`, `layers.*.attention.{qkv,o}`, `layers.*.feed_forward.{w1,w2,w3}`, `layers.*.adaln_modulation` | `embed_image_indicator.weight` (embedding table, bf16), `input_proj.*`, `t_embedding.*`, `adaln_proj.*`, `final_layer.*` (bf16), all norms | mflux 0.24 leaves Ideogram 4 in FP8 (`Fp8Linear` lacks `to_quantized`). Per Brief Q1, we dequantize FP8 to bf16 and requantize to MLX affine 8/6/4-bit, excluding embeddings and input/timestep/output heads. |
| `ideogram46` | `transformer` (no unconditional transformer) | bf16 source (no FP8 step). Attention is fused at conversion: upstream `layers.N.attention.to_q/to_k/to_v.weight` become `layers.N.attention.qkv.weight` (rows [q; k; v]) and `attention.to_out.0.weight` becomes `attention.o.weight`. Requantized: `llm_cond_proj`, `layers.*.attention.{qkv,o}`, `layers.*.feed_forward.{w1,w2,w3}`, `layers.*.adaln_modulation` | `embed_image_indicator.weight`, **`reference_latent_indicator.weight`** (an `Embedding(2, 4608)`: quantizing it would break the lookup), **`ref_latent_proj.*`** (bf16, plan I-D2), `input_proj.*`, `t_embedding.*`, `adaln_proj.*`, `final_layer.*`, all norms | Text encoder: Qwen3-VL language tower only (`language_model.*`; `visual.*`, `norm` and `lm_head` are not stored: plan I-D3); the VAE and the tokenizer files are copied. Logical paths: `text_encoder/model-0000N-of-0000M.safetensors` (+ index, config.json), `transformer/diffusion_pytorch_model-0000N-of-0000M.safetensors` (+ index, config.json), `vae/diffusion_pytorch_model.safetensors` (+ config.json), `tokenizer/{tokenizer.json, tokenizer_config.json, chat_template.jinja}`. Published ready-made (`quantum-suite/…`, never converted on the device). |
| `fibo2` | `transformer_dev` + `transformer_turbo` (8, 6, 4 bits) | Every 2D `.weight` with `shape[1] % 64 == 0` | `perceiver.latent_queries`, all RMSNorms and biases | Matches `Fibo2WeightDefinition.quantization_predicate` (`mflux 0.24`). One directory holds shared `text_encoder/` (Qwen3-VL-4B 35 layers + 24-layer vision tower), `vae/` (FLUX.2 VAE), and `tokenizer/` once plus both transformers (`transformer_dev/` and `transformer_turbo/`). |
| `moss` | `text_encoder` (Qwen3.5-9B hybrid) + `transformer` (8, 6, 4 bits) | All 2D linears with `shape[1] % 64 == 0`: Qwen3.5 `in_proj_{qkv,z,a,b}`, `out_proj`, `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`; transformer `video_embedder`, `text_embedder.*`, `time_embedding.*`, `shared_block_modulation`, `video_head_modulation`, `layers.*.proj.*`, `final_linear_video` | **Text encoder**: `embed_tokens.weight` (bf16, embedding table), **Gated DeltaNet state & conv parameters**: `linear_attn.A_log` (1D `[32]`, exponential decay log-rate), `linear_attn.dt_bias` (1D `[32]`, softplus time-step bias), `linear_attn.conv1d.weight` (3D `[8192, 1, 4]`, depthwise causal conv kernel — non-2D and sensitive to recurrence dynamics), `linear_attn.norm.weight` (1D `[128]`, gated RMSNorm), plus all 1D RMSNorms (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`). `visual.*` (333 tensors) omitted. **Transformer**: all 1D RMSNorms and biases kept bf16; `rope.bands` (derived float32 constant) omitted. **VAE**: small-decoder FLUX.2 VAE (`[96, 192, 384, 384]`) copied byte-for-byte. | Matches `MOSSImageWeightDefinition.quantization_predicate` (`mflux 0.24`) on all linear layers; keeps `embed_tokens.weight` in bf16 per QIS convention. |

### Anima at 4 bits (mixed, `AnimaQuantPolicy`)

A uniform 4-bit Anima degrades severely (`8967a1a`), so a q4 Anima model stores most of its Linears at 4 bits and the sensitive ones at **8 bits**
(the engine reads every Linear's width from its stored shapes; the job's `bits` is 4 and each width must be 4 or 8). q8 and q6 stay uniform. The
protected set, chosen from the Cosmos-Predict2 architecture (no Anima measurement exists yet; the GPU parity / quality runs decide whether q4 ships, see
the q4 report), each with its reason:

| Protected at 8 bits in q4 | Params | Why |
|---|---|---|
| the whole Qwen3-0.6B `text_encoder/` (all 28 layers) | 0.44 G | every prompt goes through it and its error reaches all 28 cross-attentions; 8 instead of 4 bits costs 0.22 GB |
| `time_embed.t_embedder.linear_{1,2}` | 16.8 M x 2 DiTs | the timestep embedding and its adaLN projection feed every block |
| `norm1/2/3.linear_{1,2}` of every block (adaLN-LoRA modulation: shift, scale, gate) | 6.3 M per block | they multiply the whole residual stream; a small error is amplified in all 28 blocks |
| `norm_out.linear_{1,2}`, `proj_out` | 2.6 M | the output head: no later layer corrects its error |
| `attn2.{to_q,to_k,to_v,to_out.0}` of every block (cross-attention to the text) | 12.6 M per block | the only path from the prompt into the image |
| every Linear of `transformer_blocks.0` and `transformer_blocks.27` (`protectedEdgeBlocks = 1`) | 69.2 M per block | the blocks next to the patch embedding and the output head translate between them and the residual stream |

Stored at 4 bits: `attn1.{to_q,to_k,to_v,to_out.0}` and `ff.net.0.proj`, `ff.net.2` of blocks 1-26, in both DiTs (2 x 1.309 G parameters of 4.353 G). Bf16 in
every model: `patch_embed.proj` (68 input columns), all norms, `text_conditioner/` (the whole `llm_adapter`). Estimated size 4.17 GB (q8 5.47 GB, q6 4.39
GB, `measured: false` in the app's `footprints.json`): both DiTs are stored in one model and the protected set is 40 % of the quantized parameters (0.65 G of each DiT's 1.96 G, plus the 0.44 G encoder), so q4 saves only
0.22 GB over q6. A leaner set (no cross-attention protection, or the encoder at 4 bits) would reach 3.6-3.9 GB; that trade belongs to the quality runs.

## LTX-2.5 (`family: "ltx25"`, written by `LTXConverter`, `qis-bench convert ltx25`)

LTX is published, not converted on the device (`--serve convert` refuses it); the publishing CLI converts the official `Lightricks/LTX-2.5` snapshot
(distilled 22B DiT, Gemma 4 12B text backbone, video / audio VAE, x2 latent upscaler) into MLX affine components, 8, 6 or 4 bits, group size 64, and
writes the common `qis-model.json` record next to them. It reuses the shared safetensors reader / writer (`SafetensorsReader`,
`SafetensorsSingleShardWriter`, `copyFileWithSHA256`); the quantization table is LTX's own (`LTX25-QUANT-TABLE.md`, generated into `LTXQuantTable`).

```text
transformer/model-0000N.safetensors      22B DiT + the two text connectors (connectors stay bf16), ~2 GB shards
text_encoder/model-0000N.safetensors     Gemma 4 12B text backbone (+ text_embedding_projection.*), vision / audio towers dropped; shard metadata `gemma_config`
video_vae/ltx-2.5-video-vae-conv-bf16.safetensors        byte copy: conv decoder + ENCODER (image conditioning) + per-channel statistics
audio_vae/ltx-2.5-audio-vae-bf16.safetensors             byte copy: audio VAE decoder + vocoder
upscaler/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors   byte copy
tokenizer/{tokenizer.json, tokenizer_config.json, chat_template.jinja}   licensed Diffusers tokenizer files
qis-model.json
```

The store takes these as logical paths (`transformer/…`, `text_encoder/…`, `video_vae/…`, `audio_vae/…`, `upscaler/…`, `tokenizer/…`); the engine
finds each component by prefix and never by file name. `qis-model.json`: `bits` = the requested width, per component `quantized` / `bits`
(transformer and text encoder: the requested width; the byte-copied VAEs, the upscaler and the tokenizer: `quantized: false`).

**Per-tensor widths are in the tensors.** Per Linear *kind* (the same module in all 48 blocks / layers) the converter decides between bf16, the requested
width and, inside a 6- or 4-bit model, 8 bits (kinds that exceed the bf16 reference distance at 6 bits but not at 8; the q4 model uses the q6 decisions, see `LTX25-QUANT-TABLE.md`). The engine needs no table for this: each
Linear's width is `packed.cols x 32 / (scales.cols x groupSize)` of its own stored shapes, and the job's `bits` is checked against it (it must be the
model's width, or 8 inside a model below 8 bits). Which kinds are what is publication metadata only (`ConvertResult.keepBF16Kinds` /
`storedAt8Kinds`, printed by the CLI).

| Component | q8 | q6 | q4 (mixed) |
|---|---|---|---|
| `transformer` blocks (video/audio self + cross attention incl. gates, audio<->video attention, both FFNs) | all quantized | all quantized | all at 4 |
| text connectors (`*_embeddings_connector`) | bf16 | bf16 | bf16 |
| Gemma q/k/v/gate/up/down | quantized | q and gate at 6, k/v/up/down at 8 | q and gate at 4, k/v/up/down at 8 |
| Gemma `o_proj` | bf16 | bf16 | bf16 |

Never candidates: embeddings, norms, scale/shift tables, timestep embedders + AdaLN heads, patchify / proj_out, `text_embedding_projection.*`, the keyframe
embedding. Eligible: 2D `.weight` with `in % 64 == 0`; a quantized triplet is never split across shards. The converted weights are bit-identical to quantizing
the official bf16 tensor at load (`quantized(w, 64, bits)`): asserted by `LTXConverterTests.testConvertedTensorsEqualAtLoadQuantization` on a real conversion.

Memory while converting: one tensor read at a time, quantized, evaluated, parked in a shard dictionary (~2 GB), streamed out, `Memory.cacheLimit` 256 MB (engine peak
footprint 7.5 GB q8 / 6.5 GB q6 (q4 not measured) for the 68 GB snapshot, about one minute on the M3 Ultra, measured with the former writer).
**That 7.5 GB figure is superseded:** the real conversions of 2026-12-10 (`qis-bench convert ltx25`, current writer) peaked at about 72 GB
(q8 72.6, q6 72.6, q4 71.1 GB, `/usr/bin/time -l`), see `LTX25-FOOTPRINTS.md` "Real conversions and q4 check": run a conversion alone on a 96 GB Mac.
