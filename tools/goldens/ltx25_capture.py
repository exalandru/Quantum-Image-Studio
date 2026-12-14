#!/usr/bin/env python
"""Goldens for the LTX-2.5 distilled MLX Swift engine, dumped from the OFFICIAL Lightricks code.

Reference: https://github.com/Lightricks/LTX-2 @ c3a7efb18256cba2d76cc32f5b47811d7c9ad642 (build/ref/LTX-2, installed
editable into build/goldens-venv-ltx by tools/goldens/setup-venv.sh). Weights: $QIS_LTX25_REF (default $QUANTUM_DEV_DATA/QIS/weights/ltx25/LTX-2.5).

Output: plain `.npy` (float32 / int32) under $QIS_GOLDENS/ltx25/<group>/ (QIS_GOLDENS default $QUANTUM_DEV_DATA/QIS/goldens)/ + a producer-marked
`meta.json` per group (never deletes a folder it did not create). One subcommand per stage, resumable: a stage whose
`DONE` marker exists is skipped unless --force.

  tokens   tokenizer ids/mask (tokenizer comes from the text-encoder safetensors itself)
  text     Gemma-4 hidden states + feature extractor + connectors, fp32 and bf16 (own process, MPS/CPU)
  dit      fp32 DiT pieces at small shape: pre-processing, block k (0 and 47), output head, rope tables, timestep embedding
  vae      fp32 spatial upsampler, conv video decoder, audio VAE decoder + vocoder at small shapes
  e2e      the full official DistilledPipeline on CPU bf16 with hooks (small | real shape), noise dumped and fed in
  diffvae  fp32 CPU diffusion video decoder (DiffVAE file): COMBINED/EAGER_SDPA per-block dumps, realised decode noise,
           NA/RoPE unit goldens, CHUNKED_EAGER witness; run twice, byte-compared (group `diffvae/`)
  diffvae_tiled  official TILED DiffVAE decode (fed whole-clip noise, official 40 f / 160 px overlaps) + untiled at the same shape
           + tile schedules (`prepare_tile_schedule`) of four shapes (group `diffvae_tiled/`)

Inputs that are random (latents for the block/VAE goldens) come from a fixed numpy seed and are dumped too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


REF = Path(os.environ.get("QIS_LTX25_REF") or _dev_data("QIS/weights/ltx25/LTX-2.5"))
OUT = Path(os.environ.get("QIS_GOLDENS") or _dev_data("QIS/goldens")) / "ltx25"
# The marker written into every group's meta.json; the tool only touches folders carrying it, so the value stays the
# one the existing goldens were written with.
PRODUCER = "qfm-ltx25-capture"
PIN = "c3a7efb18256cba2d76cc32f5b47811d7c9ad642"

TRANSFORMER = REF / "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = REF / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE_DIFF = REF / "vae/ltx-2.5-video-vae-bf16.safetensors"
VIDEO_VAE_CONV = REF / "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
AUDIO_VAE = REF / "vae/ltx-2.5-audio-vae-bf16.safetensors"
SPATIAL_UP = REF / "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"

PROMPT = (
    "A close-up of a red fox walking through fresh snow at dawn, soft golden light, "
    "breath visible in the cold air, gentle footsteps crunching and distant birdsong."
)
SEED = 42


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------
def group_dir(name: str) -> Path:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    meta = d / "meta.json"
    if meta.exists():
        if json.loads(meta.read_text()).get("producer") != PRODUCER:
            raise SystemExit(f"refusing to write into {d}: meta.json is not ours")
    else:
        meta.write_text(json.dumps({"producer": PRODUCER, "reference_commit": PIN, "files": {}}, indent=1))
    return d


class Writer:
    """Writes .npy files (copying!) and records shape/dtype/sha256 in meta.json."""

    def __init__(self, name: str):
        self.dir = group_dir(name)
        self.meta = json.loads((self.dir / "meta.json").read_text())

    def save(self, key: str, t, dtype=np.float32) -> None:
        import torch

        if isinstance(t, torch.Tensor):
            a = t.detach().to("cpu", torch.float32 if dtype == np.float32 else t.dtype).contiguous().numpy()
            a = np.array(a, copy=True)  # recording hooks must copy (schedulers update in place)
        else:
            a = np.array(t, copy=True)
        if dtype is not None and a.dtype != dtype:
            a = a.astype(dtype)
        np.save(self.dir / f"{key}.npy", a)
        self.meta["files"][key] = {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest()[:16],
        }

    def note(self, **kw) -> None:
        self.meta.update(kw)

    def close(self) -> None:
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1, sort_keys=True))


def done_marker(name: str) -> Path:
    return OUT / name / "DONE"


def should_skip(name: str, force: bool) -> bool:
    if done_marker(name).exists() and not force:
        print(f"[skip] {name} (DONE marker present; --force to redo)")
        return True
    return False


def mark_done(name: str) -> None:
    done_marker(name).write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))


def read_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def force_cpu_attention() -> None:
    """On macOS the official AUTOMATIC attention picks MPS-SDPA, which refuses CPU tensors. The goldens run on CPU
    (the 22B model does not live on MPS), so select the plain PyTorch SDPA path exactly as on Linux."""
    import ltx_core.model.transformer.attention as att

    att._on_macos = lambda: False
    att.automatic_attention.cache_clear()
    att.automatic_masked_attention.cache_clear()


def install_exact_rope() -> None:
    """RoPE/timestep frequency tables are computed on the host in float64 (Swift does the same); the official
    `generate_freq_grid_pytorch` does fp32 torch ops. Nothing is patched: the DiT of LTX-2.5 uses
    `frequencies_precision` from its config; see PORT-NOTES for which grid generator the checkpoint selects."""


def make_paths():
    from ltx_pipelines.utils.model_paths import ModelPaths

    return ModelPaths.from_split(
        transformer_path=str(TRANSFORMER),
        text_encoder_path=str(TEXT_ENCODER),
        video_vae_path=str(VIDEO_VAE_CONV),
        audio_vae_path=str(AUDIO_VAE),
    )


# ----------------------------------------------------------------------------------------------------------------
# stage: tokens
# ----------------------------------------------------------------------------------------------------------------
def stage_tokens(args) -> None:
    if should_skip("tokens", args.force):
        return
    from ltx_core.text_encoders.gemma.encoders.base_encoder import build_gemma_tokenizer
    from ltx_core.text_encoders.gemma.gemma_assets import GemmaAssets

    assets = GemmaAssets.load(TEXT_ENCODER)
    tok = build_gemma_tokenizer(assets)
    w = Writer("tokens")
    prompts = {
        "fox": PROMPT,
        "short": "A cat.",
        "unicode": "Café au lait — “quoted” text, naïve façade, 日本語 and emoji 🎬.",
    }
    for k, p in prompts.items():
        pairs = tok.tokenize_with_weights(p)["gemma"]
        ids = np.array([int(t) for t, _ in pairs], dtype=np.int32)
        mask = np.array([int(m) for _, m in pairs], dtype=np.int32)
        w.save(f"{k}_ids", ids, dtype=np.int32)
        w.save(f"{k}_mask", mask, dtype=np.int32)
        print(k, "tokens:", int(mask.sum()), "first ids:", ids[-int(mask.sum()):][:8].tolist())
    w.note(prompts=prompts, tokenizer="embedded in text-encoder safetensors (tokenizer_json)")
    # the raw tokenizer.json bytes (so Swift tests do not depend on re-extracting them)
    import safetensors

    with safetensors.safe_open(str(TEXT_ENCODER), framework="np") as f:
        tj = f.get_tensor("tokenizer_json").tobytes()
        cfg = f.get_tensor("hf_asset__tokenizer_config.json").tobytes()
    (w.dir / "tokenizer.json").write_bytes(tj)
    (w.dir / "tokenizer_config.json").write_bytes(cfg)
    w.close()
    mark_done("tokens")


# ----------------------------------------------------------------------------------------------------------------
# stage: text (Gemma 4 + feature extractor + connectors)
# ----------------------------------------------------------------------------------------------------------------
def stage_text(args) -> None:
    import torch

    name = f"text_{args.dtype}"
    if should_skip(name, args.force):
        return
    from ltx_pipelines.utils.blocks import PromptEncoder

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    device = torch.device(args.device)
    paths = make_paths()
    pe = PromptEncoder(paths, dtype, device)
    w = Writer(name)
    t0 = time.time()
    te = pe._build_text_encoder()
    print(f"[text {args.dtype}] Gemma built in {time.time()-t0:.0f}s on {device}", flush=True)
    prompts = {"fox": PROMPT, "short": "A cat."}
    raws = {}
    with torch.inference_mode():
        for k, p in prompts.items():
            t0 = time.time()
            ((hs, mask),) = te.encode([p])
            raws[k] = (tuple(h.to("cpu") for h in hs), mask.to("cpu"))
            print(f"[text] {k}: encoded in {time.time()-t0:.0f}s ({len(hs)} states)", flush=True)
            for layer in (0, 1, 24, 47, 48):
                w.save(f"{k}_hidden_{layer}", hs[layer][0])
            w.save(f"{k}_mask", mask[0], dtype=np.int32)
    del te
    import gc

    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    emb = pe._build_embeddings_processor()
    emb.eval()
    fe = emb.feature_extractor
    with torch.inference_mode():
        for k, (hs, mask) in raws.items():
            vf, af = fe(hs, mask)
            w.save(f"{k}_feat_video", vf[0])
            w.save(f"{k}_feat_audio", af[0])
            out = emb.process_hidden_states(hs, mask)
            w.save(f"{k}_ctx_video", out.video_encoding[0])
            w.save(f"{k}_ctx_audio", out.audio_encoding[0])
            w.save(f"{k}_ctx_mask", out.attention_mask[0], dtype=np.int32)
    w.note(dtype=args.dtype, device=args.device, prompts=prompts)
    w.close()
    mark_done(name)


# ----------------------------------------------------------------------------------------------------------------
# stage: dit (fp32, real weights of blocks 0 and 47, small shape)
# ----------------------------------------------------------------------------------------------------------------
SMALL = dict(width=320, height=192, frames=33, fps=24.0)  # latent 5 x 6 x 10 -> 300 video tokens, 34 audio tokens


def small_states(torch, vlatent, alatent, device=None):
    """Official latent tools -> patchified states (positions included) for the small shape."""
    from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
    from ltx_core.tools import AudioLatentTools, VideoLatentTools
    device = device or torch.device("cpu")
    from ltx_core.types import AudioLatentShape, SpatioTemporalScaleFactors, VideoLatentShape

    vt = VideoLatentTools(
        VideoLatentPatchifier(patch_size=1),
        VideoLatentShape.from_torch_shape(vlatent.shape),
        SMALL["fps"],
        scale_factors=SpatioTemporalScaleFactors.default(),
    )
    at = AudioLatentTools(AudioPatchifier(patch_size=1), AudioLatentShape.from_torch_shape(alatent.shape))
    vs = vt.create_initial_state(device, vlatent.dtype, vlatent)
    as_ = at.create_initial_state(device, alatent.dtype, alatent)
    from dataclasses import replace

    vs = replace(vs, denoise_mask=vs.denoise_mask.compact(device))  # as create_noised_state does
    as_ = replace(as_, denoise_mask=as_.denoise_mask.compact(device))
    return vt, at, vs, as_


def build_small_dit(torch, blocks=(0, 47)):
    """Official LTXModel (AV, config of the shipped checkpoint) with only the given blocks, fp32, real weights."""
    import safetensors
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator

    hdr = read_header(TRANSFORMER)
    md = hdr["__metadata__"]
    meta = {"config": json.loads(md["config"])}
    meta["config"]["transformer"]["num_layers"] = len(blocks)
    with torch.device("meta"):
        model = LTXModelConfigurator.from_metadata(meta)
    sd = {}
    pre = "model.diffusion_model."
    remap = {b: i for i, b in enumerate(blocks)}
    with safetensors.safe_open(str(TRANSFORMER), framework="pt") as f:
        for k in f.keys():
            if not k.startswith(pre):
                continue
            kk = k[len(pre):]
            if kk.startswith(("video_embeddings_connector.", "audio_embeddings_connector.")):
                continue
            if kk.startswith("transformer_blocks."):
                bi = int(kk.split(".")[1])
                if bi not in remap:
                    continue
                kk = kk.replace(f"transformer_blocks.{bi}.", f"transformer_blocks.{remap[bi]}.", 1)
            sd[kk] = f.get_tensor(k).to(torch.float32)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    print("[dit] missing:", [m for m in missing][:10], "unexpected:", unexpected[:10], flush=True)
    assert not unexpected
    model = model.to(torch.float32).eval()
    return model


def stage_dit(args) -> None:
    import torch

    if should_skip("dit", args.force):
        return
    from ltx_core.model.transformer.rope import generate_freq_grid_np
    from ltx_pipelines.utils.helpers import modality_from_latent_state

    torch.manual_seed(0)
    model = build_small_dit(torch)
    w = Writer("dit")
    rng = np.random.default_rng(1234)
    vlat = torch.from_numpy(rng.standard_normal((1, 128, 5, 6, 10)).astype(np.float32))
    alat = torch.from_numpy(rng.standard_normal((1, 8, 34, 16)).astype(np.float32))
    ctx_dir = OUT / "text_fp32"
    ctx_v = torch.from_numpy(np.load(ctx_dir / "fox_ctx_video.npy"))[None]
    ctx_a = torch.from_numpy(np.load(ctx_dir / "fox_ctx_audio.npy"))[None]
    w.save("in_video_latent", vlat)
    w.save("in_audio_latent", alat)
    w.save("in_ctx_video", ctx_v[0])
    w.save("in_ctx_audio", ctx_a[0])
    _vt, _at, vs, as_ = small_states(torch, vlat, alat)
    for sigma_v in (0.725, 1.0):
        tag = f"s{int(round(sigma_v*1000))}"
        sigma = torch.tensor([sigma_v], dtype=torch.float32)
        vmod = modality_from_latent_state(vs, ctx_v, sigma)
        amod = modality_from_latent_state(as_, ctx_a, sigma)
        with torch.inference_mode():
            va = model.video_args_preprocessor.prepare(vmod, amod)
            aa = model.audio_args_preprocessor.prepare(amod, vmod)
            if tag == "s725":
                w.save("video_positions", vmod.positions)
                w.save("audio_positions", amod.positions)
                w.save("video_tokens_in", vmod.latent[0])
                w.save("audio_tokens_in", amod.latent[0])
            w.save(f"{tag}_v_x0", va.x[0])  # after patchify_proj
            w.save(f"{tag}_a_x0", aa.x[0])
            w.save(f"{tag}_v_modulation", va.timestep_embedding.modulation[0])  # (K, 9*4096)
            w.save(f"{tag}_v_embedded_ts", va.timestep_embedding.embedding[0])
            w.save(f"{tag}_a_modulation", aa.timestep_embedding.modulation[0])
            w.save(f"{tag}_a_embedded_ts", aa.timestep_embedding.embedding[0])
            w.save(f"{tag}_v_prompt_ts", va.prompt_timestep[0])
            w.save(f"{tag}_a_prompt_ts", aa.prompt_timestep[0])
            w.save(f"{tag}_v_cross_ss_ts", va.cross_scale_shift_timestep[0])
            w.save(f"{tag}_v_cross_gate_ts", va.cross_gate_timestep[0])
            w.save(f"{tag}_a_cross_ss_ts", aa.cross_scale_shift_timestep[0])
            w.save(f"{tag}_a_cross_gate_ts", aa.cross_gate_timestep[0])
            if tag == "s725":
                for nm, args_ in (("v", va), ("a", aa)):
                    w.save(f"{nm}_pe_cos", args_.positional_embeddings[0])
                    w.save(f"{nm}_pe_sin", args_.positional_embeddings[1])
                    w.save(f"{nm}_cross_pe_cos", args_.cross_positional_embeddings[0])
                    w.save(f"{nm}_cross_pe_sin", args_.cross_positional_embeddings[1])
                tproj = model.adaln_single.emb.time_proj(torch.tensor([725.0]))
                w.save("timestep_sinusoid_725", tproj[0])
                for dim, n in ((4096, 3), (2048, 1)):
                    w.save(f"freq_grid_{dim}_{n}", generate_freq_grid_np(10000.0, n, dim))
                w.save("freq_grid_conn_4096_1", generate_freq_grid_np(10000.0, 1, 4096))
                import math

                # torch's fp32 exp is not correctly rounded: the Swift engine pins this table as bit patterns
                # (src/engine/Sources/QISEngine/LTX25/DiT/TimestepFrequencyTable.swift, generated from this array)
                w.save("timestep_freq_table", torch.exp((-math.log(10000) * torch.arange(0, 128, dtype=torch.float32)) / 128))
            video, audio = va, aa
            from dataclasses import replace

            from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType

            pert = BatchedPerturbationConfig.empty(1, len(model.transformer_blocks), torch.device("cpu"), torch.float32)
            for bi, block in enumerate(model.transformer_blocks):
                video = model.block_input_processor(
                    video, pert, bi, self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN,
                    cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN)
                audio = model.block_input_processor(
                    audio, pert, bi, self_attn_type=PerturbationType.SKIP_AUDIO_SELF_ATTN,
                    cross_attn_type=PerturbationType.SKIP_V2A_CROSS_ATTN)
                w.save(f"{tag}_blk{bi}_v_in", video.x[0])
                w.save(f"{tag}_blk{bi}_a_in", audio.x[0])
                video, audio = block(video=video, audio=audio)
                w.save(f"{tag}_blk{bi}_v_out", video.x[0])
                w.save(f"{tag}_blk{bi}_a_out", audio.x[0])
            vx = model._process_output(model.scale_shift_table, model.norm_out, model.proj_out, video.x, video.timestep_embedding)
            ax = model._process_output(
                model.audio_scale_shift_table, model.audio_norm_out, model.audio_proj_out, audio.x, audio.timestep_embedding
            )
            w.save(f"{tag}_v_velocity", vx[0])
            w.save(f"{tag}_a_velocity", ax[0])
        print(f"[dit] sigma {sigma_v} done", flush=True)
    w.note(shape=SMALL, blocks=[0, 47], note="model = official LTXModel with only blocks 0 and 47 (renamed 0,1), fp32; "
           "block1 input is block0's output (parity unit, not the real 47 input)", sigmas=[0.725, 1.0])
    w.close()
    mark_done("dit")


# ----------------------------------------------------------------------------------------------------------------
# stage: ditbf16 (the reference's OWN bf16 distance from its fp32 result, same blocks / inputs as `dit`)
# ----------------------------------------------------------------------------------------------------------------
def stage_ditbf16(args) -> None:
    import torch

    if should_skip("ditbf16", args.force):
        return
    from dataclasses import replace

    from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType
    from ltx_pipelines.utils.helpers import modality_from_latent_state

    model = build_small_dit(torch).to(torch.bfloat16)
    w = Writer("ditbf16")
    d = OUT / "dit"
    vlat = torch.from_numpy(np.load(d / "in_video_latent.npy")).to(torch.bfloat16)
    alat = torch.from_numpy(np.load(d / "in_audio_latent.npy")).to(torch.bfloat16)
    ctx_v = torch.from_numpy(np.load(d / "in_ctx_video.npy")).to(torch.bfloat16)[None]
    ctx_a = torch.from_numpy(np.load(d / "in_ctx_audio.npy")).to(torch.bfloat16)[None]
    _vt, _at, vs, as_ = small_states(torch, vlat, alat)
    sigma = torch.tensor([0.725], dtype=torch.float32)
    vmod = modality_from_latent_state(vs, ctx_v, sigma)
    amod = modality_from_latent_state(as_, ctx_a, sigma)
    pert = BatchedPerturbationConfig.empty(1, len(model.transformer_blocks), torch.device("cpu"), torch.bfloat16)
    with torch.inference_mode():
        video = model.video_args_preprocessor.prepare(vmod, amod)
        audio = model.audio_args_preprocessor.prepare(amod, vmod)
        for bi, block in enumerate(model.transformer_blocks):
            video = model.block_input_processor(video, pert, bi, self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN, cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN)
            audio = model.block_input_processor(audio, pert, bi, self_attn_type=PerturbationType.SKIP_AUDIO_SELF_ATTN, cross_attn_type=PerturbationType.SKIP_V2A_CROSS_ATTN)
            # feed the fp32 golden INPUT of this block (cast to bf16) so only this block's rounding is measured
            vin = torch.from_numpy(np.load(d / f"s725_blk{bi}_v_in.npy")).to(torch.bfloat16)[None]
            ain = torch.from_numpy(np.load(d / f"s725_blk{bi}_a_in.npy")).to(torch.bfloat16)[None]
            video, audio = block(video=replace(video, x=vin), audio=replace(audio, x=ain))
            w.save(f"blk{bi}_v_out", video.x[0])
            w.save(f"blk{bi}_a_out", audio.x[0])
    w.note(note="reference bf16 CPU block outputs from fp32 golden block inputs (cast to bf16), sigma 0.725")
    w.close()
    mark_done("ditbf16")


# ----------------------------------------------------------------------------------------------------------------
# stage: vae (fp32: spatial upsampler, conv video decoder, audio VAE decoder + vocoder)
# ----------------------------------------------------------------------------------------------------------------
def stage_vae(args) -> None:
    import torch

    if should_skip("vae", args.force):
        return
    from ltx_core.model.audio_vae import (
        AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,
        VOCODER_COMFY_KEYS_FILTER,
        AudioDecoderConfigurator,
        VocoderConfigurator,
    )
    from ltx_core.loader.registry import ModelRegistry
    from ltx_core.loader.simple_builder import SimpleBuilder
    from ltx_pipelines.utils.blocks import VideoDecoder, VideoUpsampler

    dev = torch.device("cpu")
    f32 = torch.float32
    w = Writer("vae")
    rng = np.random.default_rng(99)
    # --- spatial upsampler (x2) ---
    lat = torch.from_numpy(rng.standard_normal((1, 128, 3, 6, 10)).astype(np.float32))
    up = VideoUpsampler(str(VIDEO_VAE_CONV), str(SPATIAL_UP), f32, dev)
    with torch.inference_mode():
        out = up(lat)
    w.save("up_in", lat)
    w.save("up_out", out)
    print("[vae] upsampler", tuple(lat.shape), "->", tuple(out.shape), flush=True)
    # --- conv video decoder ---
    dec = VideoDecoder(str(VIDEO_VAE_CONV), f32, dev, memory_efficient=False)
    lat2 = torch.from_numpy(rng.standard_normal((1, 128, 3, 6, 10)).astype(np.float32))
    with torch.inference_mode():
        frames = list(dec(lat2, tiling_config=None))
    video = torch.cat(frames, dim=0)
    w.save("vdec_in", lat2)
    w.save("vdec_out", video)  # (F, H, W, 3) in [0, 1]
    print("[vae] conv decoder", tuple(lat2.shape), "->", tuple(video.shape), float(video.min()), float(video.max()), flush=True)
    # temporal split witness: 2 chunks of the same latent decoded through the official tiling (for the chunked Swift decoder)
    # --- audio VAE decoder + vocoder ---
    reg = ModelRegistry()
    adec = SimpleBuilder(AudioDecoderConfigurator, (Path(AUDIO_VAE),), (AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,), registry=reg)
    voc = SimpleBuilder(VocoderConfigurator, (Path(AUDIO_VAE),), (VOCODER_COMFY_KEYS_FILTER,), registry=reg)
    adec = adec.build(device=dev, dtype=f32).eval()
    voc = voc.build(device=dev, dtype=f32).eval()
    alat = torch.from_numpy(rng.standard_normal((1, 8, 34, 16)).astype(np.float32))
    with torch.inference_mode():
        mel = adec(alat)
        wave = voc(mel)
    w.save("adec_in", alat)
    w.save("adec_mel", mel)
    w.save("voc_wave", wave)
    print("[vae] audio mel", tuple(mel.shape), "wave", tuple(wave.shape), "sr", voc.output_sampling_rate, flush=True)
    w.note(note="fp32 CPU references; decoder with memory_efficient=False (channels-last is numerically a layout change)")
    w.close()
    mark_done("vae")


# ----------------------------------------------------------------------------------------------------------------
# stage: e2e (official DistilledPipeline, CPU bf16, hooks; text embeddings fed from text_bf16/)
# ----------------------------------------------------------------------------------------------------------------
E2E_SHAPES = {
    "small": dict(width=384, height=256, frames=33),  # stage 1: 192x128 -> latent 6x4x5 ; stage 2: 384x256 -> 12x8x5
    "real": dict(width=768, height=512, frames=121),  # stage 1: 384x256 -> 12x8x16 ; stage 2: 24x16x16
}


def stage_e2e(args) -> None:
    import torch

    name = f"e2e_{args.shape}"
    if should_skip(name, args.force):
        return
    import ltx_pipelines.distilled as dist
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.model.transformer import X0Model
    from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessorOutput
    from ltx_pipelines.utils import samplers as samp

    shape = E2E_SHAPES[args.shape]
    w = Writer(name)
    tdir = OUT / "text_bf16"
    ctx_v = torch.from_numpy(np.load(tdir / "fox_ctx_video.npy")).to(torch.bfloat16)[None]
    ctx_a = torch.from_numpy(np.load(tdir / "fox_ctx_audio.npy")).to(torch.bfloat16)[None]
    ctx_m = torch.from_numpy(np.load(tdir / "fox_ctx_mask.npy"))[None]

    paths = make_paths()
    pipe = dist.DistilledPipeline(
        model_paths=paths, spatial_upsampler_path=str(SPATIAL_UP), loras=[], device=torch.device("cpu")
    )

    class FedPrompt:
        def __call__(self, prompts, **_kw):
            return [EmbeddingsProcessorOutput(ctx_v, ctx_a, ctx_m)]

    pipe.prompt_encoder = FedPrompt()

    state = {"noise": 0, "fwd": 0, "anc": 0, "up": 0}

    # 1. initial noise (stage 1 video/audio, stage 2 video/audio), in call order
    orig_sample = GaussianNoiser._sample_noise

    def rec_sample(self, latent_state):
        n = orig_sample(self, latent_state)
        w.save(f"init_noise_{state['noise']}", n[0])
        state["noise"] += 1
        return n

    GaussianNoiser._sample_noise = rec_sample

    # 2. ancestral per-step noise: the loop's noise function, recorded and fed back unchanged
    orig_loop = dist.euler_ancestral_denoising_loop

    def rec_loop(sigmas, video_state, audio_state, transformer, denoiser, v_context=None, a_context=None, **kw):
        stage = state["anc"]
        state["anc"] += 1
        w.save(f"stage{stage+1}_sigmas", sigmas)
        counter = {"i": 0}

        def noise_fn(x, generator):
            # the loop draws video first, then audio, at every non-terminal step
            n = samp._get_plain_noise(x, generator)
            c = counter["i"]
            w.save(f"stage{stage+1}_anc_noise_{c // 2}_{'v' if c % 2 == 0 else 'a'}", n[0])
            counter["i"] += 1
            return n

        kw = dict(kw)
        kw["new_noise_fn"] = noise_fn
        return orig_loop(sigmas, video_state, audio_state, transformer, denoiser, v_context, a_context, **kw)

    dist.euler_ancestral_denoising_loop = rec_loop

    # 3. every transformer call: input latents + sigma, denoised outputs
    orig_fwd = X0Model.forward

    def rec_fwd(self, video, audio, perturbations):
        i = state["fwd"]
        state["fwd"] += 1
        stage = 1 if i < 8 else 2
        step = i if i < 8 else i - 8
        t0 = time.time()
        dv, da = orig_fwd(self, video, audio, perturbations)
        print(f"[e2e] transformer call {i} (stage {stage} step {step}) {time.time()-t0:.0f}s tokens v={video.latent.shape[1]} a={audio.latent.shape[1]}", flush=True)
        key = f"s{stage}_t{step}"
        w.save(f"{key}_sigma", video.sigma)
        w.save(f"{key}_video_in", video.latent[0])
        w.save(f"{key}_audio_in", audio.latent[0])
        w.save(f"{key}_video_x0", dv[0])
        w.save(f"{key}_audio_x0", da[0])
        if i == 0:
            w.save("video_positions", video.positions)
            w.save("audio_positions", audio.positions)
        return dv, da

    X0Model.forward = rec_fwd

    # 4. upsampler, decoders
    orig_up = pipe.upsampler.__call__.__func__

    def rec_up(self, latent):
        out = orig_up(self, latent)
        w.save("upsampler_in", latent[0])
        w.save("upsampler_out", out[0])
        return out

    type(pipe.upsampler).__call__ = rec_up

    orig_vd = type(pipe.video_decoder).__call__

    def rec_vd(self, latent, *a, **kw):
        w.save("vdec_in", latent[0])
        chunks = list(orig_vd(self, latent, *a, **kw))
        vid = torch.cat(chunks, dim=0)
        w.save("vdec_frames_u8", (vid.float().clamp(0, 1) * 255).round().to(torch.uint8), dtype=np.uint8)
        print("[e2e] decoded video", tuple(vid.shape), "chunks", len(chunks), flush=True)
        return iter(chunks)

    type(pipe.video_decoder).__call__ = rec_vd

    orig_ad = type(pipe.audio_decoder).__call__

    def rec_ad(self, latent):
        w.save("adec_in", latent[0])
        au = orig_ad(self, latent)
        w.save("adec_wave", au.waveform)
        w.note(audio_sampling_rate=int(au.sampling_rate))
        return au

    type(pipe.audio_decoder).__call__ = rec_ad

    t0 = time.time()
    with torch.inference_mode():
        out = pipe(
            prompt=PROMPT, seed=SEED, height=shape["height"], width=shape["width"], frame_rate=24.0,
            images=[], num_frames=shape["frames"],
        )
        # `out` streams lazily: drain it
        vid, aud = out.video, out.audio
        n = 0
        for _ in vid:
            n += 1
    print(f"[e2e] total {time.time()-t0:.0f}s, video chunks drained {n}", flush=True)
    w.note(shape=shape, seed=SEED, prompt=PROMPT, dtype="bf16", device="cpu", video_vae="conv", fps=24.0,
           ancestral_offsets={"stage1": 10000, "stage2": 20000})
    w.close()
    mark_done(name)


# ----------------------------------------------------------------------------------------------------------------
# stage: venc (fp32 video VAE ENCODER) + image preprocessing goldens
# ----------------------------------------------------------------------------------------------------------------
def make_test_image(h: int, w: int, seed: int):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    r = 127 + 120 * np.sin(xx / 17.0 + seed)
    g = 127 + 120 * np.cos(yy / 11.0)
    b = (xx * 255 / w + yy * 255 / h) / 2
    img = np.stack([r, g, b], -1).astype(np.float32)
    img[h // 4 : h // 2, w // 3 : w // 2] = [240, 30, 30]
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).round().astype(np.uint8)


def build_encoder(torch, dtype):
    from ltx_pipelines.utils.blocks.image_conditioner import ImageConditioner

    ic = ImageConditioner(str(VIDEO_VAE_CONV), dtype, torch.device("cpu"))
    return ic, ic._build_encoder()


def stage_venc(args) -> None:
    import torch
    from PIL import Image

    if should_skip("venc", args.force):
        return
    from ltx_pipelines.utils.media_io.decode import SdrStill

    f32 = torch.float32
    w = Writer("venc")
    _ic, enc = build_encoder(torch, f32)
    rng = np.random.default_rng(321)
    x17 = torch.from_numpy(rng.uniform(-1, 1, (1, 3, 17, 128, 192)).astype(np.float32))
    with torch.inference_mode():
        y17 = enc(x17)
    w.save("in_17", x17)
    w.save("out_17", y17)
    print("[venc] 17 frames", tuple(x17.shape), "->", tuple(y17.shape), flush=True)
    # image preprocessing goldens (PNG written next to them), one frame encode
    img1 = make_test_image(250, 330, 1)
    img2 = make_test_image(300, 200, 2)
    Image.fromarray(img1).save(w.dir / "first.png")
    Image.fromarray(img2).save(w.dir / "last.png")
    for nm, img in (("first", img1), ("last", img2)):
        for (h, ww) in ((128, 192), (256, 384)):
            t = SdrStill(img).tensor(h, ww, f32, torch.device("cpu"))
            w.save(f"img_{nm}_{h}x{ww}", t)
            if (h, ww) == (128, 192):
                with torch.inference_mode():
                    w.save(f"enc_{nm}_{h}x{ww}", enc(t))
    w.note(note="fp32 CPU official VideoEncoder (conv VAE file); images are synthetic PNGs, crf=0 (no re-compression)",
           in_shape=[1, 3, 17, 128, 192])
    w.close()
    mark_done("venc")


# ----------------------------------------------------------------------------------------------------------------
# stage: cond (first/last frame conditioning: state, mask, timesteps, first transformer call; fp32, small shape)
# ----------------------------------------------------------------------------------------------------------------
def stage_cond(args) -> None:
    import torch

    if should_skip("cond", args.force):
        return
    from dataclasses import replace

    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.components.patchifiers import VideoLatentPatchifier
    from ltx_core.guidance.perturbations import BatchedPerturbationConfig, PerturbationType
    from ltx_core.tools import VideoLatentTools
    from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape
    from ltx_core.utils import to_denoised
    from ltx_pipelines.utils.helpers import (
        create_noised_state,
        image_conditionings,
        modality_from_latent_state,
        post_process_latent,
    )
    from ltx_pipelines.utils.types import ImageConditioningInput

    f32 = torch.float32
    cpu = torch.device("cpu")
    venc = OUT / "venc"
    if not (venc / "DONE").exists():
        raise SystemExit("run `venc` first")
    first_png, last_png = str(venc / "first.png"), str(venc / "last.png")
    w = Writer("cond")
    ic, enc = build_encoder(torch, f32)
    frames = 33
    model = build_small_dit(torch)
    d = OUT / "dit"
    ctx_v = torch.from_numpy(np.load(d / "in_ctx_video.npy")).to(f32)[None]
    ctx_a = torch.from_numpy(np.load(d / "in_ctx_audio.npy")).to(f32)[None]
    alat = torch.from_numpy(np.load(d / "in_audio_latent.npy"))
    dummy_v = torch.zeros(1, 128, 5, 6, 10)
    _vt, _at, _vs, as_ = small_states(torch, dummy_v, alat)

    def tools_for(h, ww):
        shape = VideoLatentShape(1, 128, (frames - 1) // 8 + 1, h, ww)
        return VideoLatentTools(VideoLatentPatchifier(patch_size=1), shape, 24.0, scale_factors=SpatioTemporalScaleFactors.default())

    for crf in (0, 18):
        imgs = [
            ImageConditioningInput.at(first_png, 0, 1.0, crf=crf),
            ImageConditioningInput.at(last_png, frames - 1, 1.0, crf=crf),
        ]
        loaded = ic.load_conditionings(imgs)
        with torch.inference_mode():
            items = image_conditionings(loaded, 128, 192, enc, f32, cpu)
        # items[0] = VideoConditionByLatentIndex (latent), items[1] = VideoConditionByKeyframeIndex (keyframes)
        w.save(f"crf{crf}_first_latent", items[0].latent)
        w.save(f"crf{crf}_last_latent", items[1].keyframes)
        if crf != 0:
            continue
        # ---- stage 1 state at 4 x 6 latent (128 x 192 px)
        tools = tools_for(4, 6)
        gen = torch.Generator().manual_seed(7)
        noiser = GaussianNoiser(gen)
        orig = GaussianNoiser._sample_noise

        def rec(self, st):
            n = orig(self, st)
            w.save("s1_noise", n[0])
            return n

        GaussianNoiser._sample_noise = rec
        try:
            st = create_noised_state(tools, items, noiser, f32, cpu, noise_scale=1.0, initial_latent=None)
        finally:
            GaussianNoiser._sample_noise = orig
        w.save("s1_latent", st.latent[0])
        w.save("s1_clean", st.clean_latent[0])
        w.save("s1_mask", st.denoise_mask.tensor[0])
        w.save("s1_mask_values", st.denoise_mask.values)
        w.save("s1_positions", st.positions)
        w.save("s1_keyframes_mask", st.keyframes_mask[0])
        w.note(s1_attention_mask_is_none=st.attention_mask is None)
        sigma = torch.tensor([1.0], dtype=f32)
        vmod = modality_from_latent_state(st, ctx_v, sigma)
        amod = modality_from_latent_state(as_, ctx_a, sigma)
        pt = vmod.timesteps.per_token()
        w.save("s1_timesteps_per_token", pt[0])
        pert = BatchedPerturbationConfig.empty(1, len(model.transformer_blocks), cpu, f32)
        with torch.inference_mode():
            video = model.video_args_preprocessor.prepare(vmod, amod)
            audio = model.audio_args_preprocessor.prepare(amod, vmod)
            w.save("s1_v_x0_patch", video.x[0])
            w.save("s1_v_modulation", video.timestep_embedding.modulation[0])
            w.save("s1_v_pe_cos", video.positional_embeddings[0])
            w.save("s1_v_pe_sin", video.positional_embeddings[1])
            for bi, block in enumerate(model.transformer_blocks):
                video = model.block_input_processor(video, pert, bi, self_attn_type=PerturbationType.SKIP_VIDEO_SELF_ATTN, cross_attn_type=PerturbationType.SKIP_A2V_CROSS_ATTN)
                audio = model.block_input_processor(audio, pert, bi, self_attn_type=PerturbationType.SKIP_AUDIO_SELF_ATTN, cross_attn_type=PerturbationType.SKIP_V2A_CROSS_ATTN)
                video, audio = block(video=video, audio=audio)
                w.save(f"s1_blk{bi}_v_out", video.x[0])
            vx = model._process_output(model.scale_shift_table, model.norm_out, model.proj_out, video.x, video.timestep_embedding)
            ax = model._process_output(model.audio_scale_shift_table, model.audio_norm_out, model.audio_proj_out, audio.x, audio.timestep_embedding)
            w.save("s1_v_velocity", vx[0])
            w.save("s1_a_velocity", ax[0])
            x0 = to_denoised(vmod.latent, vx, vmod.timesteps.per_token())
            w.save("s1_v_x0", x0[0])
            w.save("s1_v_post", post_process_latent(x0, st.denoise_mask.tensor, st.clean_latent)[0])
        # ---- stage 2 state at 8 x 12 latent (256 x 384 px) from a fed 'upsampled' latent
        with torch.inference_mode():
            items2 = image_conditionings(loaded, 256, 384, enc, f32, cpu)
        tools2 = tools_for(8, 12)
        up = torch.from_numpy(np.random.default_rng(5).standard_normal(tools2.target_shape.to_torch_shape()).astype(np.float32))
        w.save("s2_up_latent", up)
        w.save("s2_first_latent", items2[0].latent)
        w.save("s2_last_latent", items2[1].keyframes)
        gen2 = torch.Generator().manual_seed(8)
        GaussianNoiser._sample_noise = lambda self, st_: (lambda n: (w.save("s2_noise", n[0]), n)[1])(orig(self, st_))
        try:
            st2 = create_noised_state(tools2, items2, GaussianNoiser(gen2), f32, cpu, noise_scale=0.909375, initial_latent=up)
        finally:
            GaussianNoiser._sample_noise = orig
        w.save("s2_latent", st2.latent[0])
        w.save("s2_clean", st2.clean_latent[0])
        w.save("s2_mask", st2.denoise_mask.tensor[0])
        w.save("s2_positions", st2.positions)
        print("[cond] states done", tuple(st.latent.shape), tuple(st2.latent.shape), flush=True)
    w.note(note="stage-1 4x6 latent (128x192 px), 33 frames; first = ImageReplace(0), last = ImageGuide(32), strength 1; crf 0 and 18 latents dumped, states from crf 0",
           frames=frames, seed_s1=7, seed_s2=8)
    w.close()
    mark_done("cond")



# ----------------------------------------------------------------------------------------------------------------
# stage: diffvae (fp32 CPU diffusion video decoder; per-block parity goldens, fed noise)
# ----------------------------------------------------------------------------------------------------------------
DIFFVAE_LATENT = (1, 128, 4, 8, 8)
DIFFVAE_SEED = 2025
DIFFVAE_NOISE_SEED = 7
RSS_LIMIT_BYTES = 16 * 1024**3


def start_rss_watchdog(limit: int = RSS_LIMIT_BYTES, period: float = 1.0) -> dict:
    """Self-stopping RAM watchdog on this process' RSS (macOS/Linux `ps`); records the peak seen."""
    import subprocess
    import threading

    state = {"peak": 0, "stop": False}
    pid = os.getpid()

    def loop():
        while not state["stop"]:
            try:
                rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).split()[0]) * 1024
            except Exception:
                rss = 0
            state["peak"] = max(state["peak"], rss)
            if rss > limit:
                print(f"[watchdog] RSS {rss/2**30:.1f} GiB > {limit/2**30:.0f} GiB: aborting", flush=True)
                os._exit(97)
            time.sleep(period)

    threading.Thread(target=loop, daemon=True).start()
    return state


def _none(*_a):
    return None


def _np32(t) -> np.ndarray:
    import torch

    return np.array(t.detach().to("cpu", torch.float32).contiguous().numpy(), copy=True)


def build_diffvae_decoder(torch, combined: bool = True):
    """Official DiffusionVideoDecoder built from the DiffVAE file, fp32 CPU, installed as COMBINED + EAGER_SDPA."""
    from ltx_core.loader.registry import ModelRegistry
    from ltx_core.loader.simple_builder import SimpleBuilder
    from ltx_core.model.video_vae import VideoDecoderConfigurator, video_decoder_sd_ops_for_checkpoint
    from ltx_core.model.video_vae.transformer import DiffVAEBlockKind, DiffVAEConfig, NAttentionKind, apply_diffvae_config

    sd_ops = video_decoder_sd_ops_for_checkpoint(str(VIDEO_VAE_DIFF), diffusion_vae=True)
    dec = SimpleBuilder(
        VideoDecoderConfigurator, (VIDEO_VAE_DIFF,), sd_ops, registry=ModelRegistry()
    ).build(device=torch.device("cpu"), dtype=torch.float32).eval()
    cfg = DiffVAEConfig(
        block=DiffVAEBlockKind.COMBINED, w_chunks=1, natten_backend=None, attention=NAttentionKind.EAGER_SDPA,
        compile_blocks=False, compile_det_stages=False,
    )
    apply_diffvae_config(dec, cfg)
    return dec


def diffvae_capture_run(torch, dec, z, noise_seed: int) -> dict:
    """One COMBINED decode with every tap recorded. Returns name -> float32 ndarray (new copies)."""
    import ltx_core.model.video_vae.diffusion_video_decoder as dvd_mod
    import ltx_core.model.video_vae.transformer.combined.block as cblock

    rec: dict[str, np.ndarray] = {}
    handles = []
    undo = []

    def put(name, t):
        assert name not in rec, f"duplicate tap {name}"
        rec[name] = _np32(t)

    # input latent (un-normalised, channels-last at conv_in) and conv_in
    put("in_latent", z)
    with torch.inference_mode():
        put("z_unnorm", dec.per_channel_statistics.un_normalize(z))
    handles.append(dec.conv_in.register_forward_hook(lambda m, i, o: _none(put("conv_in_in", i[0]), put("conv_in_out", o))))

    # deterministic stages: first + last block (norm1 / attn / norm2 / out), q,k,v+out of the first block's NA
    def tap_block(si, bj, blk, first):
        tag = f"s{si}_b{bj}"
        handles.append(blk.register_forward_hook(lambda m, i, o, tag=tag: _none(put(f"{tag}_in", i[0]), put(f"{tag}_out", o))))
        handles.append(blk.norm1.register_forward_hook(lambda m, i, o, tag=tag: put(f"{tag}_norm1", o)))
        handles.append(blk.attn.register_forward_hook(lambda m, i, o, tag=tag: put(f"{tag}_attn_out", o)))
        handles.append(blk.norm2.register_forward_hook(lambda m, i, o, tag=tag: put(f"{tag}_norm2", o)))
        if first:
            orig = blk.attn.attention_function

            def wrapped(attn, q, k, v, orig=orig, tag=tag):
                out = orig(attn, q, k, v)
                put(f"{tag}_na_q", q)
                put(f"{tag}_na_k", k)
                put(f"{tag}_na_v", v)
                put(f"{tag}_na_out", out)
                return out

            blk.attn.attention_function = wrapped
            undo.append(lambda blk=blk, orig=orig: setattr(blk.attn, "attention_function", orig))

    for si, stage in enumerate(dec.det_stages):
        n = len(stage)
        tap_block(si, 0, stage[0], True)
        if n > 1:
            tap_block(si, n - 1, stage[n - 1], False)
    for ui, up in enumerate(dec.upsamples):
        handles.append(up.register_forward_hook(lambda m, i, o, ui=ui: _none(put(f"up{ui}_in", i[0]), put(f"up{ui}_out", o))))

    # stage 4 wrapper: input feature and the context after the ghost crop
    orig_fs4 = dec.forward_stage_4

    def fs4(x, *a, **kw):
        out = orig_fs4(x, *a, **kw)
        put("stage4_in", x)
        put("context", out)
        return out

    dec.forward_stage_4 = fs4
    undo.append(lambda: setattr(dec, "forward_stage_4", orig_fs4))

    # stage 5
    handles.append(dec.conv_in_x_t.register_forward_hook(lambda m, i, o: _none(put("conv_in_x_t_in", i[0]), put("conv_in_x_t_out", o))))
    handles.append(dec.t_embedder.register_forward_hook(lambda m, i, o: _none(put("t_in", i[0]), put("t_emb", o))))

    def adaln_hook(m, i, o):
        put("adaln_t_emb_in", i[0])
        for ci, c in enumerate(o):
            put(f"adaln_chunk{ci}", c)

    handles.append(dec.shared_adaln.register_forward_hook(adaln_hook))
    nblk = len(dec.diff_blocks)
    for bi in (0, nblk - 1):
        rec[f"diff_b{bi}_scale_shift_table"] = _np32(dec.diff_blocks[bi].scale_shift_table)
    counters = {"inject": 0, "attn": 0, "mlp": 0}
    keep = (0, nblk - 1)
    o_inj, o_attn, o_mlp = cblock.inject_context, cblock.residual_attn, cblock.residual_mlp

    def w_inj(cx, *a, **kw):
        i = counters["inject"]; counters["inject"] += 1
        out = o_inj(cx, *a, **kw)
        if i in keep:
            put(f"diff_b{i}_in", cx[..., dec.context_channels:])
            put(f"diff_b{i}_after_inject", out)
        return out

    def w_attn(x, attn, *a, **kw):
        i = counters["attn"]; counters["attn"] += 1
        if i == 0:
            orig = attn.attention_function

            def wrapped(at, q, k, v):
                out = orig(at, q, k, v)
                put("diff_b0_na_q", q); put("diff_b0_na_k", k); put("diff_b0_na_v", v); put("diff_b0_na_out", out)
                return out

            attn.attention_function = wrapped
            try:
                out = o_attn(x, attn, *a, **kw)
            finally:
                attn.attention_function = orig
        else:
            out = o_attn(x, attn, *a, **kw)
        if i in keep:
            put(f"diff_b{i}_after_attn", out)
        return out

    def w_mlp(x, *a, **kw):
        i = counters["mlp"]; counters["mlp"] += 1
        out = o_mlp(x, *a, **kw)
        if i in keep:
            put(f"diff_b{i}_after_mlp", out)
        return out

    cblock.inject_context, cblock.residual_attn, cblock.residual_mlp = w_inj, w_attn, w_mlp
    undo.append(lambda: (setattr(cblock, "inject_context", o_inj), setattr(cblock, "residual_attn", o_attn), setattr(cblock, "residual_mlp", o_mlp)))

    conv_out_parts: list = []
    handles.append(dec.conv_out.register_forward_hook(lambda m, i, o: conv_out_parts.append(_np32(o))))
    o_pix = dec._pixels_from_stage5

    def w_pix(x):
        put("stage5_final_x", x)
        put("norm_out", dec.norm_out(x))
        out = o_pix(x)
        put("x0_unpatchified", out)
        return out

    dec._pixels_from_stage5 = w_pix
    undo.append(lambda: delattr(dec, "_pixels_from_stage5"))

    # realised decode noise: hook torch.randn (the decoder draws x_t per tile through the passed generator)
    o_randn = torch.randn
    noise_calls: list = []

    def w_randn(*a, **kw):
        out = o_randn(*a, **kw)
        noise_calls.append(_np32(out))
        return out

    torch.randn = w_randn
    undo.append(lambda: setattr(torch, "randn", o_randn))

    try:
        gen = torch.Generator().manual_seed(noise_seed)
        with torch.inference_mode():
            frames = list(dec.decode_video(z, tiling_config=None, generator=gen))
    finally:
        for h in handles:
            h.remove()
        for u in undo:
            u()
    assert len(noise_calls) == 1, f"expected exactly one randn draw, got {len(noise_calls)}"
    rec["decode_noise"] = noise_calls[0]
    assert counters == {"inject": nblk, "attn": nblk, "mlp": nblk}, counters
    assert conv_out_parts
    rec["conv_out"] = np.concatenate(conv_out_parts, axis=1)
    rec["out_fhwc"] = np.concatenate([_np32(f) for f in frames], axis=0)
    rec["timesteps"] = _np32(dec.default_inference_timesteps)
    rec["t_scaled"] = _np32(dec.timestep_scale_multiplier * dec.default_inference_timesteps)
    return rec


def diffvae_unit_goldens(torch, dec, rec: dict) -> dict:
    """NA / RoPE / window unit goldens (inputs are seeded numpy, independent of the weights)."""
    from ltx_core.model.video_vae.transformer.attention import NeighborhoodAttention3D
    from ltx_core.model.video_vae.transformer.fallback_na import eager as na_eager
    from ltx_core.model.video_vae.transformer.rope_math import rope_inv_freqs, rot_abs_axis_impl

    out: dict = {}
    rng = np.random.default_rng(31337)
    notes: dict = {}
    # --- standalone NA at a tiny shape, kernel (3,5,5); scale=1.0 as the decoder calls it (q is pre-scaled)
    for name, dims, kern in (("na_a", (5, 6, 7), (3, 5, 5)), ("na_b_kernel_gt_dim", (2, 4, 6), (3, 5, 5))):
        shp = (1, *dims, 2, 64)
        q, k, v = (rng.standard_normal(shp).astype(np.float32) for _ in range(3))
        with torch.inference_mode():
            o = na_eager.na3d(torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(v), kernel_size=kern, scale=1.0)
        out[f"{name}_q"], out[f"{name}_k"], out[f"{name}_v"] = q, k, v
        out[f"{name}_out"] = _np32(o.reshape(1, *dims, 128))
        notes[name] = {"dims": list(dims), "kernel": list(kern), "effective_kernel": [min(a, b) for a, b in zip(kern, dims)]}
        for ax, (L, K) in enumerate(zip(dims, kern)):
            st, en = na_eager._window_bounds(L, K, False)
            out[f"{name}_win_axis{ax}_start"] = np.array(st, dtype=np.int32)
            out[f"{name}_win_axis{ax}_end"] = np.array(en, dtype=np.int32)
    # --- the module-level forward refuses dims < kernel (NeighborhoodAttention3D.forward raises ValueError)
    mod = NeighborhoodAttention3D(128, (3, 5, 5), head_dim=64)
    try:
        mod(torch.zeros(1, 2, 4, 6, 128))
        notes["module_forward_kernel_gt_dim"] = "did not raise"
    except Exception as e:  # noqa: BLE001
        notes["module_forward_kernel_gt_dim"] = f"{type(e).__name__}: {e}"
    # --- RoPE: per-axis inverse freqs, tables, and application (pre -> post) on a seeded tensor
    split = tuple(dec.det_stages[0][0].attn.rope_dim_split)
    notes["rope_dim_split"] = list(split)
    for ax_name, d in zip("thw", split):
        out[f"rope_inv_{ax_name}"] = _np32(rope_inv_freqs(d, 10000.0))
    for ax_name, L, d in (("t", 25, split[0]), ("h", 64, split[1]), ("w", 64, split[2])):
        inv = rope_inv_freqs(d, 10000.0)
        ang = torch.arange(L, dtype=torch.float32)[:, None] * inv[None, :]
        out[f"rope_cos_{ax_name}{L}"] = _np32(ang.cos())
        out[f"rope_sin_{ax_name}{L}"] = _np32(ang.sin())
    x = rng.standard_normal((1, 3, 4, 5, 2, 64)).astype(np.float32)
    xt = torch.from_numpy(x)
    pos = lambda n: torch.arange(n, dtype=torch.float32)  # noqa: E731
    parts = [
        rot_abs_axis_impl(xt[..., : split[0]], pos(3), rope_inv_freqs(split[0]), axis=1, compute_dtype=torch.float32),
        rot_abs_axis_impl(xt[..., split[0] : split[0] + split[1]], pos(4), rope_inv_freqs(split[1]), axis=2, compute_dtype=torch.float32),
        rot_abs_axis_impl(xt[..., split[0] + split[1] :], pos(5), rope_inv_freqs(split[2]), axis=3, compute_dtype=torch.float32),
    ]
    out["rope_apply_in"] = x
    out["rope_apply_out"] = _np32(torch.cat(parts, dim=-1))
    # q/k pre-RoPE of the first det block (norm1 out -> qkv -> q_norm*scale, k_norm) for the end-to-end RoPE check
    blk = dec.det_stages[0][0]
    with torch.inference_mode():
        n1 = torch.from_numpy(rec["s0_b0_norm1"])
        q, k, _v = blk.attn.project_qkv(n1)
        qn = blk.attn.q_norm(q) * blk.attn.scale
        kn = blk.attn.k_norm(k)
    out["s0_b0_q_pre_rope"], out["s0_b0_k_pre_rope"] = _np32(qn), _np32(kn)
    out["_notes"] = notes
    return out


def stage_diffvae(args) -> None:
    import torch

    if should_skip("diffvae", args.force):
        return
    torch.set_num_threads(int(os.environ.get("QIS_TORCH_THREADS", "8")))
    wd = start_rss_watchdog()
    t_start = time.time()
    hdr = read_header(VIDEO_VAE_DIFF)
    md = hdr["__metadata__"]
    cfg = json.loads(md["config"])
    dcfg = cfg["vae"]["decoder"]
    h = hashlib.sha256()
    with open(VIDEO_VAE_DIFF, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    file_sha = h.hexdigest()
    print("[diffvae] file sha256", file_sha, flush=True)
    assert file_sha == "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3", "unexpected DiffVAE file"

    rng = np.random.default_rng(DIFFVAE_SEED)
    z = torch.from_numpy(rng.standard_normal(DIFFVAE_LATENT).astype(np.float32))
    dec = build_diffvae_decoder(torch)
    print(f"[diffvae] built, {sum(p.numel() for p in dec.parameters())/1e6:.1f} M params, "
          f"block {type(dec.diff_blocks[0]).__name__}, t={time.time()-t_start:.0f}s", flush=True)

    runs = []
    for r in range(2):
        t0 = time.time()
        runs.append(diffvae_capture_run(torch, dec, z, DIFFVAE_NOISE_SEED))
        print(f"[diffvae] run {r+1}/2 done in {time.time()-t0:.0f}s, {len(runs[-1])} tensors, peak RSS {wd['peak']/2**30:.2f} GiB", flush=True)
    a, b = runs
    mismatched = [k for k in a if k not in b or a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes()]
    mismatched += [k for k in b if k not in a]
    deterministic = not mismatched
    print(f"[diffvae] determinism (2 runs, byte-compare of {len(a)} tensors): {'IDENTICAL' if deterministic else 'DIFFERENT ' + str(mismatched[:10])}", flush=True)
    del b, runs[1]
    rec = a

    # CHUNKED_EAGER (the pipeline default) with the SAME realised noise fed in, compared to COMBINED
    from ltx_pipelines.utils.blocks import VideoDecoder as PipeVideoDecoder

    noise = torch.from_numpy(rec["decode_noise"])
    o_randn = torch.randn
    calls = []

    def replay(*aa, **kw):
        shape = tuple(aa[0]) if aa and not isinstance(aa[0], int) else tuple(aa)
        calls.append(shape)
        assert shape == tuple(noise.shape), f"chunked draws noise {shape} != combined {tuple(noise.shape)}"
        return noise.clone()

    torch.randn = replay
    t0 = time.time()
    try:
        pv = PipeVideoDecoder(str(VIDEO_VAE_DIFF), torch.float32, torch.device("cpu"))
        with torch.inference_mode():
            chunks = list(pv(z, tiling_config=None, generator=torch.Generator().manual_seed(DIFFVAE_NOISE_SEED)))
    finally:
        torch.randn = o_randn
    chunked = _np32(torch.cat(chunks, dim=0))
    diff = np.abs(chunked - rec["out_fhwc"])
    chunked_max_abs = float(diff.max())
    print(f"[diffvae] chunked {chunked.shape} in {time.time()-t0:.0f}s; |CHUNKED-COMBINED| max {chunked_max_abs:.3e} mean {float(diff.mean()):.3e}; noise draws {calls}", flush=True)
    rec["out_fhwc_chunked_eager"] = chunked

    units = diffvae_unit_goldens(torch, dec, rec)
    unit_notes = units.pop("_notes")

    w = Writer("diffvae")
    for k, arr in rec.items():
        w.save(k, arr)
    for k, arr in units.items():
        w.save(k, arr, dtype=arr.dtype if arr.dtype == np.int32 else np.float32)
    w.note(
        stage="diffvae", dtype="float32", device="cpu", torch=torch.__version__,
        weights=str(VIDEO_VAE_DIFF), weights_sha256=file_sha,
        config_vae_class=cfg["vae"].get("_class_name"), config_vae_decoder=dcfg, model_output_type=cfg["vae"].get("model_output_type"),
        install="DiffVAEConfig(block=COMBINED, w_chunks=1, natten_backend=None, attention=EAGER_SDPA, compile_blocks=False, compile_det_stages=False)",
        inputs={"latent_shape": list(DIFFVAE_LATENT), "latent_seed": DIFFVAE_SEED, "latent_gen": "np.random.default_rng(seed).standard_normal(shape) float32",
                "noise_seed": DIFFVAE_NOISE_SEED, "noise_note": "torch.Generator().manual_seed(noise_seed); realised x_t dumped as decode_noise and fed to Swift (torch RNG is not reproduced)"},
        layouts="stage tensors are channels-last (B,T,H,W,C); decode_noise / x0_unpatchified are (B,3,F,H,W); out_fhwc* are [F,H,W,3] in [0,1]; na_q/k/v are (B,T,H,W,NH,HD) post norm/scale/RoPE",
        tap_notes={"conv_in_in": "un-normalised latent, ghost-padded with 2 replicated last latent frames, channels-last",
                   "conv_out": "conv_out Linear output (B,T,H5,W5,48) before unpatchify",
                   "norm_out": "dec.norm_out applied to stage5_final_x (recomputed with the module)"},
        unit=unit_notes, chunked_vs_combined_max_abs=chunked_max_abs, chunked_vs_combined_mean_abs=float(diff.mean()),
        determinism={"runs": 2, "all_tensors_byte_identical": deterministic, "mismatched": mismatched[:20], "tensors_compared": len(a)},
        peak_rss_bytes=wd["peak"], wall_seconds=round(time.time() - t_start, 1),
    )
    w.close()
    wd["stop"] = True
    print(f"[diffvae] wrote {len(w.meta['files'])} tensors to {w.dir}; peak RSS {wd['peak']/2**30:.2f} GiB; wall {time.time()-t_start:.0f}s", flush=True)
    if not deterministic:
        raise SystemExit("determinism witness FAILED (not marking DONE)")
    mark_done("diffvae")



# ----------------------------------------------------------------------------------------------------------------
# stage: diffvae_tiled (official TILED DiffVAE decode, fp32 CPU, fed whole-clip pixel noise; group `diffvae_tiled/`)
# ----------------------------------------------------------------------------------------------------------------
DIFFVAE_TILED_LATENT = (1, 128, 9, 12, 12)
DIFFVAE_TILED_SEED = 2026
DIFFVAE_TILED_NOISE_SEED = 11
# pixel units, the official TileSizeConfig API: overlaps are the official recommended 40 frames / 160 px (validated by the
# official `_validate_overlap`, not bypassed); tile sizes are the smallest that split this latent into 2 x 2 x 2 tiles.
DIFFVAE_TILED_FRAMES = (56, 40)
DIFFVAE_TILED_HW = (272, 160)


def _tile_schedule_arrays(sched) -> dict:
    """Tile schedule -> int32 (n, 12) [in t0,t1,h0,h1,w0,w1, out t0,t1,h0,h1,w0,w1] + the 1-D pixel blend masks per tile."""
    import torch

    rows, masks = [], {}
    for k, tile in enumerate(sched):
        row = []
        for coords, ax, size in ((tile.in_coords, 1, None), (tile.out_coords, 2, None)):
            for a in (ax, ax + 1, ax + 2):
                sl = coords[a]
                row += [-1 if sl.start is None else sl.start, -1 if sl.stop is None else sl.stop]
        rows.append(row)
        for name, m in zip(("t", "h", "w"), tile.masks_1d[2:]):
            masks[f"sched_mask_{name}_{k}"] = m.detach().to(torch.float32).numpy().copy()
    return {"sched_tiles": np.array(rows, dtype=np.int32), **masks}


def diffvae_schedule_cases(torch, dcfg: dict) -> dict:
    """`prepare_tile_schedule` of the official code on shapes the Swift planner must reproduce exactly (no weights needed)."""
    from ltx_core.model.video_vae import diffusion_tiling as dt
    from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig

    k = [tuple(x) for x in dcfg["stage_kernels"]]
    depths = dcfg["stage_depths"]
    ups = [tuple(u[0]) for u in dcfg["upsamples"]]
    k5 = tuple(dcfg["stage5_kernel"])
    patch = dcfg["patch_size"]
    halos = dt.compute_tile_halos(k[3], depths[3], k5, depths[-1], ups[3])
    mins = dt.compute_tile_min_size(k[3], k5, ups[3])
    scale = dt.stage4_to_pixel_scale_factors(ups[3], patch)
    ov = dt.recommended_pixel_overlaps(halos, scale)
    out = {"_halos": halos, "_min": mins, "_pixel_scale": tuple(scale), "_overlaps": ov}
    cases = {  # name -> (latent T,H,W, frames (size, overlap), hw (size, overlap) , hw2)
        "a": ((9, 12, 12), (56, 40), (272, 160)),  # the decode golden
        "real1344": ((31, 24, 42), (160, 40), (352, 160)),  # 1344x768x241, real overlaps
        "growlast": ((13, 21, 17), (48, 40), (224, 160)),  # short last tile grown to the min size
        "single": ((9, 12, 12), (400, 40), (1000, 160)),  # tile larger than the clip: one tile
    }
    for name, ((T, H, W), fr, hw) in cases.items():
        s4 = dt.stage4_thw_from_latent(ups, T, H, W, drop_leading_frame=True)
        cfg = TileSizeConfig(frames=DimensionSizeConfig(*fr), height=DimensionSizeConfig(*hw), width=DimensionSizeConfig(*hw))
        sched = dt.prepare_tile_schedule(
            torch.Size([1, 128, *s4]), cfg, upsample3_stride=ups[3], patch_size=patch, min_tile_size=mins, tile_halos=halos
        )
        arrs = _tile_schedule_arrays(sched)
        out[name] = {"latent": (T, H, W), "s4": s4, "frames": fr, "hw": hw, "n": len(sched), "arrays": arrs}
    return out


def stage_diffvae_tiled(args) -> None:
    import inspect
    import textwrap
    import types

    import torch

    if should_skip("diffvae_tiled", args.force):
        return
    torch.set_num_threads(int(os.environ.get("QIS_TORCH_THREADS", "8")))
    wd = start_rss_watchdog()
    t_start = time.time()
    import ltx_core.model.video_vae.diffusion_video_decoder as dvd_mod
    from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig

    hdr = read_header(VIDEO_VAE_DIFF)
    cfg = json.loads(hdr["__metadata__"]["config"])
    dcfg = cfg["vae"]["decoder"]
    cases = diffvae_schedule_cases(torch, dcfg)
    print(f"[diffvae_tiled] halos {cases['_halos']} min {cases['_min']} pixel scale {cases['_pixel_scale']} overlaps {cases['_overlaps']} (frames, px)", flush=True)
    assert tuple(cases["_overlaps"]) == (40, 160), "official overlaps changed"
    for n, c in cases.items():
        if not n.startswith("_"):
            print(f"[diffvae_tiled] schedule {n}: latent {c['latent']} s4 {c['s4']} -> {c['n']} tiles", flush=True)

    rng = np.random.default_rng(DIFFVAE_TILED_SEED)
    z = torch.from_numpy(rng.standard_normal(DIFFVAE_TILED_LATENT).astype(np.float32))
    dec = build_diffvae_decoder(torch)
    # The shipped decoder is 1-step x0: `_decode_pixels` then draws FRESH noise per tile (torch RNG, not feedable). The official
    # code has a whole-clip noise path (`x_t_init`, sliced per tile) for the other step counts; run the very same function with
    # only the `single_step_x0` switch forced off so that path is used with our fed noise. Nothing else is changed.
    src = textwrap.dedent(inspect.getsource(dvd_mod.DiffusionVideoDecoder._decode_pixels))
    old = 'single_step_x0 = timestep.shape[1] == 1 and self.model_output_type == "x0"'
    assert old in src, "official _decode_pixels changed"
    ns = dict(dvd_mod.__dict__)
    exec(src.replace(old, "single_step_x0 = False"), ns)
    dec._decode_pixels = types.MethodType(ns["_decode_pixels"], dec)

    ref = dec.decode_video  # goes through dec._decode_pixels
    noise = None

    def run(tiling):
        o_randn = torch.randn
        calls = []

        def feed(*aa, **kw):
            shape = tuple(aa[0]) if aa and not isinstance(aa[0], int) else tuple(aa)
            calls.append(shape)
            assert noise is not None and shape == tuple(noise.shape), f"unexpected randn {shape}"
            return noise.clone()

        torch.randn = feed
        try:
            with torch.inference_mode():
                chunks = [c.clone() for c in ref(z, tiling_config=tiling, generator=None)]
        finally:
            torch.randn = o_randn
        assert len(calls) == 1, calls
        return _np32(torch.cat(chunks, dim=0)), len(chunks)

    # realised whole-clip noise: the official draw `torch.randn(target_shape, generator=...)` of the first call
    t_lat, h_lat, w_lat = DIFFVAE_TILED_LATENT[2:]
    shape = (1, 3, 1 + 8 * (t_lat - 1), h_lat * 32, w_lat * 32)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(DIFFVAE_TILED_NOISE_SEED))
    cfg_t = TileSizeConfig(
        frames=DimensionSizeConfig(*DIFFVAE_TILED_FRAMES), height=DimensionSizeConfig(*DIFFVAE_TILED_HW), width=DimensionSizeConfig(*DIFFVAE_TILED_HW)
    )
    t0 = time.time()
    tiled, n_chunks = run(cfg_t)
    print(f"[diffvae_tiled] tiled {tiled.shape} in {time.time()-t0:.0f}s, {n_chunks} emitted chunks, peak RSS {wd['peak']/2**30:.2f} GiB", flush=True)
    t0 = time.time()
    untiled, _ = run(None)
    d = np.abs(tiled - untiled)
    rel = float(np.linalg.norm(tiled - untiled) / np.linalg.norm(untiled))
    print(f"[diffvae_tiled] untiled (official, same noise) {untiled.shape} in {time.time()-t0:.0f}s; |tiled-untiled| max {d.max():.3e} relL2 {rel:.3e}; peak RSS {wd['peak']/2**30:.2f} GiB", flush=True)

    w = Writer("diffvae_tiled")
    w.save("in_latent", z)
    w.save("decode_noise", noise)
    w.save("out_tiled", tiled)
    w.save("out_untiled", untiled)
    notes = {"halos_stage4_stage5": cases["_halos"], "tile_min": cases["_min"], "pixel_scale": cases["_pixel_scale"], "overlaps_frames_px": cases["_overlaps"]}
    for n, c in cases.items():
        if n.startswith("_"):
            continue
        for k, a in c["arrays"].items():
            w.save(f"{n}_{k}", a, dtype=a.dtype if a.dtype == np.int32 else np.float32)
        notes[f"schedule_{n}"] = {kk: c[kk] for kk in ("latent", "s4", "frames", "hw", "n")}
    w.note(
        stage="diffvae_tiled", dtype="float32", device="cpu", torch=torch.__version__, weights=str(VIDEO_VAE_DIFF),
        install="as stage diffvae + _decode_pixels run with `single_step_x0 = False` (official whole-clip x_t_init path, per-tile slice) so the noise can be fed",
        inputs={"latent_shape": list(DIFFVAE_TILED_LATENT), "latent_seed": DIFFVAE_TILED_SEED, "noise_seed": DIFFVAE_TILED_NOISE_SEED,
                "tile_size_config_frames(size,overlap)": DIFFVAE_TILED_FRAMES, "tile_size_config_hw(size,overlap)": DIFFVAE_TILED_HW},
        layouts="decode_noise (1,3,F,H,W) is the whole-clip pixel noise; out_* are [F,H,W,3] in [0,1]; sched_tiles int32 (n,12) = [in t0,t1,h0,h1,w0,w1 (stage-4 cells; -1 = None), out t0,t1,h0,h1,w0,w1 (pixels)]; sched_mask_{t,h,w}_k are the 1-D blend masks",
        schedule=notes, tiled_vs_untiled_max_abs=float(d.max()), tiled_vs_untiled_relL2=rel, emitted_chunks=n_chunks,
        peak_rss_bytes=wd["peak"], wall_seconds=round(time.time() - t_start, 1),
    )
    w.close()
    wd["stop"] = True
    mark_done("diffvae_tiled")
    print(f"[diffvae_tiled] wrote {len(w.meta['files'])} tensors to {w.dir}; peak RSS {wd['peak']/2**30:.2f} GiB; wall {time.time()-t_start:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("tokens", "text", "dit", "ditbf16", "vae", "e2e", "venc", "cond", "diffvae", "diffvae_tiled"):
        p = sub.add_parser(n)
        p.add_argument("--force", action="store_true")
        if n == "text":
            p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
            p.add_argument("--device", default="cpu")
        if n == "e2e":
            p.add_argument("--shape", choices=("small", "real"), default="small")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if getattr(args, "device", "cpu") == "cpu":
        force_cpu_attention()
    fn = globals().get(f"stage_{args.cmd}")
    if fn is None:
        raise SystemExit(f"stage {args.cmd} not implemented yet")
    fn(args)


if __name__ == "__main__":
    main()
