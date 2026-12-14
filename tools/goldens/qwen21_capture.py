"""Dump Qwen-Image 2.1 goldens from QDS's MLX port (`tools/goldens/reference/qds/qwen21/`).

Dev tooling only: never shipped. Run with the goldens virtualenv (mflux 0.19 on MLX core 0.32.4)
and `PYTHONPATH=tools/goldens/reference`:

    PYTHONPATH=tools/goldens/reference HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" \
        build/goldens-venv/bin/python tools/goldens/qwen21_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/qwen21 [--part text|transformer|e2e|vae|all]

Every tensor is written as float32 (or int32 for token ids / bools) safetensors, copied with
`np.array(..., copy=True)` and `np.ascontiguousarray(...)`. Runtime dtypes and versions are
recorded in `meta.json`. Model is loaded unquantized (`quantize=None`, bf16).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import exact_rope
import mlx.core as mx
import numpy as np
from mlx import nn
from PIL import Image
from qds.qwen21.conditioner import (
    DROP_IDX,
    build_position_ids,
    encode_prompt,
    format_prompt,
)
from qds.qwen21.latent_creator import Qwen21LatentCreator
from qds.qwen21.model import Qwen21, prepare_condition_images
from qds.qwen21.scheduler import Qwen21FlowMatchScheduler
from qds.qwen21.transformer import Qwen21KVCache

def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


DEFAULT_MODEL_REL = (
    "AI Models/Diffusion/hub/models--Qwen--Qwen-Image-2.1/"
    "snapshots/d26bb61231c349cf6b7896fa83353113880e1ba3"
)

PROMPTS = {
    "p_short": "a red fox asleep in the snow",
    "p_long": (
        '2D vector illustration, 80s synthwave "night drive" poster, rear view of a convertible on an '
        "empty coastal highway, neon sun, palm silhouettes"
    ),
    "p_neg": "blurry, low quality, distorted, watermark, text artifacts",
}
SEED = 42


def to_numpy_copy(a: mx.array | np.ndarray) -> np.ndarray:
    if isinstance(a, np.ndarray):
        return np.ascontiguousarray(np.array(a, copy=True))
    if a.dtype == mx.bool_:
        return np.ascontiguousarray(np.array(a.astype(mx.int32), copy=True))
    if a.dtype in (mx.int32, mx.int64, mx.uint32):
        return np.ascontiguousarray(np.array(a, copy=True))
    return np.ascontiguousarray(np.array(a.astype(mx.float32), copy=True))


def save(path: Path, tensors: dict[str, mx.array | np.ndarray]) -> None:
    from safetensors.numpy import save_file

    out = {k: to_numpy_copy(v) for k, v in tensors.items()}
    save_file(out, str(path))
    print(f"  wrote {path.name}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in out.items()))


def dtype_of(model: Qwen21) -> str:
    return str(model.transformer.img_in.weight.dtype)


def part_text(model: Qwen21, out: Path, meta: dict) -> None:
    print("[text]")
    te = model.text_encoder
    proc = model.tokenizers["processor"]
    lm = te.model.language_model

    for name, prompt in PROMPTS.items():
        formatted = format_prompt(prompt, num_images=0)
        inputs = proc(text=[formatted], padding=True, padding_side="left", return_tensors="np")
        input_ids = mx.array(inputs["input_ids"])
        attention_mask = mx.array(inputs["attention_mask"])

        # Mirror Qwen21TextEncoder.__call__ to tap intermediate layers as well as the final layer (36).
        batch_size, seq_len = input_ids.shape
        inputs_embeds = lm.embed_tokens(input_ids)
        mask_dtype = inputs_embeds.dtype
        padding_mask = mx.where(
            attention_mask == 1,
            mx.zeros(attention_mask.shape, dtype=mask_dtype),
            mx.full(attention_mask.shape, -float("inf"), dtype=mask_dtype),
        )[:, None, None, :]
        indices = mx.arange(seq_len, dtype=mx.int32)
        triangular = mx.where(
            indices[None, :] > indices[:, None],
            mx.full((seq_len, seq_len), -float("inf"), dtype=mask_dtype),
            mx.zeros((seq_len, seq_len), dtype=mask_dtype),
        )[None, None, :, :]
        attention_mask_4d = triangular + padding_mask
        sequential = mx.broadcast_to(mx.arange(seq_len)[None, :], (batch_size, seq_len))
        position_ids = mx.broadcast_to(sequential[None, :, :], (3, batch_size, seq_len))
        position_embeddings = lm.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        hs: dict[int, mx.array] = {0: hidden_states}
        keep_layers = {0, 1, 18, 35, 36}
        for idx, layer in enumerate(lm.layers):
            layer_output = layer(hidden_states, attention_mask_4d, position_embeddings)
            hidden_states = layer_output[0] if isinstance(layer_output, tuple) else layer_output
            if (idx + 1) in keep_layers:
                hs[idx + 1] = hidden_states

        # Compare against encode_prompt directly.
        prompt_embeds, prompt_mask, image_pad_mask = encode_prompt(
            text_encoder=te,
            processor=proc,
            prompt=prompt,
            images=None,
        )
        mx.eval(prompt_embeds, prompt_mask, image_pad_mask, *hs.values())

        # Verify our mirror final hidden state matches encode_prompt's slice.
        valid_mask = attention_mask[0].tolist()
        valid_indices = [i for i, v in enumerate(valid_mask) if v]
        mirror_embeds = hs[36][0, mx.array(valid_indices)][DROP_IDX:][None, :, :]
        mx.eval(mirror_embeds)
        diff = float(mx.max(mx.abs(mirror_embeds.astype(mx.float32) - prompt_embeds.astype(mx.float32))))
        assert diff == 0.0, f"text mirror mismatch for {name}: {diff}"

        tensors: dict[str, mx.array] = {
            "input_ids": input_ids.astype(mx.int32),
            "attention_mask": attention_mask.astype(mx.int32),
            "prompt_embeds": prompt_embeds,
            "prompt_mask": prompt_mask.astype(mx.int32),
            "image_pad_mask": image_pad_mask.astype(mx.int32),
        }
        for k in sorted(hs):
            tensors[f"hidden_{k}"] = hs[k]

        save(out / f"text_{name}.safetensors", tensors)
        meta[f"text_{name}"] = {
            "prompt": prompt,
            "tokens": int(input_ids.shape[1]),
            "embeds_shape": list(prompt_embeds.shape),
            "tapped_layers": sorted(hs.keys()),
            "drop_idx": DROP_IDX,
            "dtype": str(prompt_embeds.dtype),
            "mirror_max_abs_diff": diff,
        }


def _transformer_trace(
    tr,
    *,
    hidden_states: mx.array,
    encoder_hidden_states: mx.array,
    timestep: mx.array,
    img_shapes: list[list[tuple[int, int, int]]],
    img_mask: mx.array,
    kv_cache: Qwen21KVCache | None,
    kv_cache_mode: str | None,
) -> tuple[mx.array, dict[str, mx.array]]:
    """Mirror of `Qwen21Transformer.__call__` recording per-stage intermediates."""
    rec: dict[str, mx.array] = {
        "hidden_states": hidden_states,
        "encoder_hidden_states": encoder_hidden_states,
        "timestep": timestep,
        "img_mask": img_mask.astype(mx.int32),
    }

    B = hidden_states.shape[0]
    h = tr.img_in(hidden_states)
    enc = tr.txt_in(encoder_hidden_states)
    rec["img_in"] = h
    rec["txt_in"] = enc

    img_mask_list = img_mask[0].tolist()
    repeats = [4 if m else 1 for m in img_mask_list]
    image_pad_mask = []
    for m, rep in zip(img_mask_list, repeats, strict=True):
        image_pad_mask.extend([bool(m)] * rep)

    target_tokens = math.prod(img_shapes[0][-1])
    zeros_pad = mx.zeros((B, target_tokens // 4, enc.shape[2]))
    concat_vlm = mx.concatenate([enc, zeros_pad], axis=1)

    repeated_list = []
    for i, rep in enumerate(repeats):
        repeated_list.append(mx.repeat(concat_vlm[:, i : i + 1, :], rep, axis=1))
    joint_hidden_states = mx.concatenate(repeated_list, axis=1)

    img_pos = [i for i, v in enumerate(image_pad_mask) if v]
    joint_hidden_states[:, mx.array(img_pos), :] = h
    rec["joint_in"] = joint_hidden_states

    cos, sin = tr.pos_embed(img_shapes[0], image_pad_mask)
    rec["cos"] = cos
    rec["sin"] = sin

    block_lengths = [math.prod(s) for s in img_shapes[0]]
    block_ids = []
    for b_idx, b_len in enumerate(block_lengths):
        block_ids.extend([b_idx] * b_len)
    image_ids = [-1] * len(image_pad_mask)
    for p, b_id in zip(img_pos, block_ids, strict=True):
        image_ids[p] = b_id
    image_ids_arr = mx.array(image_ids)

    target_token_mask = [False] * len(image_pad_mask)
    for p in img_pos[-block_lengths[-1] :]:
        target_token_mask[p] = True
    target_token_mask_arr = mx.array(target_token_mask)

    prefix_len = int((~target_token_mask_arr).sum().item())

    if tr.causal_condition:
        timestep_inp = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)], axis=0)
        modulation_mask = target_token_mask_arr
    else:
        timestep_inp = timestep
        modulation_mask = None

    temb = tr.time_text_embed(timestep_inp, h.dtype)
    modulation = tr.modulation[1](nn.silu(temb))
    rec["temb"] = temb
    rec["modulation"] = modulation

    if kv_cache_mode == "cached":
        joint_hidden_states = joint_hidden_states[:, prefix_len:]
        cos = cos[prefix_len:]
        sin = sin[prefix_len:]
        modulation_mask = modulation_mask[prefix_len:]
        attn_mask = None
    else:
        seq_len = len(image_pad_mask)
        q_idx = mx.arange(seq_len)[:, None]
        kv_idx = mx.arange(seq_len)[None, :]
        q_img = image_ids_arr[:, None]
        kv_img = image_ids_arr[None, :]
        same_block = (q_img == kv_img) & (q_img >= 0)
        causal = q_idx >= kv_idx
        allowed = causal | same_block
        attn_mask = allowed[None, None, :, :]

    num_blocks = len(tr.transformer_blocks)
    keep = {0, 1, num_blocks // 2, num_blocks - 1}
    for i, block in enumerate(tr.transformer_blocks):
        layer_cache = kv_cache[i] if kv_cache is not None else None
        joint_hidden_states = block(
            joint_hidden_states,
            modulation,
            cos,
            sin,
            target_token_mask=modulation_mask,
            mask=attn_mask,
            layer_cache=layer_cache,
            kv_cache_mode=kv_cache_mode,
            prefix_len=prefix_len,
        )
        if i in keep:
            mx.eval(joint_hidden_states)
            rec[f"block_{i:02d}"] = joint_hidden_states

    normed = tr.norm_out(joint_hidden_states, temb, modulation_mask)
    rec["norm_out"] = normed
    out = tr.proj_out(normed)
    rec["out"] = out
    mx.eval(out)
    return out, rec


def part_transformer(model: Qwen21, out: Path, meta: dict, size: int = 512) -> None:
    """Transformer stage-by-stage capture at 512² for steps 0 and 4, both with and without KV cache."""
    print(f"[transformer {size}]")
    tr = model.transformer
    latents = Qwen21LatentCreator.create_noise(seed=SEED, height=size, width=size)
    scheduler = Qwen21FlowMatchScheduler(num_inference_steps=8, image_seq_len=latents.shape[1])
    img_shapes = [[(1, size // 16, size // 16)]]
    prompt_embeds, prompt_mask, image_pad_mask = encode_prompt(
        text_encoder=model.text_encoder,
        processor=model.tokenizers["processor"],
        prompt=PROMPTS["p_long"],
        images=None,
    )
    target_slots = mx.ones((1, latents.shape[1] // 4), dtype=mx.bool_)
    image_pad_mask = mx.concatenate([image_pad_mask, target_slots], axis=1)
    mx.eval(latents, prompt_embeds, prompt_mask, image_pad_mask)

    num_blocks = len(tr.transformer_blocks)

    # 1. Without KV cache at step 0 and step 4
    for si in (0, 4):
        ts = mx.array([scheduler.timesteps[si] / 1000.0], dtype=latents.dtype)
        trace_out, rec = _transformer_trace(
            tr,
            hidden_states=latents,
            encoder_hidden_states=prompt_embeds,
            timestep=ts,
            img_shapes=img_shapes,
            img_mask=image_pad_mask,
            kv_cache=None,
            kv_cache_mode=None,
        )
        ref = tr(
            hidden_states=latents,
            timestep=ts,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            img_shapes=img_shapes,
            img_mask=image_pad_mask,
            kv_cache=None,
            kv_cache_mode=None,
        )
        mx.eval(trace_out, ref)
        diff = float(mx.max(mx.abs(trace_out.astype(mx.float32) - ref.astype(mx.float32))))
        assert diff == 0.0, f"transformer nocache s{si} mirror mismatch: {diff}"
        rec["out_module"] = ref
        tag = f"transformer_{size}_nocache_s{si}"
        save(out / f"{tag}.safetensors", rec)
        meta[tag] = {
            "step_idx": si,
            "timestep": float(scheduler.timesteps[si]),
            "kv_cache_mode": None,
            "mirror_max_abs_diff": diff,
            "blocks": num_blocks,
            "kept_blocks": [0, 1, num_blocks // 2, num_blocks - 1],
            "dtype": dtype_of(model),
        }

    # 2. With KV cache: step 0 ("extract") followed by step 4 ("cached")
    cache_trace = Qwen21KVCache(num_blocks)
    cache_ref = Qwen21KVCache(num_blocks)
    for si, mode in ((0, "extract"), (4, "cached")):
        ts = mx.array([scheduler.timesteps[si] / 1000.0], dtype=latents.dtype)
        trace_out, rec = _transformer_trace(
            tr,
            hidden_states=latents,
            encoder_hidden_states=prompt_embeds,
            timestep=ts,
            img_shapes=img_shapes,
            img_mask=image_pad_mask,
            kv_cache=cache_trace,
            kv_cache_mode=mode,
        )
        ref = tr(
            hidden_states=latents,
            timestep=ts,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            img_shapes=img_shapes,
            img_mask=image_pad_mask,
            kv_cache=cache_ref,
            kv_cache_mode=mode,
        )
        mx.eval(trace_out, ref)
        diff = float(mx.max(mx.abs(trace_out.astype(mx.float32) - ref.astype(mx.float32))))
        assert diff == 0.0, f"transformer kvcache {mode} s{si} mirror mismatch: {diff}"
        rec["out_module"] = ref
        tag = f"transformer_{size}_kv_{mode}_s{si}"
        save(out / f"{tag}.safetensors", rec)
        meta[tag] = {
            "step_idx": si,
            "timestep": float(scheduler.timesteps[si]),
            "kv_cache_mode": mode,
            "mirror_max_abs_diff": diff,
            "blocks": num_blocks,
            "kept_blocks": [0, 1, num_blocks // 2, num_blocks - 1],
            "dtype": dtype_of(model),
        }


def run_mirror_loop(
    model: Qwen21,
    *,
    prompt: str,
    negative_prompt: str | None,
    guidance: float,
    width: int,
    height: int,
    steps: int,
    seed: int,
    use_kv_cache: bool = True,
) -> tuple[dict[str, mx.array | np.ndarray], Image.Image, float]:
    """Exact mirror of `Qwen21.generate_image` recording every step's latents and predictions."""
    height = (height // 32) * 32
    width = (width // 32) * 32

    latents = Qwen21LatentCreator.create_noise(seed=seed, height=height, width=width)
    flow_scheduler = Qwen21FlowMatchScheduler(
        num_inference_steps=steps,
        image_seq_len=latents.shape[1],
    )
    img_shapes = [[(1, height // 16, width // 16)]]

    do_true_cfg = guidance > 1.0 and bool(negative_prompt)
    prompt_embeds, prompt_mask, image_pad_mask = encode_prompt(
        text_encoder=model.text_encoder,
        processor=model.tokenizers["processor"],
        prompt=prompt,
        images=None,
    )
    target_slots = mx.ones((1, latents.shape[1] // 4), dtype=mx.bool_)
    image_pad_mask = mx.concatenate([image_pad_mask, target_slots], axis=1)

    neg_embeds, neg_mask, neg_pad_mask = None, None, None
    if do_true_cfg and negative_prompt is not None:
        neg_embeds, neg_mask, neg_pad_mask = encode_prompt(
            text_encoder=model.text_encoder,
            processor=model.tokenizers["processor"],
            prompt=negative_prompt,
            images=None,
        )
        neg_pad_mask = mx.concatenate([neg_pad_mask, target_slots], axis=1)

    num_blocks = len(model.transformer.transformer_blocks)
    cache_enabled = use_kv_cache and getattr(model.transformer, "causal_condition", True)
    cond_cache = Qwen21KVCache(num_blocks) if cache_enabled else None
    neg_cache = Qwen21KVCache(num_blocks) if (cache_enabled and do_true_cfg) else None

    rec: dict[str, mx.array | np.ndarray] = {
        "sigmas": flow_scheduler.sigmas.astype(np.float32),
        "timesteps": flow_scheduler.timesteps.astype(np.float32),
        "noise": latents,
        "prompt_embeds": prompt_embeds,
        "prompt_mask": prompt_mask.astype(mx.int32),
        "image_pad_mask": image_pad_mask.astype(mx.int32),
    }
    if neg_embeds is not None and neg_mask is not None and neg_pad_mask is not None:
        rec["neg_embeds"] = neg_embeds
        rec["neg_mask"] = neg_mask.astype(mx.int32)
        rec["neg_pad_mask"] = neg_pad_mask.astype(mx.int32)

    t0 = time.perf_counter()
    for i, t in enumerate(flow_scheduler.timesteps):
        kv_mode = "extract" if (cache_enabled and i == 0) else ("cached" if cache_enabled else None)
        timestep = mx.array([t / 1000.0], dtype=latents.dtype)

        noise_pred = model.transformer(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            img_shapes=img_shapes,
            img_mask=image_pad_mask,
            kv_cache=cond_cache,
            kv_cache_mode=kv_mode,
        )
        noise_pred = noise_pred[:, -latents.shape[1] :]

        if do_true_cfg and neg_embeds is not None and neg_pad_mask is not None:
            neg_noise_pred = model.transformer(
                hidden_states=latents,
                timestep=timestep,
                encoder_hidden_states=neg_embeds,
                encoder_hidden_states_mask=neg_mask,
                img_shapes=img_shapes,
                img_mask=neg_pad_mask,
                kv_cache=neg_cache,
                kv_cache_mode=kv_mode,
            )
            neg_noise_pred = neg_noise_pred[:, -latents.shape[1] :]
            noise_pred = neg_noise_pred + guidance * (noise_pred - neg_noise_pred)

        latents = flow_scheduler.step(noise=noise_pred, timestep_idx=i, latents=latents)
        mx.eval(noise_pred, latents)
        rec[f"noise_pred_{i}"] = noise_pred
        rec[f"latents_{i}"] = latents
    denoise_s = time.perf_counter() - t0

    unpacked_latents = Qwen21LatentCreator.unpack_latents(latents, height=height, width=width)
    decoded = model.vae.decode(unpacked_latents)
    if decoded.ndim == 5:
        decoded = decoded.squeeze(2)  # (1, 4, H, W)
    mx.eval(decoded)
    rec["decoded"] = decoded

    decoded_hwc = decoded.transpose(0, 2, 3, 1)  # (1, H, W, 4)
    pixel_array = mx.clip((decoded_hwc[0] + 1.0) * 127.5, 0, 255).astype(mx.uint8)
    mx.eval(pixel_array)
    pil_image = Image.fromarray(np.array(pixel_array, copy=True), mode="RGBA")
    return rec, pil_image, denoise_s


def part_e2e(model: Qwen21, out: Path, meta: dict) -> None:
    # 1. Guidance 1.0 (no CFG)
    name1 = "e2e_g1_512x512"
    print(f"[{name1}]")
    rec1, img1, dn1 = run_mirror_loop(
        model,
        prompt=PROMPTS["p_long"],
        negative_prompt=None,
        guidance=1.0,
        width=512,
        height=512,
        steps=8,
        seed=SEED,
    )
    save(out / f"{name1}.safetensors", rec1)
    img1.save(out / f"{name1}.png")

    print("[check generate_image g=1.0]")
    ref1 = model.generate_image(
        seed=SEED,
        prompt=PROMPTS["p_long"],
        num_inference_steps=8,
        height=512,
        width=512,
        guidance=1.0,
    )
    d1 = np.abs(np.asarray(ref1.image.convert("RGBA")).astype(np.int16) - np.asarray(img1).astype(np.int16))
    max_d1 = int(d1.max())
    print(f"  mirror vs generate_image (g=1.0): max {max_d1} mean {float(d1.mean()):.3f} (uint8)")
    assert max_d1 == 0, f"e2e g=1.0 mirror vs generate_image mismatch: max_abs={max_d1}"
    meta[name1] = {
        "prompt": PROMPTS["p_long"],
        "negative_prompt": None,
        "guidance": 1.0,
        "seed": SEED,
        "steps": 8,
        "w": 512,
        "h": 512,
        "denoise_s": round(dn1, 2),
        "dtype": dtype_of(model),
        "mirror_max_abs_diff": max_d1,
    }

    # 2. Guidance 4.0 with negative prompt (true CFG)
    name2 = "e2e_g4_cfg_512x512"
    print(f"[{name2}]")
    rec2, img2, dn2 = run_mirror_loop(
        model,
        prompt=PROMPTS["p_long"],
        negative_prompt=PROMPTS["p_neg"],
        guidance=4.0,
        width=512,
        height=512,
        steps=8,
        seed=SEED,
    )
    save(out / f"{name2}.safetensors", rec2)
    img2.save(out / f"{name2}.png")

    print("[check generate_image g=4.0 CFG]")
    ref2 = model.generate_image(
        seed=SEED,
        prompt=PROMPTS["p_long"],
        negative_prompt=PROMPTS["p_neg"],
        num_inference_steps=8,
        height=512,
        width=512,
        guidance=4.0,
    )
    d2 = np.abs(np.asarray(ref2.image.convert("RGBA")).astype(np.int16) - np.asarray(img2).astype(np.int16))
    max_d2 = int(d2.max())
    print(f"  mirror vs generate_image (g=4.0 CFG): max {max_d2} mean {float(d2.mean()):.3f} (uint8)")
    assert max_d2 == 0, f"e2e g=4.0 CFG mirror vs generate_image mismatch: max_abs={max_d2}"
    meta[name2] = {
        "prompt": PROMPTS["p_long"],
        "negative_prompt": PROMPTS["p_neg"],
        "guidance": 4.0,
        "seed": SEED,
        "steps": 8,
        "w": 512,
        "h": 512,
        "denoise_s": round(dn2, 2),
        "dtype": dtype_of(model),
        "mirror_max_abs_diff": max_d2,
    }


def part_vae(model: Qwen21, out: Path, meta: dict) -> None:
    print("[vae]")
    key = mx.random.key(7)
    z = mx.random.normal((1, 64, 16, 20), key=key)  # 256x320 RGBA picture (16x spatial)
    dec = model.vae.decode(z)

    e2e_png = out / "e2e_g1_512x512.png"
    if e2e_png.exists():
        src = Image.open(e2e_png).convert("RGBA").resize((320, 256))
        x = mx.array(np.asarray(src).astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None, :, :]
    else:
        x = mx.clip(dec, -1.0, 1.0)
    enc = model.vae.encode(x)
    mx.eval(dec, enc)
    save(out / "vae_unit.safetensors", {"z": z, "decoded": dec, "image": x, "encoded": enc})
    meta["vae_unit"] = {
        "z_shape": list(z.shape),
        "decoded_shape": list(dec.shape),
        "image_shape": list(x.shape),
        "encoded_shape": list(enc.shape),
        "vae_dtype": str(model.vae.decoder.conv_in.weight.dtype),
    }


EDIT_PROMPT = "combine the geometric shapes into a minimalist poster on warm cream paper"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EDIT_FIXTURES = [
    FIXTURES_DIR / "edit_ref_landscape.png",
    FIXTURES_DIR / "edit_ref_portrait.png",
]


def part_edit(model: Qwen21, out: Path, meta: dict) -> None:
    """Capture 1-ref and 2-ref edit goldens: vision/text conditioning, ref latents, step-0 transformer, 512² e2e."""
    print("[edit]")
    te = model.text_encoder
    proc = model.tokenizers["processor"]
    tr = model.transformer
    width, height, steps = 512, 512, 8
    output_resolution = 1024

    for n_refs in (1, 2):
        ref_paths = EDIT_FIXTURES[:n_refs]
        tag_prefix = f"edit_{n_refs}ref"
        print(f"  [{tag_prefix}] {[p.name for p in ref_paths]}")

        raw_imgs = [Image.open(p) for p in ref_paths]
        vae_imgs, vision_imgs, ref_sizes = prepare_condition_images(
            raw_imgs,
            output_resolution=output_resolution,
        )

        # 1. Text + Vision conditioning capture
        formatted = format_prompt(EDIT_PROMPT, num_images=len(vision_imgs))
        inputs = proc(
            text=[formatted],
            images=vision_imgs,
            padding=True,
            padding_side="left",
            return_tensors="np",
        )
        input_ids = mx.array(inputs["input_ids"])
        attention_mask = mx.array(inputs["attention_mask"])
        pixel_values = mx.array(inputs["pixel_values"])
        image_grid_thw = mx.array(inputs["image_grid_thw"])
        mm_token_type_ids = mx.array(inputs["mm_token_type_ids"])

        position_ids = build_position_ids(
            input_ids=input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            spatial_merge_size=te.model.visual.spatial_merge_size,
        )
        image_embeds, deepstack_embeds = te.model.visual(
            pixel_values,
            image_grid_thw,
            return_deepstack=True,
        )
        prompt_embeds, prompt_mask, image_pad_mask = encode_prompt(
            text_encoder=te,
            processor=proc,
            prompt=EDIT_PROMPT,
            images=vision_imgs,
        )
        mx.eval(image_embeds, *(deepstack_embeds or []), prompt_embeds, prompt_mask, image_pad_mask, position_ids)

        text_tensors: dict[str, mx.array | np.ndarray] = {
            "input_ids": input_ids.astype(mx.int32),
            "attention_mask": attention_mask.astype(mx.int32),
            "mm_token_type_ids": mm_token_type_ids.astype(mx.int32),
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw.astype(mx.int32),
            "position_ids": position_ids.astype(mx.int32),
            "image_embeds": image_embeds,
            "prompt_embeds": prompt_embeds,
            "prompt_mask": prompt_mask.astype(mx.int32),
            "image_pad_mask": image_pad_mask.astype(mx.int32),
        }
        for ds_i, ds_t in enumerate(deepstack_embeds or []):
            text_tensors[f"deepstack_{ds_i}"] = ds_t
        save(out / f"{tag_prefix}_text.safetensors", text_tensors)

        # 2. VAE encode reference images
        vae_latent_list = []
        for idx_r, vimg in enumerate(vae_imgs):
            arr = mx.array(np.array(vimg)).astype(mx.float32) / 127.5 - 1.0
            arr = arr.transpose(2, 0, 1)[None, :, :, :]
            clean = model.vae.encode(arr)
            if clean.ndim == 5:
                clean = clean.squeeze(2)
            vae_latent_list.append(Qwen21LatentCreator.pack_latents(clean))
        input_images_latents = mx.concatenate(vae_latent_list, axis=1)
        img_shapes = [
            [
                *[(1, h // 16, w // 16) for w, h in ref_sizes],
                (1, height // 16, width // 16),
            ]
        ]
        img_shapes_arr = np.array(img_shapes[0], dtype=np.int32)

        latents = Qwen21LatentCreator.create_noise(seed=SEED, height=height, width=width)
        flow_scheduler = Qwen21FlowMatchScheduler(
            num_inference_steps=steps,
            image_seq_len=latents.shape[1],
        )
        target_slots = mx.ones((1, latents.shape[1] // 4), dtype=mx.bool_)
        full_pad_mask = mx.concatenate([image_pad_mask, target_slots], axis=1)
        mx.eval(input_images_latents, latents, full_pad_mask)

        # 3. Transformer step 0 stage-by-stage trace (kv extract mode)
        num_blocks = len(tr.transformer_blocks)
        ts0 = mx.array([flow_scheduler.timesteps[0] / 1000.0], dtype=latents.dtype)
        latent_input0 = mx.concatenate([input_images_latents, latents], axis=1)
        trace_cache = Qwen21KVCache(num_blocks)
        ref_cache = Qwen21KVCache(num_blocks)
        trace_out, tr_rec = _transformer_trace(
            tr,
            hidden_states=latent_input0,
            encoder_hidden_states=prompt_embeds,
            timestep=ts0,
            img_shapes=img_shapes,
            img_mask=full_pad_mask,
            kv_cache=trace_cache,
            kv_cache_mode="extract",
        )
        ref_out = tr(
            hidden_states=latent_input0,
            timestep=ts0,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=prompt_mask,
            img_shapes=img_shapes,
            img_mask=full_pad_mask,
            kv_cache=ref_cache,
            kv_cache_mode="extract",
        )
        mx.eval(trace_out, ref_out)
        tr_diff = float(mx.max(mx.abs(trace_out.astype(mx.float32) - ref_out.astype(mx.float32))))
        assert tr_diff == 0.0, f"{tag_prefix} transformer s0 mirror mismatch: {tr_diff}"
        tr_rec["out_module"] = ref_out
        tr_rec["input_images_latents"] = input_images_latents
        tr_rec["img_shapes"] = img_shapes_arr
        save(out / f"{tag_prefix}_transformer_s0.safetensors", tr_rec)

        # 4. End-to-end 8-step 512x512 edit mirror + generate_image check
        e2e_rec: dict[str, mx.array | np.ndarray] = {
            "sigmas": flow_scheduler.sigmas.astype(np.float32),
            "timesteps": flow_scheduler.timesteps.astype(np.float32),
            "noise": latents,
            "input_images_latents": input_images_latents,
            "img_shapes": img_shapes_arr,
            "prompt_embeds": prompt_embeds,
            "image_pad_mask": full_pad_mask.astype(mx.int32),
        }
        cond_cache = Qwen21KVCache(num_blocks)
        cur_latents = latents
        t0 = time.perf_counter()
        for i, t in enumerate(flow_scheduler.timesteps):
            kv_mode = "extract" if i == 0 else "cached"
            timestep = mx.array([t / 1000.0], dtype=cur_latents.dtype)
            latent_input = mx.concatenate([input_images_latents, cur_latents], axis=1)
            noise_pred = tr(
                hidden_states=latent_input,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                encoder_hidden_states_mask=prompt_mask,
                img_shapes=img_shapes,
                img_mask=full_pad_mask,
                kv_cache=cond_cache,
                kv_cache_mode=kv_mode,
            )
            noise_pred = noise_pred[:, -cur_latents.shape[1] :]
            cur_latents = flow_scheduler.step(noise=noise_pred, timestep_idx=i, latents=cur_latents)
            mx.eval(noise_pred, cur_latents)
            e2e_rec[f"noise_pred_{i}"] = noise_pred
            e2e_rec[f"latents_{i}"] = cur_latents
        denoise_s = time.perf_counter() - t0

        unpacked = Qwen21LatentCreator.unpack_latents(cur_latents, height=height, width=width)
        decoded = model.vae.decode(unpacked)
        if decoded.ndim == 5:
            decoded = decoded.squeeze(2)
        mx.eval(decoded)
        e2e_rec["decoded"] = decoded
        save(out / f"{tag_prefix}_e2e_512x512.safetensors", e2e_rec)

        decoded_hwc = decoded.transpose(0, 2, 3, 1)
        pixel_array = mx.clip((decoded_hwc[0] + 1.0) * 127.5, 0, 255).astype(mx.uint8)
        mx.eval(pixel_array)
        pil_img = Image.fromarray(np.array(pixel_array, copy=True), mode="RGBA")
        pil_img.save(out / f"{tag_prefix}_e2e_512x512.png")

        # Cross-check against Qwen21.generate_image
        gen_ref = model.generate_image(
            seed=SEED,
            prompt=EDIT_PROMPT,
            image_paths=ref_paths,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=1.0,
            output_resolution=output_resolution,
        )
        d = np.abs(np.asarray(gen_ref.image.convert("RGBA")).astype(np.int16) - np.asarray(pil_img).astype(np.int16))
        max_d = int(d.max())
        print(f"  {tag_prefix} mirror vs generate_image: max {max_d} mean {float(d.mean()):.3f} (uint8)")
        assert max_d == 0, f"{tag_prefix} e2e mirror vs generate_image mismatch: max_abs={max_d}"

        meta[tag_prefix] = {
            "prompt": EDIT_PROMPT,
            "fixtures": [p.name for p in ref_paths],
            "ref_sizes": [list(s) for s in ref_sizes],
            "img_shapes": [list(s) for s in img_shapes[0]],
            "output_resolution": output_resolution,
            "seed": SEED,
            "steps": steps,
            "w": width,
            "h": height,
            "denoise_s": round(denoise_s, 2),
            "transformer_s0_mirror_diff": tr_diff,
            "e2e_mirror_max_abs_u8": max_d,
            "dtype": dtype_of(model),
        }


def _patch_processor_without_torchvision() -> None:
    """Allow `AutoProcessor.from_pretrained` to load image+text `Qwen3VLProcessor` when torchvision is absent."""
    from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor

    class _ImageOnlyQwen3VLProcessor(Qwen3VLProcessor):
        def check_argument_for_proper_class(self, argument_name, argument):
            if argument_name == "video_processor" and argument is None:
                return
            super().check_argument_for_proper_class(argument_name, argument)

    orig_from_pretrained = AutoProcessor.from_pretrained.__func__

    @classmethod
    def _from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        try:
            return orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)
        except ImportError as exc:
            if "Torchvision" not in str(exc) and "torchvision" not in str(exc):
                raise
            ip = Qwen2VLImageProcessor.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
            tok = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
            return _ImageOnlyQwen3VLProcessor(image_processor=ip, tokenizer=tok, video_processor=None)

    AutoProcessor.from_pretrained = _from_pretrained


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-path", type=str, default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_MODEL_REL)
    ap.add_argument("--part", default="all", choices=["text", "transformer", "e2e", "vae", "edit", "all"])
    args = ap.parse_args()
    if args.model_path is None:
        args.model_path = _dev_data(DEFAULT_MODEL_REL)

    exact_rope.install()
    _patch_processor_without_torchvision()
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    t0 = time.perf_counter()
    model = Qwen21(quantize=None, model_path=args.model_path)
    meta["load_s"] = round(time.perf_counter() - t0, 1)
    meta["mlx"] = mx.__version__
    meta["mflux"] = getattr(__import__("mflux"), "__version__", "0.19.0")
    meta["weights_dtype"] = dtype_of(model)
    meta["model_path"] = args.model_path

    parts = ["text", "transformer", "e2e", "vae", "edit"] if args.part == "all" else [args.part]
    for p in parts:
        {"text": part_text, "transformer": part_transformer, "e2e": part_e2e, "vae": part_vae, "edit": part_edit}[p](
            model, args.out, meta
        )
        meta_path.write_text(json.dumps(meta, indent=2))
    meta["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
