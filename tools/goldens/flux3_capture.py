"""Dump FLUX 3 Image Klein (distilled) goldens from mflux 0.24.0 (ground truth of the Swift port).

Dev tooling only: never shipped. Run with `build/goldens-venv-mflux024` (mflux 0.24.0 on MLX core
0.32.4, the core mlx-swift 0.33.0 embeds; see `tools/goldens/setup-venv.sh`):

    MLX_CONV_WINOGRAD=0 HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" \
        build/goldens-venv-mflux024/bin/python tools/goldens/flux3_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/flux3 [--part text|transformer|e2e|vae|all]

Every tensor is written as float32 (or int32) safetensors with explicit host copies
(`np.ascontiguousarray(np.array(..., copy=True))`). The runtime dtype is recorded in `meta.json`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exact_rope
import mlx.core as mx
import numpy as np
from PIL import Image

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
    "AI Models/Diffusion/hub/"
    "models--black-forest-labs--flux-3-image-klein/snapshots/"
    "3b767ff9b5261d71645e2ec49d87d298d955238d"
)

PROMPTS = {
    "p_short": "a red fox asleep in the snow",
    "p_long": (
        "Minimalist graphic illustration featuring a black silhouette of a person <silhouette_1> "
        "centered against a solid, vibrant chartreuse background <background_1>. The figure is "
        "captured in a dynamic, mid-stride running pose, facing toward the left side of the frame. "
        '[{"id": "background_1", "bbox": [0, 0, 1000, 1000], '
        '"desc": "A flat field of neon yellow-green with a subtle paper texture and fine, organic grain."}, '
        '{"id": "silhouette_1", "bbox": [150, 150, 850, 850], '
        '"desc": "A black silhouette of a person in motion, made of dense stippled ink."}]'
    ),
}
SEED = 42
STEPS = 16


def to_numpy_copy(a: mx.array | np.ndarray) -> np.ndarray:
    if isinstance(a, np.ndarray):
        return np.ascontiguousarray(np.array(a, copy=True))
    if a.dtype in (mx.int32, mx.int64, mx.uint32):
        return np.ascontiguousarray(np.array(a, copy=True))
    return np.ascontiguousarray(np.array(a.astype(mx.float32), copy=True))


def save(path: Path, tensors: dict[str, mx.array | np.ndarray]) -> None:
    from safetensors.numpy import save_file

    out = {k: to_numpy_copy(v) for k, v in tensors.items()}
    save_file(out, str(path))
    print(f"  wrote {path.name}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in out.items()))


def dtype_of(model) -> str:
    return str(model.transformer.x_embedders["image"].weight.dtype)


def part_text(model, out: Path, meta: dict) -> None:
    from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder

    print("[text]")
    tok = model.tokenizers["qwen3_vl"]
    te = model.text_encoder
    for name, prompt in PROMPTS.items():
        input_ids, attention_mask = Flux3PromptEncoder.tokenize(prompt, tok)
        position_ids = Flux3PromptEncoder.positions(attention_mask)
        _, hs = te(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            position_ids=position_ids,
        )
        embeds, text_ids = Flux3PromptEncoder.encode_prompt(prompt, tok, te)
        mx.eval(embeds, text_ids, *hs)

        # Verify mirror matches encode_prompt exactly.
        stacked = mx.stack([hs[i] for i in Flux3PromptEncoder.OUTPUT_LAYERS], axis=1)
        bs, nl, sl, hd = stacked.shape
        mirror_embeds = mx.transpose(stacked, (0, 2, 1, 3)).reshape(bs, sl, nl * hd).astype(mx.bfloat16)
        mx.eval(mirror_embeds)
        diff = float(mx.max(mx.abs(mirror_embeds.astype(mx.float32) - embeds.astype(mx.float32))))
        assert diff == 0.0, f"text mirror mismatch for {name}: {diff}"

        tensors: dict[str, mx.array] = {
            "input_ids": input_ids.astype(mx.int32),
            "attention_mask": attention_mask.astype(mx.int32),
            "position_ids": position_ids.astype(mx.int32),
            "embeds": embeds,
            "text_ids": text_ids,
        }
        for i in (0, 4, 8, 12, 16, 20, 24, 28, 32):
            tensors[f"hidden_{i}"] = hs[i]
        save(out / f"text_{name}.safetensors", tensors)
        meta[f"text_{name}"] = {
            "prompt": prompt,
            "tokens": int(input_ids.shape[1]),
            "embeds_shape": list(embeds.shape),
            "text_ids_shape": list(text_ids.shape),
            "tap_layers": list(Flux3PromptEncoder.OUTPUT_LAYERS),
            "dtype": str(embeds.dtype),
            "mirror_max_abs_diff": diff,
        }


def part_transformer(model, out: Path, meta: dict, size: int = 512) -> None:
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
    from mflux.models.flux3.model.flux3_scheduler.flux3_flow_map_scheduler import Flux3FlowMapScheduler
    from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder

    print(f"[transformer {size}]")
    tr = model.transformer
    dtype = ModelConfig.precision
    text_tokens, text_ids = Flux3PromptEncoder.encode_prompt(
        PROMPTS["p_long"], model.tokenizers["qwen3_vl"], model.text_encoder
    )
    h, w = Flux3LatentCreator.latent_shape(size, size)
    latents = Flux3LatentCreator.create_noise(SEED, size, size)
    latent_ids = Flux3LatentCreator.prepare_ids(h, w)
    scheduler = Flux3FlowMapScheduler(num_inference_steps=STEPS)

    for si in (0, 8):
        ts = scheduler.timesteps[si : si + 1]
        target_ts = scheduler.timesteps[si + 1 : si + 2]
        rec: dict[str, mx.array] = {
            "latents": latents,
            "latent_ids": latent_ids,
            "text_tokens": text_tokens,
            "text_ids": text_ids,
            "timestep": ts,
            "target_timestep": target_ts,
        }

        num_image = latents.shape[1]
        vec_img = tr.timestep_embedder(ts)
        vec_ctx = tr.timestep_embedder(mx.zeros_like(ts))
        target = tr.target_timestep_embedder(target_ts)
        vec_img = vec_img + target
        vec_ctx = vec_ctx + target
        rec["vec_image"] = vec_img
        rec["vec_context"] = vec_ctx

        vec_by_mode = {"image": vec_img, "image_cond": vec_ctx, "txt": vec_ctx}
        early = {m: tr.early_stream_modulations[m](vec_by_mode[m]) for m in tr.MOD_MODES}
        single = {m: tr.single_stream_modulations[m](vec_by_mode[m]) for m in tr.MOD_MODES}
        for m in ("image", "txt"):
            rec[f"early_{m}_shift"], rec[f"early_{m}_scale"], rec[f"early_{m}_gate"] = early[m]
            rec[f"single_{m}_shift"], rec[f"single_{m}_scale"], rec[f"single_{m}_gate"] = single[m]

        streams = {
            "image": tr.x_embedders["image"](latents.astype(dtype)),
            "txt": tr.context_embedder(text_tokens.astype(dtype)),
        }
        ids = {"image": latent_ids, "txt": text_ids}
        rec["img_in"] = streams["image"]
        rec["txt_in"] = streams["txt"]

        rotary = {m: tr.pos_embed(ids[m]) for m in streams}
        rec["img_cos"], rec["img_sin"] = rotary["image"]
        rec["txt_cos"], rec["txt_sin"] = rotary["txt"]

        keep_early = {0, len(tr.txt_mode_blocks) - 1}
        for d in range(len(tr.txt_mode_blocks)):
            for m in streams:
                block = tr.txt_mode_blocks[d] if m == "txt" else tr.mode_blocks[m][d]
                streams[m] = block(streams[m], rotary[m], early[m])
            if d in keep_early:
                mx.eval(streams["image"], streams["txt"])
                rec[f"mode_img_{d:02d}"] = streams["image"]
                rec[f"mode_txt_{d:02d}"] = streams["txt"]

        order = list(streams)
        x = mx.concatenate([streams[m] for m in order], axis=1)
        single_rotary = tr.pos_embed(mx.concatenate([ids[m] for m in order], axis=0))
        rec["single_cos"], rec["single_sin"] = single_rotary
        single_mod = tuple(
            mx.concatenate(
                [mx.broadcast_to(single[m][i], (x.shape[0], streams[m].shape[1], x.shape[-1])) for m in order],
                axis=1,
            )
            for i in range(3)
        )

        keep_single = {0, 1, len(tr.single_transformer_blocks) // 2, len(tr.single_transformer_blocks) - 1}
        for i, block in enumerate(tr.single_transformer_blocks):
            x = block(x, single_rotary, single_mod)
            if i in keep_single:
                mx.eval(x)
                rec[f"single_{i:02d}"] = x

        normed = tr.norm_out(x[:, :num_image], vec_img)
        out_v = tr.proj_out(normed)
        rec["norm_out"] = normed
        rec["out"] = out_v

        ref = tr(
            hidden_states=latents,
            img_ids=latent_ids,
            encoder_hidden_states=text_tokens,
            txt_ids=text_ids,
            timestep=ts,
            target_timestep=target_ts,
        )
        mx.eval(out_v, ref)
        diff = float(mx.max(mx.abs(out_v.astype(mx.float32) - ref.astype(mx.float32))))
        print(f"  step {si} mirror vs Flux3Transformer.__call__ max|d| = {diff:.3g}")
        assert diff == 0.0, f"transformer mirror mismatch at step {si}: {diff}"

        save(out / f"transformer_{size}_s{si}.safetensors", rec)
        meta[f"transformer_{size}_s{si}"] = {
            "step": si,
            "timestep": float(ts.item()),
            "target_timestep": float(target_ts.item()),
            "mirror_max_abs_diff": diff,
            "kept_early_blocks": sorted(keep_early),
            "kept_single_blocks": sorted(keep_single),
            "num_layers": len(tr.txt_mode_blocks),
            "num_single_layers": len(tr.single_transformer_blocks),
            "dtype": dtype_of(model),
        }


def decoded_to_rgb_u8(decoded: mx.array) -> np.ndarray:
    from mflux.utils.image_util import ImageUtil

    return np.asarray(ImageUtil.to_pil(decoded).convert("RGB"), dtype=np.uint8)


def part_e2e(model, out: Path, meta: dict) -> None:
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
    from mflux.models.flux3.model.flux3_scheduler.flux3_flow_map_scheduler import Flux3FlowMapScheduler

    w, h_px = 512, 512
    name = f"e2e_{w}x{h_px}"
    print(f"[{name}]")
    prompt = PROMPTS["p_long"]

    text_tokens, text_ids = model._encode_prompt(prompt)
    h, w_lat = Flux3LatentCreator.latent_shape(h_px, w)
    latents = Flux3LatentCreator.create_noise(SEED, h_px, w)
    latent_ids = Flux3LatentCreator.prepare_ids(h, w_lat)
    scheduler = Flux3FlowMapScheduler(num_inference_steps=STEPS)

    rec: dict[str, mx.array] = {
        "timesteps": scheduler.timesteps,
        "noise": latents,
        "latent_ids": latent_ids,
        "text_tokens": text_tokens,
        "text_ids": text_ids,
    }

    t0 = time.perf_counter()
    for t in range(STEPS):
        velocity = model.transformer(
            hidden_states=latents,
            img_ids=latent_ids,
            encoder_hidden_states=text_tokens,
            txt_ids=text_ids,
            timestep=scheduler.timesteps[t : t + 1],
            target_timestep=scheduler.timesteps[t + 1 : t + 2],
        )
        latents = scheduler.step(latents=latents, velocity=velocity, step=t)
        mx.eval(latents)
        rec[f"v_{t}"] = velocity
        rec[f"latents_{t}"] = latents
    denoise_s = time.perf_counter() - t0

    decoded = model._decode_latents(latents, h, w_lat)
    mx.eval(decoded)
    rec["decoded"] = decoded
    save(out / f"{name}.safetensors", rec)

    mine_u8 = decoded_to_rgb_u8(decoded)
    Image.fromarray(mine_u8).save(out / f"{name}.png")

    print("[check generate_image]")
    img = model.generate_image(seed=SEED, prompt=prompt, num_inference_steps=STEPS, height=h_px, width=w)
    ref_u8 = np.asarray(img.image.convert("RGB"), dtype=np.int16)
    d = np.abs(ref_u8 - mine_u8.astype(np.int16))
    max_d, mean_d = int(d.max()), float(d.mean())
    print(f"  mirror vs generate_image: max {max_d} mean {mean_d:.4f} (uint8)")
    assert max_d == 0, f"e2e mirror vs generate_image mismatch: max_abs_u8={max_d}"

    meta[name] = {
        "prompt": prompt,
        "seed": SEED,
        "steps": STEPS,
        "w": w,
        "h": h_px,
        "denoise_s": round(denoise_s, 2),
        "dtype": dtype_of(model),
        "vae_decode_mode": model.vae.decode_mode,
        "mirror_vs_generate_image": {"max_abs_u8": max_d, "mean_abs_u8": mean_d},
    }


def part_vae(model, out: Path, meta: dict) -> None:
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

    print("[vae]")
    # 256x320 picture -> latent grid h=16, w=20 (320 tokens x 128 channels)
    h, w = 16, 20
    key = mx.random.key(7)
    tokens = mx.random.normal((1, h * w, 128), key=key).astype(mx.bfloat16).astype(mx.float32)
    decoded = Flux3LatentCreator.decode_tokens(model.vae, tokens, h, w)
    # Also check legacy full-graph decode on bf16 latent for reference
    prev_mode = model.vae.decode_mode
    model.vae.decode_mode = model.vae.DECODE_LEGACY
    unpacked = Flux3LatentCreator.unpack_latents(tokens, h * 16, w * 16)
    unpacked_vae_z = model.vae.unpack_packed_latents(unpacked).astype(mx.bfloat16)
    decoded_legacy = model.vae.decode(unpacked_vae_z)
    model.vae.decode_mode = prev_mode

    src_path = out / "e2e_512x512.png"
    src = Image.open(src_path).convert("RGB").resize((w * 16, h * 16))
    img_x = mx.array(np.asarray(src, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, :, :, :]
    encoded_tokens = Flux3LatentCreator.encode_tokens(model.vae, img_x)
    mx.eval(decoded, decoded_legacy, encoded_tokens)

    leg_diff = float(mx.max(mx.abs(decoded.astype(mx.float32) - decoded_legacy.astype(mx.float32))))
    print(f"  low_memory vs legacy(bf16) decode max|d| = {leg_diff:.4g}")

    save(
        out / "vae_unit.safetensors",
        {
            "tokens": tokens,
            "decoded": decoded,
            "decoded_legacy": decoded_legacy,
            "image": img_x,
            "encoded_tokens": encoded_tokens,
        },
    )
    meta["vae_unit"] = {
        "tokens_shape": list(tokens.shape),
        "decoded_shape": list(decoded.shape),
        "encoded_tokens_shape": list(encoded_tokens.shape),
        "low_memory_vs_legacy_max_abs": leg_diff,
    }


EDIT_PROMPT = "combine the geometric shapes into a minimalist poster on warm cream paper"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
EDIT_FIXTURES = [
    FIXTURES_DIR / "edit_ref_landscape.png",
    FIXTURES_DIR / "edit_ref_portrait.png",
]


def part_edit(model, out: Path, meta: dict) -> None:
    """Capture 1-ref and 2-ref edit goldens: reference prep/encoding, step-0 transformer stages, 512² 16-step e2e."""
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
    from mflux.models.flux3.latent_creator.flux3_reference_images import Flux3ReferenceImages
    from mflux.models.flux3.model.flux3_scheduler.flux3_flow_map_scheduler import Flux3FlowMapScheduler
    from mflux.models.flux3.variants.edit.flux3_klein_edit import Flux3KleinEdit

    print("[edit]")
    tr = model.transformer
    dtype = ModelConfig.precision
    w_px, h_px = 512, 512
    h_lat, w_lat = Flux3LatentCreator.latent_shape(h_px, w_px)
    text_tokens, text_ids = model._encode_prompt(EDIT_PROMPT)
    latent_ids = Flux3LatentCreator.prepare_ids(h_lat, w_lat)
    noise = Flux3LatentCreator.create_noise(SEED, h_px, w_px)
    scheduler = Flux3FlowMapScheduler(num_inference_steps=STEPS)

    # Flux3Klein and Flux3KleinEdit share the exact same _Flux3KleinCore state; switch class during edit capture.
    orig_cls = model.__class__
    model.__class__ = Flux3KleinEdit
    try:
        for n_refs in (1, 2):
            ref_paths = EDIT_FIXTURES[:n_refs]
            tag_prefix = f"edit_{n_refs}ref"
            print(f"  [{tag_prefix}] {[p.name for p in ref_paths]}")

            raw_imgs = [Image.open(p) for p in ref_paths]
            references, box = Flux3ReferenceImages.prepare(raw_imgs)
            res_w, res_h, crop_box = Flux3ReferenceImages.resolve_canvas(references, box, w_px, h_px)
            assert (res_w, res_h, crop_box) == (w_px, h_px, None), f"unexpected canvas: {(res_w, res_h, crop_box)}"

            cond_tokens, cond_ids = model.encode_references(references)
            refs_rec: dict[str, mx.array | np.ndarray] = {
                "cond_tokens": cond_tokens,
                "cond_ids": cond_ids,
                "text_tokens": text_tokens,
                "text_ids": text_ids,
            }
            for idx_r, r_img in enumerate(references):
                refs_rec[f"ref_img_{idx_r}"] = Flux3ReferenceImages.to_array(r_img)
            save(out / f"{tag_prefix}_refs.safetensors", refs_rec)

            # Step 0 transformer stage-by-stage trace with image_cond stream
            ts = scheduler.timesteps[0:1]
            target_ts = scheduler.timesteps[1:2]
            tr_rec: dict[str, mx.array] = {
                "latents": noise,
                "latent_ids": latent_ids,
                "cond_tokens": cond_tokens,
                "cond_ids": cond_ids,
                "text_tokens": text_tokens,
                "text_ids": text_ids,
                "timestep": ts,
                "target_timestep": target_ts,
            }
            num_image = noise.shape[1]
            vec_img = tr.timestep_embedder(ts)
            vec_ctx = tr.timestep_embedder(mx.zeros_like(ts))
            target = tr.target_timestep_embedder(target_ts)
            vec_img = vec_img + target
            vec_ctx = vec_ctx + target
            tr_rec["vec_image"] = vec_img
            tr_rec["vec_context"] = vec_ctx

            vec_by_mode = {"image": vec_img, "image_cond": vec_ctx, "txt": vec_ctx}
            early = {m: tr.early_stream_modulations[m](vec_by_mode[m]) for m in tr.MOD_MODES}
            single = {m: tr.single_stream_modulations[m](vec_by_mode[m]) for m in tr.MOD_MODES}
            for m in ("image", "image_cond", "txt"):
                tr_rec[f"early_{m}_shift"], tr_rec[f"early_{m}_scale"], tr_rec[f"early_{m}_gate"] = early[m]
                tr_rec[f"single_{m}_shift"], tr_rec[f"single_{m}_scale"], tr_rec[f"single_{m}_gate"] = single[m]

            streams = {
                "image": tr.x_embedders["image"](noise.astype(dtype)),
                "image_cond": tr.x_embedders["image_cond"](cond_tokens.astype(dtype)),
                "txt": tr.context_embedder(text_tokens.astype(dtype)),
            }
            ids = {"image": latent_ids, "image_cond": cond_ids, "txt": text_ids}
            tr_rec["img_in"] = streams["image"]
            tr_rec["cond_in"] = streams["image_cond"]
            tr_rec["txt_in"] = streams["txt"]

            rotary = {m: tr.pos_embed(ids[m]) for m in streams}
            tr_rec["img_cos"], tr_rec["img_sin"] = rotary["image"]
            tr_rec["cond_cos"], tr_rec["cond_sin"] = rotary["image_cond"]
            tr_rec["txt_cos"], tr_rec["txt_sin"] = rotary["txt"]

            keep_early = {0, len(tr.txt_mode_blocks) - 1}
            for d in range(len(tr.txt_mode_blocks)):
                for m in streams:
                    block = tr.txt_mode_blocks[d] if m == "txt" else tr.mode_blocks[m][d]
                    streams[m] = block(streams[m], rotary[m], early[m])
                if d in keep_early:
                    mx.eval(streams["image"], streams["image_cond"], streams["txt"])
                    tr_rec[f"mode_img_{d:02d}"] = streams["image"]
                    tr_rec[f"mode_cond_{d:02d}"] = streams["image_cond"]
                    tr_rec[f"mode_txt_{d:02d}"] = streams["txt"]

            order = list(streams)
            x = mx.concatenate([streams[m] for m in order], axis=1)
            single_rotary = tr.pos_embed(mx.concatenate([ids[m] for m in order], axis=0))
            tr_rec["single_cos"], tr_rec["single_sin"] = single_rotary
            single_mod = tuple(
                mx.concatenate(
                    [mx.broadcast_to(single[m][i], (x.shape[0], streams[m].shape[1], x.shape[-1])) for m in order],
                    axis=1,
                )
                for i in range(3)
            )

            keep_single = {0, 1, len(tr.single_transformer_blocks) // 2, len(tr.single_transformer_blocks) - 1}
            for i, block in enumerate(tr.single_transformer_blocks):
                x = block(x, single_rotary, single_mod)
                if i in keep_single:
                    mx.eval(x)
                    tr_rec[f"single_{i:02d}"] = x

            normed = tr.norm_out(x[:, :num_image], vec_img)
            out_v = tr.proj_out(normed)
            tr_rec["norm_out"] = normed
            tr_rec["out"] = out_v

            ref_v = tr(
                hidden_states=noise,
                img_ids=latent_ids,
                encoder_hidden_states=text_tokens,
                txt_ids=text_ids,
                timestep=ts,
                target_timestep=target_ts,
                cond_hidden_states=cond_tokens,
                cond_ids=cond_ids,
            )
            mx.eval(out_v, ref_v)
            tr_diff = float(mx.max(mx.abs(out_v.astype(mx.float32) - ref_v.astype(mx.float32))))
            assert tr_diff == 0.0, f"{tag_prefix} transformer s0 mirror mismatch: {tr_diff}"
            save(out / f"{tag_prefix}_transformer_s0.safetensors", tr_rec)

            # End-to-end 16-step 512x512 edit
            latents = noise
            e2e_rec: dict[str, mx.array] = {
                "timesteps": scheduler.timesteps,
                "noise": noise,
                "latent_ids": latent_ids,
                "cond_tokens": cond_tokens,
                "cond_ids": cond_ids,
                "text_tokens": text_tokens,
                "text_ids": text_ids,
            }
            t0 = time.perf_counter()
            for t in range(STEPS):
                velocity = tr(
                    hidden_states=latents,
                    img_ids=latent_ids,
                    encoder_hidden_states=text_tokens,
                    txt_ids=text_ids,
                    timestep=scheduler.timesteps[t : t + 1],
                    target_timestep=scheduler.timesteps[t + 1 : t + 2],
                    cond_hidden_states=cond_tokens,
                    cond_ids=cond_ids,
                )
                latents = scheduler.step(latents=latents, velocity=velocity, step=t)
                mx.eval(latents)
                e2e_rec[f"v_{t}"] = velocity
                e2e_rec[f"latents_{t}"] = latents
            denoise_s = time.perf_counter() - t0

            decoded = model._decode_latents(latents, h_lat, w_lat)
            mx.eval(decoded)
            e2e_rec["decoded"] = decoded
            save(out / f"{tag_prefix}_e2e_512x512.safetensors", e2e_rec)

            mine_u8 = decoded_to_rgb_u8(decoded)
            Image.fromarray(mine_u8).save(out / f"{tag_prefix}_e2e_512x512.png")

            gen_ref = model.generate_image(
                seed=SEED,
                prompt=EDIT_PROMPT,
                image_paths=ref_paths,
                num_inference_steps=STEPS,
                height=h_px,
                width=w_px,
            )
            ref_u8 = np.asarray(gen_ref.image.convert("RGB"), dtype=np.int16)
            d = np.abs(ref_u8 - mine_u8.astype(np.int16))
            max_d, mean_d = int(d.max()), float(d.mean())
            print(f"  {tag_prefix} mirror vs Flux3KleinEdit.generate_image: max {max_d} mean {mean_d:.4f} (uint8)")
            assert max_d == 0, f"{tag_prefix} e2e mirror mismatch: max_abs_u8={max_d}"

            meta[tag_prefix] = {
                "prompt": EDIT_PROMPT,
                "fixtures": [p.name for p in ref_paths],
                "prepared_ref_sizes": [list(r.size) for r in references],
                "single_ref_box": list(box) if box is not None else None,
                "seed": SEED,
                "steps": STEPS,
                "w": w_px,
                "h": h_px,
                "denoise_s": round(denoise_s, 2),
                "transformer_s0_mirror_diff": tr_diff,
                "e2e_mirror_max_abs_u8": max_d,
                "dtype": dtype_of(model),
            }
    finally:
        model.__class__ = orig_cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-path", type=str, default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_MODEL_REL)
    ap.add_argument("--part", default="all", choices=["text", "transformer", "e2e", "vae", "edit", "all"])
    args = ap.parse_args()
    if args.model_path is None:
        args.model_path = _dev_data(DEFAULT_MODEL_REL)

    exact_rope.install()

    from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein

    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    t0 = time.perf_counter()
    model = Flux3Klein(quantize=None, model_path=args.model_path)
    meta["load_s"] = round(time.perf_counter() - t0, 1)
    meta["mlx"] = importlib.metadata.version("mlx")
    meta["mflux"] = importlib.metadata.version("mflux")
    meta["model_path"] = args.model_path
    meta["weights_dtype"] = dtype_of(model)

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
