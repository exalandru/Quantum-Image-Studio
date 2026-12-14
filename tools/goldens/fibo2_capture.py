"""Dump Bria Fibo 2.0 (Dev + Edit Turbo) goldens from mflux 0.24.0 (ground truth of the Swift port).

Dev tooling only: never shipped. Run with `build/goldens-venv-mflux024` (mflux 0.24.0 on MLX core
0.32.4, the core mlx-swift 0.33.0 embeds):

    MLX_CONV_WINOGRAD=0 HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" \
        build/goldens-venv-mflux024/bin/python tools/goldens/fibo2_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/fibo2

Every tensor is written as float32 (or int32) safetensors with explicit host copies.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exact_rope
import mlx.core as mx
import numpy as np

def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


DEFAULT_DEV_REL = (
    "AI Models/Diffusion/hub/"
    "models--briaai--Fibo-2.0-dev/snapshots/"
    "b01e5a34a0a9540c65f585c2c281535deabac16d"
)
DEFAULT_TURBO_REL = (
    "AI Models/Diffusion/hub/"
    "models--briaai--Fibo-2.0-edit-turbo/snapshots/"
    "f14db8d1c94a314a5cb803d2fafb9db5664e1ddc"
)
REF_LANDSCAPE = Path(__file__).resolve().parent / "fixtures" / "edit_ref_landscape.png"

# Full JSON caption (with an empty field and score keys to exercise clean_caption / compact serialization)
PROMPT_JSON = json.dumps(
    {
        "short_description": "A red vintage bicycle leaning against a whitewashed wall on a narrow Mediterranean street.",
        "objects": [
            {
                "description": "A red vintage bicycle with a wicker basket of lemons on its handlebars.",
                "location": "center",
                "relative_size": "large within frame",
                "relationship": "leaning against the wall",
                "texture": "",
            }
        ],
        "background_setting": "A whitewashed wall with a blue wooden door and potted red geraniums.",
        "lighting": {"conditions": "bright morning sun", "direction": "from the right", "shadows": "long and crisp"},
        "aesthetics": {
            "composition": "centered",
            "color_scheme": "red, white and blue",
            "mood_atmosphere": "calm",
            "aesthetic_score": "very high",
            "preference_score": "very high",
        },
        "photographic_characteristics": {
            "depth_of_field": "deep",
            "focus": "sharp on the bicycle",
            "camera_angle": "eye level",
            "lens_focal_length": "35mm",
        },
        "style_medium": "photograph",
        "context": "A travel photograph.",
        "artistic_style": "realistic",
    },
    indent=2,
)
PROMPT_PLAIN = "A snowy owl perched on a mossy branch in a misty pine forest at dawn, soft golden light."
PROMPT_EDIT = "Change the sky to a dramatic golden sunset with warm amber clouds."
SEED = 42
SIZE = 512
DEV_STEPS = 4
DEV_GUIDANCE = 5.0
TURBO_STEPS = 4
TURBO_GUIDANCE = 1.0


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


def run_transformer_traced(
    transformer,
    latents: mx.array,
    sigma: mx.array,
    encoder_hidden_states: mx.array,
    context_latents: list[mx.array] | None = None,
) -> tuple[mx.array, dict[str, mx.array]]:
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.fibo2.model.fibo2_transformer.fibo2_transformer import Fibo2Transformer

    batch_size, channels, height, width = latents.shape
    height_tokens, width_tokens = height // transformer.patch_size, width // transformer.patch_size
    num_image_tokens = height_tokens * width_tokens

    t_noisy = transformer.t_embedder(sigma * transformer.t_scale).astype(ModelConfig.precision)
    t_clean = transformer.t_embedder(mx.zeros_like(sigma)).astype(ModelConfig.precision)

    tokens = [transformer._patchify(latents), *(transformer._patchify(context) for context in context_latents or [])]
    hidden_states = transformer.x_embedder(mx.concatenate(tokens, axis=1).astype(ModelConfig.precision))
    image_pos_ids = transformer.image_position_ids(latents, context_latents)
    image_freqs = transformer.rope_embedder(image_pos_ids)

    stages: dict[str, mx.array] = {
        "t_noisy": t_noisy,
        "t_clean": t_clean,
        "x_embed": hidden_states,
        "image_pos_ids": image_pos_ids.astype(mx.int32),
        "image_freqs": image_freqs,
    }

    refiner_noise_mask = None
    if context_latents:
        refiner_noise_mask = Fibo2Transformer._noise_mask(batch_size, hidden_states.shape[1], 0, num_image_tokens)
    for idx, block in enumerate(transformer.noise_refiner):
        hidden_states = block(hidden_states, image_freqs, t_noisy, t_clean, refiner_noise_mask)
        stages[f"refiner_{idx}"] = hidden_states

    num_gist_tokens = transformer.perceiver.gist_count(encoder_hidden_states.shape[2])
    gist = transformer.perceiver(encoder_hidden_states[:, 0], num_gist_tokens)
    gist_freqs = transformer.rope_embedder(Fibo2Transformer._coordinate_grid((num_gist_tokens, 1, 1), (1, 0, 0)))
    stages["gist"] = gist
    stages["gist_freqs"] = gist_freqs

    hidden_states = mx.concatenate([gist, hidden_states], axis=1)
    freqs_cis = mx.concatenate([gist_freqs, image_freqs], axis=0)
    noise_mask = Fibo2Transformer._noise_mask(batch_size, hidden_states.shape[1], num_gist_tokens, num_image_tokens)

    bundle_index = {layer_id: index + 1 for index, layer_id in enumerate(transformer.injection_layer_ids)}
    tap_layers = {0, 6, 14, 22, 30, 38, 43}
    for layer_id, block in enumerate(transformer.layers):
        text = encoder_hidden_states[:, bundle_index[layer_id]] if layer_id in bundle_index else None
        hidden_states = block(
            hidden_states,
            freqs_cis,
            t_noisy,
            t_clean,
            noise_mask,
            encoder_hidden_states=text,
        )
        if layer_id in tap_layers:
            stages[f"layer_{layer_id:02d}"] = hidden_states

    final_out = transformer.final_layer(
        hidden_states[:, num_gist_tokens : num_gist_tokens + num_image_tokens], t_noisy
    )
    stages["final_out"] = final_out
    out = final_out.reshape(batch_size, height_tokens, width_tokens, channels, transformer.patch_size, transformer.patch_size)
    out = out.transpose(0, 3, 1, 4, 2, 5).reshape(batch_size, channels, height, width)
    stages["out"] = out
    mx.eval(*stages.values())
    return out, stages


def decode_full_graph(vae, latents: mx.array) -> mx.array:
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.fibo2.latent_creator.fibo2_latent_creator import Fibo2LatentCreator

    prev = vae.decode_mode
    vae.decode_mode = VAEBlockDecoder.LEGACY
    try:
        dec = Fibo2LatentCreator.decode(vae, latents)
        mx.eval(dec)
        return dec
    finally:
        vae.decode_mode = prev


def capture_dev(dev_path: str, out: Path, meta: dict) -> None:
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.schedulers.flow_match_euler_discrete_scheduler import (
        FlowMatchEulerDiscreteScheduler,
    )
    from mflux.models.fibo2.latent_creator.fibo2_latent_creator import Fibo2LatentCreator
    from mflux.models.fibo2.model.fibo2_text_encoder.prompt_encoder import Fibo2PromptEncoder
    from mflux.models.fibo2.variants.txt2img.fibo2 import Fibo2

    print(f"[dev] loading {dev_path} (bf16, unquantized)")
    model = Fibo2(quantize=None, model_path=dev_path, model_config=ModelConfig.fibo2())

    # 1. Text conditioning: JSON caption, plain short description, default T2I negative
    print("[dev] text conditioning")
    for name, raw_prompt in [
        ("json", PROMPT_JSON),
        ("plain", PROMPT_PLAIN),
        ("neg_t2i", Fibo2PromptEncoder.TEXT_TO_IMAGE_NEGATIVE),
    ]:
        formatted = Fibo2PromptEncoder.format_prompt(raw_prompt)
        templated = Fibo2PromptEncoder.PROMPT_TEMPLATE.format(formatted)
        inputs = model.processor(
            [templated], images=None, return_tensors="np", truncation=True, max_length=Fibo2PromptEncoder.MAX_LENGTH
        )
        input_ids = mx.array(inputs["input_ids"])
        hs = model.text_encoder(input_ids, None, None)
        embeds = Fibo2PromptEncoder.encode_prompt(formatted, model.processor, model.text_encoder)
        mx.eval(embeds, *hs)

        tensors: dict[str, mx.array] = {
            "input_ids": input_ids.astype(mx.int32),
            "embeds": embeds,
        }
        for layer_idx in (0, 5, 9, 13, 20, 31, 35):
            tensors[f"hidden_{layer_idx}"] = hs[layer_idx]
        save(out / f"text_{name}.safetensors", tensors)
        meta[f"text_{name}"] = {
            "raw_prompt": raw_prompt,
            "formatted_prompt": formatted,
            "tokens": int(input_ids.shape[1]),
            "embeds_shape": list(embeds.shape),
            "dtype": str(embeds.dtype),
        }

    # 2. Scheduler + noise + transformer step 0 + 4-step Dev e2e (real CFG = 5.0)
    print("[dev] transformer stage-by-stage + e2e 512x512 (4 steps, CFG 5.0)")
    config = Config(
        model_config=model.model_config,
        num_inference_steps=DEV_STEPS,
        height=SIZE,
        width=SIZE,
        guidance=DEV_GUIDANCE,
        scheduler="flow_match_euler_discrete",
    )
    mu = FlowMatchEulerDiscreteScheduler._compute_linear_mu(config.image_seq_len)
    config.scheduler.set_mu(mu)

    formatted_json = Fibo2PromptEncoder.format_prompt(PROMPT_JSON)
    prompt_embeds = Fibo2PromptEncoder.encode_prompt(formatted_json, model.processor, model.text_encoder)
    neg_embeds = Fibo2PromptEncoder.encode_prompt(
        Fibo2PromptEncoder.TEXT_TO_IMAGE_NEGATIVE, model.processor, model.text_encoder
    )
    noise = Fibo2LatentCreator.create_noise(SEED, SIZE, SIZE)
    mx.eval(prompt_embeds, neg_embeds, noise, config.scheduler.sigmas)

    # Step-0 transformer trace (conditional pass)
    sigma0 = config.scheduler.sigmas[0:1]
    tr_out, tr_stages = run_transformer_traced(model.transformer, noise, sigma0, prompt_embeds, context_latents=None)
    direct_out = model.transformer(noise, sigma0, prompt_embeds, context_latents=None)
    mx.eval(direct_out)
    tr_diff = float(mx.max(mx.abs(tr_out.astype(mx.float32) - direct_out.astype(mx.float32))))
    assert tr_diff == 0.0, f"dev transformer trace mismatch: {tr_diff}"
    save(
        out / "transformer_dev_512_s0.safetensors",
        {
            "latents": noise,
            "sigma": sigma0,
            "encoder_hidden_states": prompt_embeds,
            **tr_stages,
        },
    )

    # 4-step e2e loop
    latents = noise
    e2e_tensors: dict[str, mx.array] = {
        "sigmas": config.scheduler.sigmas,
        "noise": noise,
    }
    for t in range(DEV_STEPS):
        sigma = config.scheduler.sigmas[t : t + 1]
        v_cond = model.transformer(latents, sigma, prompt_embeds, context_latents=[]).astype(mx.float32)
        v_uncond = model.transformer(latents, sigma, neg_embeds, context_latents=[]).astype(mx.float32)
        v = v_uncond + DEV_GUIDANCE * (v_cond - v_uncond)
        latents = config.scheduler.step(noise=v, timestep=t, latents=latents)
        mx.eval(v, latents)
        e2e_tensors[f"v_{t}"] = v
        e2e_tensors[f"latents_{t}"] = latents

    decoded_legacy = decode_full_graph(model.vae, latents)
    decoded_lowmem = Fibo2LatentCreator.decode(model.vae, latents)
    mx.eval(decoded_legacy, decoded_lowmem)
    e2e_tensors["decoded_legacy"] = decoded_legacy
    e2e_tensors["decoded"] = decoded_lowmem
    save(out / "e2e_dev_512x512.safetensors", e2e_tensors)

    # Mirror against Fibo2.generate_image
    gen = model.generate_image(
        seed=SEED,
        prompt=PROMPT_JSON,
        num_inference_steps=DEV_STEPS,
        height=SIZE,
        width=SIZE,
        guidance=DEV_GUIDANCE,
        render_text_images=False,
    )
    gen.image.save(out / "e2e_dev_512x512.png")
    img_from_lowmem = np.clip((np.array(decoded_lowmem.astype(mx.float32))[0].transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)
    img_from_lowmem_u8 = (img_from_lowmem * 255.0).round().astype(np.uint8)
    gen_u8 = np.array(gen.image)
    mirror_max_u8 = int(np.max(np.abs(img_from_lowmem_u8.astype(np.int32) - gen_u8.astype(np.int32))))
    print(f"  dev e2e mirror max_abs_u8 = {mirror_max_u8}")
    assert mirror_max_u8 <= 1, f"dev e2e mirror mismatch: {mirror_max_u8}"

    meta["dev_e2e"] = {
        "seed": SEED,
        "size": SIZE,
        "steps": DEV_STEPS,
        "guidance": DEV_GUIDANCE,
        "mu": mu,
        "image_seq_len": config.image_seq_len,
        "transformer_trace_diff": tr_diff,
        "mirror_max_abs_u8": mirror_max_u8,
        "peak_memory_gb": round(mx.get_peak_memory() / (1024**3), 3),
    }

    del model
    gc.collect()
    mx.clear_cache()


def capture_turbo_edit(turbo_path: str, out: Path, meta: dict) -> None:
    from mflux.models.common.config.config import Config
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.common.schedulers.flow_match_euler_discrete_scheduler import (
        FlowMatchEulerDiscreteScheduler,
    )
    from mflux.models.fibo2.latent_creator.fibo2_latent_creator import Fibo2LatentCreator
    from mflux.models.fibo2.model.fibo2_text_encoder.prompt_encoder import Fibo2PromptEncoder
    from mflux.models.fibo2.variants.edit.fibo2_edit import Fibo2Edit
    from mflux.models.fibo2.variants.edit.fibo2_edit_images import Fibo2EditImages

    print(f"[turbo-edit] loading {turbo_path} (bf16, unquantized)")
    mx.reset_peak_memory()
    model = Fibo2Edit(quantize=None, model_path=turbo_path, model_config=ModelConfig.fibo2_edit_turbo())

    images, text_encoder_images, (width, height) = Fibo2EditImages.prepare([REF_LANDSCAPE], SIZE, SIZE, None)
    assert (width, height) == (SIZE, SIZE)

    edit_prompt_str = Fibo2PromptEncoder.edit_prompt(PROMPT_EDIT, len(images), text_images=False)
    templated = Fibo2PromptEncoder.PROMPT_TEMPLATE.format(edit_prompt_str)
    inputs = model.processor(
        [templated],
        images=text_encoder_images,
        return_tensors="np",
        truncation=True,
        max_length=Fibo2PromptEncoder.MAX_LENGTH,
    )
    input_ids = mx.array(inputs["input_ids"])
    pixel_values = mx.array(inputs["pixel_values"])
    image_grid_thw = mx.array(inputs["image_grid_thw"])
    prompt_embeds = Fibo2PromptEncoder.encode_prompt(
        edit_prompt_str, model.processor, model.text_encoder, text_encoder_images
    )
    context_latents = [Fibo2LatentCreator.encode_image(model.vae, img) for img in images]
    mx.eval(prompt_embeds, *context_latents)

    save(
        out / "edit_cond_1ref.safetensors",
        {
            "ref_crop_0": np.array(images[0], dtype=np.uint8).astype(np.float32),
            "ref_te_0": np.array(text_encoder_images[0], dtype=np.uint8).astype(np.float32),
            "input_ids": input_ids.astype(mx.int32),
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw.astype(mx.int32),
            "prompt_embeds": prompt_embeds,
            "context_latent_0": context_latents[0],
        },
    )

    config = Config(
        model_config=model.model_config,
        num_inference_steps=TURBO_STEPS,
        height=SIZE,
        width=SIZE,
        guidance=TURBO_GUIDANCE,
        scheduler="flow_match_euler_discrete",
    )
    mu = FlowMatchEulerDiscreteScheduler._compute_linear_mu(config.image_seq_len)
    config.scheduler.set_mu(mu)

    noise = Fibo2LatentCreator.create_noise(SEED, SIZE, SIZE)
    mx.eval(noise, config.scheduler.sigmas)

    # Step-0 transformer trace with 1 reference
    sigma0 = config.scheduler.sigmas[0:1]
    tr_out, tr_stages = run_transformer_traced(
        model.transformer, noise, sigma0, prompt_embeds, context_latents=context_latents
    )
    direct_out = model.transformer(noise, sigma0, prompt_embeds, context_latents=context_latents)
    mx.eval(direct_out)
    tr_diff = float(mx.max(mx.abs(tr_out.astype(mx.float32) - direct_out.astype(mx.float32))))
    assert tr_diff == 0.0, f"turbo edit transformer trace mismatch: {tr_diff}"
    save(
        out / "transformer_turbo_edit_512_s0.safetensors",
        {
            "latents": noise,
            "sigma": sigma0,
            "encoder_hidden_states": prompt_embeds,
            "context_latent_0": context_latents[0],
            **tr_stages,
        },
    )

    # 4-step Turbo edit loop (no CFG)
    latents = noise
    e2e_tensors: dict[str, mx.array] = {
        "sigmas": config.scheduler.sigmas,
        "noise": noise,
    }
    for t in range(TURBO_STEPS):
        sigma = config.scheduler.sigmas[t : t + 1]
        v = model.transformer(latents, sigma, prompt_embeds, context_latents=context_latents).astype(mx.float32)
        latents = config.scheduler.step(noise=v, timestep=t, latents=latents)
        mx.eval(v, latents)
        e2e_tensors[f"v_{t}"] = v
        e2e_tensors[f"latents_{t}"] = latents

    decoded_legacy = decode_full_graph(model.vae, latents)
    decoded_lowmem = Fibo2LatentCreator.decode(model.vae, latents)
    mx.eval(decoded_legacy, decoded_lowmem)
    e2e_tensors["decoded_legacy"] = decoded_legacy
    e2e_tensors["decoded"] = decoded_lowmem
    save(out / "e2e_turbo_edit_512x512.safetensors", e2e_tensors)

    gen = model.generate_image(
        seed=SEED,
        prompt=PROMPT_EDIT,
        image_paths=[REF_LANDSCAPE],
        num_inference_steps=TURBO_STEPS,
        height=SIZE,
        width=SIZE,
        guidance=TURBO_GUIDANCE,
        render_text_images=False,
    )
    gen.image.save(out / "e2e_turbo_edit_512x512.png")
    img_from_lowmem = np.clip((np.array(decoded_lowmem.astype(mx.float32))[0].transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0)
    img_from_lowmem_u8 = (img_from_lowmem * 255.0).round().astype(np.uint8)
    gen_u8 = np.array(gen.image)
    mirror_max_u8 = int(np.max(np.abs(img_from_lowmem_u8.astype(np.int32) - gen_u8.astype(np.int32))))
    print(f"  turbo edit e2e mirror max_abs_u8 = {mirror_max_u8}")
    assert mirror_max_u8 <= 1, f"turbo edit e2e mirror mismatch: {mirror_max_u8}"

    meta["turbo_edit_e2e"] = {
        "seed": SEED,
        "size": SIZE,
        "steps": TURBO_STEPS,
        "guidance": TURBO_GUIDANCE,
        "mu": mu,
        "ref_image": str(REF_LANDSCAPE),
        "raw_prompt": PROMPT_EDIT,
        "edit_prompt": edit_prompt_str,
        "transformer_trace_diff": tr_diff,
        "mirror_max_abs_u8": mirror_max_u8,
        "peak_memory_gb": round(mx.get_peak_memory() / (1024**3), 3),
    }

    del model
    gc.collect()
    mx.clear_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--dev-path", default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_DEV_REL)
    parser.add_argument("--turbo-path", default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_TURBO_REL)
    args = parser.parse_args()
    if args.dev_path is None:
        args.dev_path = _dev_data(DEFAULT_DEV_REL)
    if args.turbo_path is None:
        args.turbo_path = _dev_data(DEFAULT_TURBO_REL)

    t0 = time.time()
    exact_rope.install()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta: dict = {
        "mlx_version": importlib.metadata.version("mlx"),
        "mflux_version": importlib.metadata.version("mflux"),
        "weights_dtype": "mlx.core.bfloat16",
        "dev_path": args.dev_path,
        "turbo_path": args.turbo_path,
    }

    capture_dev(args.dev_path, out, meta)
    capture_turbo_edit(args.turbo_path, out, meta)

    meta["elapsed_seconds"] = round(time.time() - t0, 2)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[done] wrote goldens to {out} in {meta['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
