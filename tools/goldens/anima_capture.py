"""Dump Anima (Aesthetic v1.1 + Turbo v1.0) goldens from QDS's MLX port (`tools/goldens/reference/qds/anima/`).

Dev tooling only: never shipped. Run with the goldens virtualenv (mflux 0.19 on MLX core 0.32.4)
and `PYTHONPATH=tools/goldens/reference`:

    MLX_CONV_WINOGRAD=0 PYTHONPATH=tools/goldens/reference HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" \
        build/goldens-venv/bin/python tools/goldens/anima_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/anima

Every tensor is written as float32 (or int32 for token ids / masks) safetensors, copied with
`np.array(..., copy=True)` and `np.ascontiguousarray(...)`. Runtime dtypes and versions are
recorded in `meta.json`. Models are loaded unquantized (`quantize=None`, bf16).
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
from mflux.models.common.config.config import Config
from mflux.models.common.latent_creator.latent_creator import LatentCreator
from mflux.utils.image_util import ImageUtil
from qds.anima import config as anima_config
from qds.anima.latent_creator import AnimaLatentCreator
from qds.anima.model import Anima

def _dev_data(sub: str) -> str:
    """`$QUANTUM_DEV_DATA/<sub>`: the root of the developer data (goldens, upstream checkpoints, converted models)."""
    import os
    import sys

    root = os.environ.get("QUANTUM_DEV_DATA")
    if not root:
        sys.exit("QUANTUM_DEV_DATA is not set: set it to the folder that holds the developer data "
                 f"(this tool needs {sub!r} below it), or pass the path explicitly")
    return os.path.join(root, sub)


DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "img2img_512.png"

DEFAULT_MAIN_REL = (
    "AI Models/Diffusion/hub/models--circlestone-labs--Anima/"
    "snapshots/6e0b2da2112573380abfb6a1435a60a994b254f2"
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
WIDTH = 512
HEIGHT = 512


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


def part_scheduler_and_noise(out: Path, meta: dict) -> None:
    print("[scheduler & noise]")
    tensors: dict[str, mx.array] = {}
    for steps in (10, 30):
        cfg = Config(
            model_config=anima_config.anima_model_config(),
            num_inference_steps=steps,
            height=HEIGHT,
            width=WIDTH,
            guidance=1.0,
            scheduler="flow_match_euler_discrete",
        )
        cfg.scheduler.set_mu(math.log(anima_config.SIGMA_SHIFT))
        sigmas = cfg.scheduler.sigmas
        timesteps = cfg.scheduler.timesteps
        mx.eval(sigmas, timesteps)
        tensors[f"sigmas_{steps}"] = sigmas
        tensors[f"timesteps_{steps}"] = timesteps

    noise = AnimaLatentCreator.create_noise(SEED, HEIGHT, WIDTH)
    mx.eval(noise)
    tensors["noise_512"] = noise

    save(out / "scheduler_noise.safetensors", tensors)
    meta["scheduler_noise"] = {
        "sigma_shift": anima_config.SIGMA_SHIFT,
        "seed": SEED,
        "width": WIDTH,
        "height": HEIGHT,
        "noise_shape": list(noise.shape),
        "noise_dtype": str(noise.dtype),
    }


def part_text(model: Anima, out: Path, meta: dict) -> None:
    print("[text]")
    for name, prompt in PROMPTS.items():
        qwen_ids, qwen_mask = model._tokenize("qwen3", prompt)
        t5_ids, t5_mask = model._tokenize("t5", prompt)

        hidden_normed, hidden_list = model.text_encoder(
            input_ids=qwen_ids,
            attention_mask=qwen_mask,
            output_hidden_states=True,
        )
        hidden_masked = hidden_normed * qwen_mask.astype(hidden_normed.dtype)[..., None]

        # Mirror adapter stage-by-stage.
        tc = model.text_conditioner
        from qds.anima.conditioner import _attention_mask, _rope_tables

        h = tc.embed(t5_ids).astype(hidden_masked.dtype)
        dtype = h.dtype
        rope = _rope_tables(h.shape[1], tc.head_dim, dtype=dtype)
        source_rope = _rope_tables(hidden_masked.shape[1], tc.head_dim, dtype=dtype)
        target_mask = _attention_mask(t5_mask, dtype)
        source_mask = _attention_mask(qwen_mask, dtype)
        adapter_embed = h

        adapter_blocks: dict[int, mx.array] = {}
        for idx, block in enumerate(tc.blocks):
            h = block(h, hidden_masked, rope, source_rope, target_mask, source_mask)
            if idx in (0, len(tc.blocks) - 1):
                adapter_blocks[idx] = h

        h = tc.norm(tc.out_proj(h))
        h = h * t5_mask.astype(h.dtype)[..., None]
        pad = tc.min_sequence_length - h.shape[1]
        if pad > 0:
            h = mx.pad(h, [(0, 0), (0, pad), (0, 0)])

        direct = model._condition(prompt)
        mx.eval(
            qwen_ids,
            qwen_mask,
            t5_ids,
            t5_mask,
            hidden_normed,
            hidden_masked,
            adapter_embed,
            h,
            direct,
            *adapter_blocks.values(),
        )
        diff = float(mx.max(mx.abs(h.astype(mx.float32) - direct.astype(mx.float32))).item())
        assert diff == 0.0, f"text conditioning mirror mismatch for {name}: {diff}"

        tensors: dict[str, mx.array] = {
            "qwen_input_ids": qwen_ids.astype(mx.int32),
            "qwen_attention_mask": qwen_mask.astype(mx.int32),
            "t5_input_ids": t5_ids.astype(mx.int32),
            "t5_attention_mask": t5_mask.astype(mx.int32),
            "qwen_hidden_0": hidden_list[0],
            "qwen_hidden_14": hidden_list[14],
            "qwen_hidden_28": hidden_list[28],
            "qwen_hidden_normed": hidden_normed,
            "qwen_hidden_masked": hidden_masked,
            "adapter_embed": adapter_embed,
            "adapter_block_0": adapter_blocks[0],
            "adapter_block_5": adapter_blocks[5],
            "prompt_embeds": direct,
        }
        save(out / f"text_{name}.safetensors", tensors)
        meta[f"text_{name}"] = {
            "prompt": prompt,
            "qwen_tokens": int(qwen_ids.shape[1]),
            "t5_tokens": int(t5_ids.shape[1]),
            "embeds_shape": list(direct.shape),
            "dtype": str(direct.dtype),
            "mirror_max_abs_diff": diff,
        }


def run_transformer_stages(
    model: Anima,
    latents: mx.array,
    sigma: mx.array,
    embeds: mx.array,
) -> dict[str, mx.array]:
    tr = model.transformer
    hidden_states = mx.expand_dims(latents, axis=2)
    timestep = mx.array([sigma], dtype=mx.float32).reshape(1)

    b, _, num_frames, height, width = hidden_states.shape
    if tr.concat_padding_mask:
        padding_mask = mx.zeros((b, 1, num_frames, height, width), dtype=hidden_states.dtype)
        hs_in = mx.concatenate([hidden_states, padding_mask], axis=1)
    else:
        hs_in = hidden_states

    rotary_emb = tr.rope(num_frames, height, width)
    cos, sin = (v[None, None, :, :].astype(hs_in.dtype) for v in rotary_emb)

    p_t, p_h, p_w = tr.patch_size
    post_t, post_h, post_w = num_frames // p_t, height // p_h, width // p_w

    x = tr.patch_embed(hs_in).reshape(b, post_t * post_h * post_w, -1)
    patch_out = x
    temb, embedded_timestep = tr.time_embed(timestep, x.dtype)

    taps: dict[str, mx.array] = {
        "latents_in": latents,
        "sigma": timestep,
        "encoder_hidden_states": embeds,
        "patch_embed": patch_out,
        "cos": cos,
        "sin": sin,
        "temb": temb,
        "embedded_timestep": embedded_timestep,
    }

    keep_blocks = {0, 1, 14, len(tr.transformer_blocks) - 1}
    for idx, block in enumerate(tr.transformer_blocks):
        x = block(x, embeds, embedded_timestep, temb, (cos, sin))
        if idx in keep_blocks:
            taps[f"block_{idx:02d}"] = x

    normed = tr.norm_out(x, embedded_timestep, temb)
    taps["norm_out"] = normed
    x = tr.proj_out(normed)
    x = x.reshape(b, post_t * post_h * post_w, p_h, p_w, p_t, tr.out_channels)
    x = x.reshape(b, post_t, post_h, post_w, p_h, p_w, p_t, tr.out_channels)
    x = x.transpose(0, 7, 1, 6, 2, 4, 3, 5)
    x = x.reshape(b, tr.out_channels, post_t * p_t, post_h * p_h, post_w * p_w)
    out = mx.squeeze(x, axis=2)
    taps["out"] = out

    direct = model._predict(latents, sigma, embeds)
    mx.eval(*taps.values(), direct)
    diff = float(mx.max(mx.abs(out.astype(mx.float32) - direct.astype(mx.float32))).item())
    assert diff == 0.0, f"transformer mirror mismatch: {diff}"
    return taps


def part_variant(
    variant: str,
    model: Anima,
    out: Path,
    meta: dict,
    *,
    prompt: str,
    negative_prompt: str | None,
    steps: int,
    guidance: float,
    capture_transformer_steps: list[int],
) -> None:
    print(f"[variant: {variant}] steps={steps}, guidance={guidance}, neg={negative_prompt is not None}")
    cfg = Config(
        model_config=model.model_config,
        num_inference_steps=steps,
        height=HEIGHT,
        width=WIDTH,
        guidance=guidance,
        scheduler="flow_match_euler_discrete",
    )
    cfg.scheduler.set_mu(math.log(anima_config.SIGMA_SHIFT))

    embeds, negative_embeds = model._encode_prompts(prompt, negative_prompt, guidance)
    latents = AnimaLatentCreator.create_noise(SEED, HEIGHT, WIDTH)
    mx.eval(latents, embeds)
    if negative_embeds is not None:
        mx.eval(negative_embeds)

    e2e_tensors: dict[str, mx.array] = {
        "noise": latents,
        "sigmas": cfg.scheduler.sigmas,
        "timesteps": cfg.scheduler.timesteps,
    }

    for t in range(steps):
        sigma = cfg.scheduler.sigmas[t]
        if t in capture_transformer_steps:
            taps = run_transformer_stages(model, latents, sigma, embeds)
            save(out / f"transformer_{variant}_512_s{t}.safetensors", taps)
            meta[f"transformer_{variant}_512_s{t}"] = {
                "variant": variant,
                "step": t,
                "sigma": float(sigma.item()),
                "out_shape": list(taps["out"].shape),
                "dtype": str(taps["out"].dtype),
            }

        noise = model._predict(latents, sigma, embeds)
        if negative_embeds is not None:
            uncond = model._predict(latents, sigma, negative_embeds)
            noise = uncond + guidance * (noise - uncond)
        latents = cfg.scheduler.step(noise=noise, timestep=t, latents=latents)
        mx.eval(latents)
        e2e_tensors[f"latents_{t}"] = latents

    decoded = model.vae.decode(latents)
    mx.eval(decoded)
    e2e_tensors["decoded"] = decoded

    # Assert mirror loop matches Anima.generate_image pixel-for-pixel.
    gen = model.generate_image(
        seed=SEED,
        prompt=prompt,
        num_inference_steps=steps,
        height=HEIGHT,
        width=WIDTH,
        guidance=guidance,
        negative_prompt=negative_prompt,
    )
    from mflux.utils.image_util import ImageUtil

    mirror_img = ImageUtil.to_image(
        decoded_latents=decoded,
        config=cfg,
        seed=SEED,
        prompt=prompt,
        negative_prompt=negative_prompt,
        quantization=model.bits,
        generation_time=0.0,
    ).image
    gen_arr = np.array(gen.image)
    mir_arr = np.array(mirror_img)
    max_abs_u8 = int(np.max(np.abs(gen_arr.astype(np.int32) - mir_arr.astype(np.int32))))
    assert max_abs_u8 == 0, f"e2e mirror mismatch for {variant}: max_abs_u8={max_abs_u8}"
    print(f"  e2e mirror check ({variant}) vs Anima.generate_image: max_abs_u8={max_abs_u8}")

    save(out / f"e2e_{variant}_512x512.safetensors", e2e_tensors)
    gen.image.save(out / f"e2e_{variant}_512x512.png")
    meta[f"e2e_{variant}_512x512"] = {
        "variant": variant,
        "weight_file": model.weight_file,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": SEED,
        "width": WIDTH,
        "height": HEIGHT,
        "steps": steps,
        "guidance": guidance,
        "decoded_shape": list(decoded.shape),
        "decoded_dtype": str(decoded.dtype),
        "mirror_max_abs_u8": max_abs_u8,
    }


def part_img2img_variant(
    variant: str,
    model: Anima,
    out: Path,
    meta: dict,
    *,
    fixture_path: Path,
    prompt: str,
    negative_prompt: str | None,
    steps: int,
    guidance: float,
) -> None:
    print(f"[img2img: {variant}] fixture={fixture_path} steps={steps} guidance={guidance}")
    assert fixture_path.is_file(), f"img2img fixture not found: {fixture_path}"

    embeds, negative_embeds = model._encode_prompts(prompt, negative_prompt, guidance)
    image = ImageUtil.to_array(
        ImageUtil.scale_to_dimensions(
            ImageUtil.load_image(fixture_path).convert("RGB"),
            WIDTH,
            HEIGHT,
        )
    )
    clean_latents = model.vae.encode(image)
    if clean_latents.ndim == 5:
        clean_latents = mx.squeeze(clean_latents, axis=2)
    pure_noise = AnimaLatentCreator.create_noise(SEED, HEIGHT, WIDTH)
    mx.eval(embeds, clean_latents, pure_noise)
    if negative_embeds is not None:
        mx.eval(negative_embeds)

    for strength, tag in ((0.4, "s04"), (0.7, "s07")):
        name = f"img2img_{variant}_{WIDTH}x{HEIGHT}_{tag}"
        print(f"  [{name}] strength={strength}")
        cfg = Config(
            model_config=model.model_config,
            num_inference_steps=steps,
            height=HEIGHT,
            width=WIDTH,
            guidance=guidance,
            image_path=fixture_path,
            image_strength=strength,
            scheduler="flow_match_euler_discrete",
        )
        cfg.scheduler.set_mu(math.log(anima_config.SIGMA_SHIFT))
        init_idx = cfg.init_time_step
        sigma_init = cfg.scheduler.sigmas[init_idx]
        init_latents = LatentCreator.add_noise_by_interpolation(
            clean=clean_latents,
            noise=pure_noise,
            sigma=sigma_init,
        )
        prep_ref = model._prepare_latents(seed=SEED, config=cfg)
        mx.eval(cfg.scheduler.sigmas, cfg.scheduler.timesteps, init_latents, prep_ref)
        prep_diff = float(mx.max(mx.abs(init_latents.astype(mx.float32) - prep_ref.astype(mx.float32))).item())
        assert prep_diff == 0.0, f"anima _prepare_latents mirror mismatch ({variant}, {strength}): {prep_diff}"

        latents = init_latents
        tensors: dict[str, mx.array | np.ndarray] = {
            "sigmas": cfg.scheduler.sigmas,
            "timesteps": cfg.scheduler.timesteps,
            "init_time_step": np.array([init_idx], dtype=np.int32),
            "clean_latents": clean_latents,
            "pure_noise": pure_noise,
            "init_latents": init_latents,
        }

        for t in range(init_idx, steps):
            sigma = cfg.scheduler.sigmas[t]
            noise = model._predict(latents, sigma, embeds)
            if negative_embeds is not None:
                uncond = model._predict(latents, sigma, negative_embeds)
                noise = uncond + guidance * (noise - uncond)
            latents = cfg.scheduler.step(noise=noise, timestep=t, latents=latents)
            mx.eval(latents)
            tensors[f"latents_{t}"] = latents

        decoded = model.vae.decode(latents)
        mx.eval(decoded)
        tensors["decoded"] = decoded

        gen = model.generate_image(
            seed=SEED,
            prompt=prompt,
            num_inference_steps=steps,
            height=HEIGHT,
            width=WIDTH,
            guidance=guidance,
            negative_prompt=negative_prompt,
            image_path=fixture_path,
            image_strength=strength,
        )
        mirror_img = ImageUtil.to_image(
            decoded_latents=decoded,
            config=cfg,
            seed=SEED,
            prompt=prompt,
            negative_prompt=negative_prompt,
            quantization=model.bits,
            image_path=cfg.image_path,
            image_strength=cfg.image_strength,
            generation_time=0.0,
        ).image
        gen_arr = np.array(gen.image)
        mir_arr = np.array(mirror_img)
        max_abs_u8 = int(np.max(np.abs(gen_arr.astype(np.int32) - mir_arr.astype(np.int32))))
        assert max_abs_u8 == 0, f"img2img mirror mismatch for {name}: max_abs_u8={max_abs_u8}"
        print(f"    init_time_step={init_idx} actual_steps={steps - init_idx} mirror max_abs_u8={max_abs_u8}")

        save(out / f"{name}.safetensors", tensors)
        gen.image.save(out / f"{name}.png")
        meta[name] = {
            "variant": variant,
            "weight_file": model.weight_file,
            "fixture": str(fixture_path),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": SEED,
            "width": WIDTH,
            "height": HEIGHT,
            "steps": steps,
            "strength": strength,
            "init_time_step": init_idx,
            "actual_steps": steps - init_idx,
            "sigma_init": float(sigma_init.item()),
            "guidance": guidance,
            "decoded_shape": list(decoded.shape),
            "decoded_dtype": str(decoded.dtype),
            "mirror_max_abs_u8": max_abs_u8,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_MAIN_REL)
    parser.add_argument("--part", default="all", choices=["scheduler", "text", "e2e", "img2img", "all"])
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    args = parser.parse_args()
    if args.model_path is None:
        args.model_path = _dev_data(DEFAULT_MAIN_REL)

    args.out.mkdir(parents=True, exist_ok=True)
    exact_rope.install()

    import mflux

    meta_path = args.out / "meta.json"
    meta: dict = json.loads(meta_path.read_text()) if (args.part != "all" and meta_path.exists()) else {}
    meta.update({
        "mlx_version": mx.__version__,
        "mflux_version": getattr(mflux, "__version__", "unknown"),
        "exact_rope": True,
        "model_path": args.model_path,
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })

    run_scheduler = args.part in ("all", "scheduler")
    run_text = args.part in ("all", "text")
    run_e2e = args.part in ("all", "e2e")
    run_img2img = args.part in ("all", "img2img")

    if run_scheduler:
        part_scheduler_and_noise(args.out, meta)

    if run_text or run_e2e or run_img2img:
        print("Loading Anima Turbo (bf16, quantize=None)...")
        mx.reset_peak_memory()
        turbo = Anima(
            quantize=None,
            model_path=args.model_path,
            model_config=anima_config.anima_turbo_model_config(),
            weight_file=anima_config.TURBO_WEIGHT_FILE,
        )
        meta["weights_dtype"] = str(turbo.transformer.patch_embed.proj.weight.dtype)

        if run_text:
            part_text(turbo, args.out, meta)
        if run_e2e:
            part_variant(
                "turbo",
                turbo,
                args.out,
                meta,
                prompt=PROMPTS["p_long"],
                negative_prompt=None,
                steps=10,
                guidance=1.0,
                capture_transformer_steps=[0, 4],
            )
        if run_img2img:
            part_img2img_variant(
                "turbo",
                turbo,
                args.out,
                meta,
                fixture_path=args.fixture,
                prompt=PROMPTS["p_long"],
                negative_prompt=None,
                steps=10,
                guidance=1.0,
            )
        meta["turbo_peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 3)
        del turbo
        mx.clear_cache()

    if run_e2e or run_img2img:
        print("Loading Anima Aesthetic (bf16, quantize=None)...")
        mx.reset_peak_memory()
        aesthetic = Anima(
            quantize=None,
            model_path=args.model_path,
            model_config=anima_config.anima_model_config(),
            weight_file=anima_config.AESTHETIC_WEIGHT_FILE,
        )
        if run_e2e:
            part_variant(
                "aesthetic",
                aesthetic,
                args.out,
                meta,
                prompt=PROMPTS["p_long"],
                negative_prompt=PROMPTS["p_neg"],
                steps=30,
                guidance=4.5,
                capture_transformer_steps=[0],
            )
        if run_img2img:
            part_img2img_variant(
                "aesthetic",
                aesthetic,
                args.out,
                meta,
                fixture_path=args.fixture,
                prompt=PROMPTS["p_long"],
                negative_prompt=PROMPTS["p_neg"],
                steps=30,
                guidance=4.5,
            )
        meta["aesthetic_peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 3)
        del aesthetic
        mx.clear_cache()

    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done. Wrote meta.json to {meta_path}")


if __name__ == "__main__":
    main()
