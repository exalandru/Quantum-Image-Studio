"""Dump MOSS-Image-SFT goldens from mflux 0.24.0 (ground truth of the Swift port).

Dev tooling only: never shipped. Run with `build/goldens-venv-mflux024` (mflux 0.24.0 on MLX core
0.32.4, the core mlx-swift 0.33.0 embeds):

    MLX_CONV_WINOGRAD=0 HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" \
        build/goldens-venv-mflux024/bin/python tools/goldens/moss_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/moss

Every tensor is written as float32 (or int32) safetensors with explicit host copies.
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
    "models--OpenMOSS-Team--MOSS-Image-SFT/snapshots/"
    "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
)

PROMPTS = {
    "p_short": "a red fox asleep in the snow",
    "p_long": (
        'A wide view of a cozy Kyoto tea shop at dusk with warm paper lanterns. '
        'A wooden signboard above the doorway reads "MOSS TEA" in crisp English lettering '
        'beside traditional Chinese calligraphy reading "青苔茶室", soft rain reflections on stone.'
    ),
    "p_empty": "",
}

SEED = 42
STEPS = 6
GUIDANCE = 3.0
UNCOND_SKIP_LAYERS = (22,)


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


def decoded_to_rgb_u8(decoded: mx.array) -> np.ndarray:
    img = mx.clip(decoded[0].astype(mx.float32) * 0.5 + 0.5, 0.0, 1.0)
    arr = np.array(img.transpose(1, 2, 0), copy=True)
    return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def part_text(model, out: Path, meta: dict) -> None:
    from mflux.models.moss_image.model.moss_image_text_encoder.moss_image_prompt_encoder import (
        MOSSImagePromptEncoder,
    )

    print("[text]")
    tok = model.tokenizers["qwen3_5"]
    te = model.text_encoder
    tap_layers = (0, 1, 3, 4, 7, 15, 23, 31)

    for name, prompt in PROMPTS.items():
        tokens = tok.tokenize(prompt, keep_empty=True)
        input_ids = tokens.input_ids

        # Mirror forward pass to tap intermediate hidden states after embed and selected layers.
        h = te.embed_tokens(input_ids)
        rec: dict[str, mx.array] = {
            "input_ids": input_ids.astype(mx.int32),
            "embed": h,
        }
        for i, layer in enumerate(te.layers):
            h = layer(h)
            if i in tap_layers:
                rec[f"layer_{i:02d}"] = h
        embeds = te.norm(h)
        rec["embeds"] = embeds

        ref_embeds = MOSSImagePromptEncoder.encode(prompt, tok, te)
        mx.eval(embeds, ref_embeds)
        diff = float(mx.max(mx.abs(embeds.astype(mx.float32) - ref_embeds.astype(mx.float32))))
        assert diff == 0.0, f"text mirror mismatch for {name}: {diff}"

        save(out / f"text_{name}.safetensors", rec)
        meta[f"text_{name}"] = {
            "prompt": prompt,
            "tokens": int(input_ids.shape[1]),
            "embeds_shape": list(embeds.shape),
            "dtype": str(embeds.dtype),
            "mirror_max_abs_diff": diff,
        }


def run_transformer_stages(
    tr,
    latents: mx.array,
    timestep: float,
    encoder_hidden_states: mx.array,
    skip_layers: frozenset[int],
    prefix: str,
) -> tuple[dict[str, mx.array], mx.array]:
    batch, channels, height, width = latents.shape
    modulation, head = tr._modulation(timestep, batch)
    video = latents.reshape(batch, channels, height * width).transpose(0, 2, 1)
    video = tr.video_embedder(video.astype(modulation.dtype))
    rope = tr.rope(height, width, encoder_hidden_states.shape[1], dtype=video.dtype)
    text = tr.text_embedder(encoder_hidden_states, rope[:, height * width :])

    rec: dict[str, mx.array] = {
        f"{prefix}_modulation": modulation,
        f"{prefix}_head": head,
        f"{prefix}_video_in": video,
        f"{prefix}_rope": rope,
        f"{prefix}_text_in": text,
    }

    x = mx.concatenate([video, text], axis=1)
    tap_layers = (0, 1, 21, 22, 23, 41)
    for index, layer in enumerate(tr.layers):
        if index not in skip_layers:
            x = layer(x, rope, modulation)
        if index in tap_layers:
            rec[f"{prefix}_layer_{index:02d}"] = x

    x = tr.final_norm_video(x[:, : height * width])
    x = x * (1 + head[:, 1:2]) + head[:, 0:1]
    rec[f"{prefix}_final_norm"] = x
    x = tr.final_linear_video(x)
    out = x.transpose(0, 2, 1).reshape(batch, channels, height, width)
    rec[f"{prefix}_out"] = out
    return rec, out


def part_transformer(model, out: Path, meta: dict, size: int = 512) -> None:
    from mflux.models.moss_image.latent_creator.moss_image_latent_creator import MOSSImageLatentCreator
    from mflux.models.moss_image.model.moss_image_scheduler.moss_image_scheduler import MOSSImageScheduler

    print(f"[transformer {size}]")
    tr = model.transformer
    pos = model._encode_prompt(PROMPTS["p_long"])
    neg = model._encode_prompt(PROMPTS["p_empty"])
    latents = MOSSImageLatentCreator.create_noise(seed=SEED, height=size, width=size)
    sigmas = MOSSImageScheduler.compute_sigmas(STEPS)
    timestep = float(sigmas[0].item()) * MOSSImageScheduler.NUM_TRAIN_TIMESTEPS

    rec: dict[str, mx.array] = {
        "latents": latents,
        "pos_embeds": pos,
        "neg_embeds": neg,
        "timestep": mx.array([timestep], dtype=mx.float32),
    }

    pos_rec, pos_out = run_transformer_stages(tr, latents, timestep, pos, frozenset(), "pos")
    neg_rec, neg_out = run_transformer_stages(tr, latents, timestep, neg, frozenset(UNCOND_SKIP_LAYERS), "neg")
    rec.update(pos_rec)
    rec.update(neg_rec)

    ref_pos = tr(latents, timestep, pos)
    ref_neg = tr(latents, timestep, neg, skip_layers=frozenset(UNCOND_SKIP_LAYERS))
    mx.eval(pos_out, neg_out, ref_pos, ref_neg)
    d_pos = float(mx.max(mx.abs(pos_out.astype(mx.float32) - ref_pos.astype(mx.float32))))
    d_neg = float(mx.max(mx.abs(neg_out.astype(mx.float32) - ref_neg.astype(mx.float32))))
    assert d_pos == 0.0, f"transformer pos mirror mismatch: {d_pos}"
    assert d_neg == 0.0, f"transformer neg mirror mismatch: {d_neg}"

    save(out / f"transformer_{size}_s0.safetensors", rec)
    meta[f"transformer_{size}_s0"] = {
        "size": size,
        "timestep": timestep,
        "uncond_skip_layers": list(UNCOND_SKIP_LAYERS),
        "pos_mirror_max_abs": d_pos,
        "neg_mirror_max_abs": d_neg,
    }


def part_e2e(model, out: Path, meta: dict, w: int = 512, h: int = 512) -> None:
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.moss_image.latent_creator.moss_image_latent_creator import MOSSImageLatentCreator
    from mflux.models.moss_image.model.moss_image_scheduler.moss_image_scheduler import MOSSImageScheduler

    print(f"[e2e {w}x{h} steps={STEPS}]")
    prompt = PROMPTS["p_long"]
    neg_prompt = PROMPTS["p_empty"]
    skip_layers = frozenset(UNCOND_SKIP_LAYERS)

    pos = model._encode_prompt(prompt)
    neg = model._encode_prompt(neg_prompt)
    latents = MOSSImageLatentCreator.create_noise(seed=SEED, height=h, width=w)
    sigmas = MOSSImageScheduler.compute_sigmas(STEPS)
    timesteps = sigmas[:-1] * MOSSImageScheduler.NUM_TRAIN_TIMESTEPS
    timesteps_list = timesteps.tolist()

    # Also capture the default 50-step schedule for schedule parity coverage.
    sigmas_50 = MOSSImageScheduler.compute_sigmas(50)
    sigmas_218 = MOSSImageScheduler.compute_sigmas(218)

    rec: dict[str, mx.array] = {
        "sigmas": sigmas,
        "timesteps": timesteps,
        "sigmas_50": sigmas_50,
        "sigmas_218": sigmas_218,
        "noise": latents,
        "pos_embeds": pos,
        "neg_embeds": neg,
    }

    t0 = time.perf_counter()
    for t in range(STEPS):
        noise = model._predict(latents, timesteps_list[t], pos, neg, GUIDANCE, skip_layers)
        dt = sigmas[t + 1] - sigmas[t]
        latents = latents.astype(mx.float32) + noise.astype(mx.float32) * dt
        mx.eval(noise, latents)
        rec[f"v_{t}"] = noise
        rec[f"latents_{t}"] = latents
    denoise_s = time.perf_counter() - t0

    decoded = model.vae.decode_packed_latents(latents.astype(ModelConfig.precision), tiling_config=None)
    prev_mode = model.vae.decode_mode
    model.vae.decode_mode = model.vae.DECODE_LEGACY
    decoded_legacy = model.vae.decode_packed_latents(latents.astype(ModelConfig.precision), tiling_config=None)
    model.vae.decode_mode = prev_mode
    mx.eval(decoded, decoded_legacy)

    rec["decoded"] = decoded
    rec["decoded_legacy"] = decoded_legacy
    save(out / f"e2e_{w}x{h}.safetensors", rec)

    mine_u8 = decoded_to_rgb_u8(decoded)
    Image.fromarray(mine_u8).save(out / f"e2e_{w}x{h}.png")

    print("[check generate_image]")
    img = model.generate_image(
        seed=SEED,
        prompt=prompt,
        num_inference_steps=STEPS,
        height=h,
        width=w,
        guidance=GUIDANCE,
        negative_prompt=neg_prompt,
        uncond_skip_layers=UNCOND_SKIP_LAYERS,
    )
    ref_u8 = np.asarray(img.image.convert("RGB"), dtype=np.int16)
    d = np.abs(ref_u8 - mine_u8.astype(np.int16))
    max_d, mean_d = int(d.max()), float(d.mean())
    print(f"  mirror vs generate_image: max {max_d} mean {mean_d:.4f} (uint8)")
    assert max_d <= 1, f"e2e mirror vs generate_image mismatch: max_abs_u8={max_d}"

    meta[f"e2e_{w}x{h}"] = {
        "prompt": prompt,
        "negative_prompt": neg_prompt,
        "seed": SEED,
        "steps": STEPS,
        "guidance": GUIDANCE,
        "uncond_skip_layers": list(UNCOND_SKIP_LAYERS),
        "w": w,
        "h": h,
        "denoise_s": round(denoise_s, 2),
        "vae_decode_mode": model.vae.decode_mode,
        "mirror_vs_generate_image": {"max_abs_u8": max_d, "mean_abs_u8": mean_d},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-path", default=None, help="default: $QUANTUM_DEV_DATA/" + DEFAULT_MODEL_REL)
    args = parser.parse_args()
    if args.model_path is None:
        args.model_path = _dev_data(DEFAULT_MODEL_REL)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    exact_rope.install()
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.moss_image import MOSSImage

    t0 = time.perf_counter()
    model = MOSSImage(quantize=None, model_path=args.model_path, model_config=ModelConfig.moss_image_sft())
    load_s = time.perf_counter() - t0
    print(f"Loaded MOSSImage (bf16) in {load_s:.2f}s")

    meta = {
        "model_path": args.model_path,
        "mlx_version": importlib.metadata.version("mlx"),
        "mflux_version": importlib.metadata.version("mflux"),
        "weights_dtype": str(model.transformer.video_embedder.weight.dtype),
        "load_s": round(load_s, 2),
    }

    part_text(model, out, meta)
    part_transformer(model, out, meta, size=512)
    part_e2e(model, out, meta, w=512, h=512)

    meta["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done. Peak MLX memory: {meta['peak_memory_gb']} GB")


if __name__ == "__main__":
    main()
