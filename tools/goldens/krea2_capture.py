"""Dump Krea 2 Turbo goldens from mflux 0.19 (the ground truth of the MLX Swift port).

Dev tooling only: never shipped. Run with the goldens virtualenv (tools/goldens/setup-venv.sh: mflux 0.19 on MLX core 0.32.4,
the core mlx-swift 0.33.0 embeds):

    HF_HOME="$QUANTUM_DEV_DATA/AI Models/Diffusion" build/goldens-venv/bin/python tools/goldens/krea2_capture.py \
        --out $QUANTUM_DEV_DATA/QIS/goldens/krea2 [--part text|transformer|e2e|vae|all]

Every tensor is written as float32 safetensors (the runtime dtype is recorded in meta.json),
so a Swift test can compare at any precision. The loop below mirrors
`Krea2.generate_image` (mflux/models/krea2/variants/txt2img/krea2.py) step for step instead
of calling it, so the per-step latents can be recorded. The mirror runs the transformer
UNCOMPILED; `generate_image` wraps it in `mx.compile` (on M3+), which fuses bf16 ops with
different rounding. Measured 2026-11-26 (512², 8 steps, er_sde, seed 42): uncompiled vs compiled
final image max |d| 1.0, mean 0.0079 (0..1 range); compiled mirror vs `generate_image` 0;
`generate_image` twice 0. So the goldens are the uncompiled reference: compare an uncompiled
Swift path with them, and a compiled Swift path with `generate_image` (`e2e_mirror_vs_generate_image`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import exact_rope
import mlx.core as mx
import numpy as np
from mflux.models.common.config.config import Config
from mflux.models.common.latent_creator.latent_creator import LatentCreator
from mflux.models.krea2.latent_creator.krea2_latent_creator import Krea2LatentCreator
from mflux.models.krea2.model.krea2_sampler import Krea2Sampler
from mflux.models.krea2.model.krea2_text_encoder.text_encoder import KREA2_TAP_LAYERS
from mflux.models.krea2.model.krea2_transformer.timestep_embedder import Krea2TimestepMLP
from mflux.models.krea2.variants.txt2img.krea2 import Krea2
from PIL import Image

DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "img2img_512.png"

PROMPTS = {
    "p_long": (
        '2D vector illustration, 80s synthwave "night drive" poster, rear view of a convertible on an '
        "empty coastal highway, neon sun, palm silhouettes"
    ),
    "p_short": "a red fox asleep in the snow",
}
SEED = 42


def f32(a: mx.array) -> np.ndarray:
    # Contiguous copy: np.array() of a transposed MLX array keeps its strides, and
    # safetensors.numpy.save_file then writes the bytes in memory order under the logical
    # shape (found by the S1 port: `decoded` and `image` were stored as NTHWC).
    return np.ascontiguousarray(np.array(a.astype(mx.float32)))


def save(path: Path, tensors: dict[str, mx.array | np.ndarray]) -> None:
    from safetensors.numpy import save_file

    out = {}
    for k, v in tensors.items():
        out[k] = np.ascontiguousarray(v) if isinstance(v, np.ndarray) else f32(v) if v.dtype not in (mx.int32, mx.int64, mx.uint32) else np.ascontiguousarray(np.array(v))
    save_file(out, str(path))
    print(f"  wrote {path.name}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in out.items()))


def dtype_of(model) -> str:
    return str(model.transformer.first.weight.dtype)


def part_text(model: Krea2, out: Path, meta: dict) -> None:
    print("[text]")
    tok = model.tokenizers["qwen3vl"]
    te = model.text_encoder
    for name, prompt in PROMPTS.items():
        t = tok.tokenize(prompt)
        hs = te(t.input_ids, t.attention_mask)
        embeds = te.get_prompt_embeds(t.input_ids, t.attention_mask)
        mx.eval(embeds, *hs)
        tensors = {"input_ids": t.input_ids.astype(mx.int32), "attention_mask": t.attention_mask.astype(mx.int32), "embeds": embeds}
        for i in (0, 1, 2, 18, 35, 36):
            tensors[f"hidden_{i}"] = hs[i]
        save(out / f"text_{name}.safetensors", tensors)
        meta[f"text_{name}"] = {"prompt": prompt, "tokens": int(t.input_ids.shape[1]), "embeds_shape": list(embeds.shape),
                                "tap_layers": list(KREA2_TAP_LAYERS), "dtype": str(embeds.dtype)}


def part_transformer(model: Krea2, out: Path, meta: dict, size: int = 512) -> None:
    """One forward pass at `size`², with the intermediates of every stage and of selected blocks."""
    print(f"[transformer {size}]")
    tr = model.transformer
    tok = model.tokenizers["qwen3vl"]
    t = tok.tokenize(PROMPTS["p_long"])
    context = model.text_encoder.get_prompt_embeds(t.input_ids, t.attention_mask)
    latents = Krea2LatentCreator.create_noise(SEED, size, size)
    config = Config(model_config=model.model_config, num_inference_steps=8, height=size, width=size, guidance=1.0,
                    scheduler="er_sde")
    sigmas = config.scheduler.sigmas
    for si in (0, 4):
        ts = sigmas[si].reshape(1)
        rec: dict[str, mx.array] = {"latents": latents, "timestep": ts, "context": context}
        # Re-run the forward with the same code as Krea2Transformer.__call__, recording as we go.
        bs, c, H, W = latents.shape
        p = tr.patch
        h_, w_ = H // p, W // p
        ctx = tr._unpack_context(context)
        img = latents.reshape(bs, c, h_, p, w_, p).transpose(0, 2, 4, 1, 3, 5).reshape(bs, h_ * w_, c * p * p)
        img = tr.first(img)
        rec["img_first"] = img
        temb = Krea2TimestepMLP.timestep_embedding(ts, tr.tdim)[:, None, :].astype(img.dtype)
        rec["t_embedding"] = temb
        tt = tr.tmlp(temb)
        tvec = tr.tproj(tt)
        rec["t_mlp"] = tt
        rec["t_vec"] = tvec
        ctx = tr.txtfusion(ctx, mask=None)
        rec["txt_fusion"] = ctx
        ctx = tr.txtmlp(ctx)
        rec["txt_mlp"] = ctx
        txtlen, imglen = ctx.shape[1], img.shape[1]
        comb = mx.concatenate([ctx, img], axis=1)
        txtpos = mx.zeros((bs, txtlen, 3), dtype=mx.float32)
        gh, gw = mx.meshgrid(mx.arange(h_, dtype=mx.float32), mx.arange(w_, dtype=mx.float32), indexing="ij")
        imgids = mx.stack([mx.zeros_like(gh), gh, gw], axis=-1).reshape(1, h_ * w_, 3)
        pos = mx.concatenate([txtpos, mx.broadcast_to(imgids, (bs, h_ * w_, 3))], axis=1)
        freqs = tr.pe_embedder(pos)
        rec["freqs"] = freqs
        keep = {0, 1, len(tr.blocks) // 2, len(tr.blocks) - 1}
        for i, block in enumerate(tr.blocks):
            comb = block(comb, tvec, freqs, None)
            if i in keep:
                mx.eval(comb)
                rec[f"block_{i:02d}"] = comb
        final = tr.last(comb, tt)
        o = final[:, txtlen: txtlen + imglen, :]
        o = o.reshape(bs, h_, w_, tr.channels, p, p).transpose(0, 3, 1, 4, 2, 5).reshape(bs, tr.channels, H, W)
        rec["v"] = o
        # The mirror must equal the module's own forward.
        ref = tr(latents, ts, context)
        mx.eval(o, ref)
        diff = float(mx.max(mx.abs(o.astype(mx.float32) - ref.astype(mx.float32))))
        print(f"  mirror vs Krea2Transformer.__call__ max|d| = {diff:.3g}")
        rec["v_module"] = ref
        save(out / f"transformer_{size}_s{si}.safetensors", rec)
        meta[f"transformer_{size}_s{si}"] = {"sigma": float(sigmas[si]), "mirror_max_abs_diff": diff, "kept_blocks": sorted(keep),
                                             "blocks": len(tr.blocks), "dtype": dtype_of(model)}


def run_loop(model: Krea2, *, prompt: str, size_w: int, size_h: int, steps: int, scheduler: str, seed: int,
             record: dict | None) -> tuple[mx.array, np.ndarray, float]:
    config = Config(model_config=model.model_config, num_inference_steps=steps, height=size_h, width=size_w,
                    guidance=1.0, scheduler=scheduler)
    sigmas = config.scheduler.sigmas
    latents = model._prepare_latents(seed=seed, config=config)
    embeds, neg = model._encode_prompts(prompt=prompt, negative_prompt=None, guidance=1.0)
    stepper = Krea2Sampler.make_stepper(scheduler, sigmas, seed)
    if record is not None:
        record["sigmas"] = sigmas
        record["noise"] = latents
        record["embeds"] = embeds
    t0 = time.perf_counter()
    for i in range(config.init_time_step, steps):
        ts = sigmas[i].reshape(1)
        v = model.transformer(latents, ts, embeds)
        denoised = latents - sigmas[i] * v
        latents = stepper.step(i, latents, v, denoised)
        mx.eval(latents)
        if record is not None:
            record[f"v_{i}"] = v
            record[f"latents_{i}"] = latents
    denoise_s = time.perf_counter() - t0
    decoded = model.vae.decode(latents)
    mx.eval(decoded)
    if record is not None:
        record["decoded"] = decoded
    arr = np.array(decoded.astype(mx.float32))
    return latents, arr, denoise_s


def to_png(decoded: np.ndarray, path: Path) -> None:
    x = decoded[0]
    if x.ndim == 4:  # (C, T, H, W)
        x = x[:, 0]
    x = np.clip((x.transpose(1, 2, 0) + 1.0) / 2.0, 0, 1)
    Image.fromarray((x * 255).round().astype(np.uint8)).save(path)


def part_e2e(model: Krea2, out: Path, meta: dict) -> None:
    for scheduler in ("er_sde", "euler"):
        for (w, h) in ((512, 512),):
            name = f"e2e_{scheduler}_{w}x{h}"
            print(f"[{name}]")
            rec: dict = {}
            _, arr, dn = run_loop(model, prompt=PROMPTS["p_long"], size_w=w, size_h=h, steps=8, scheduler=scheduler,
                                  seed=SEED, record=rec)
            save(out / f"{name}.safetensors", rec)
            to_png(arr, out / f"{name}.png")
            meta[name] = {"prompt": PROMPTS["p_long"], "seed": SEED, "steps": 8, "w": w, "h": h, "scheduler": scheduler,
                          "denoise_s": round(dn, 2), "dtype": dtype_of(model)}
    # The mirror must reproduce mflux's own generate_image (er_sde default).
    print("[check generate_image]")
    img = model.generate_image(seed=SEED, prompt=PROMPTS["p_long"], num_inference_steps=8, height=512, width=512)
    ref = np.asarray(img.image.convert("RGB")).astype(np.int16)
    mine = np.asarray(Image.open(out / "e2e_er_sde_512x512.png").convert("RGB")).astype(np.int16)
    d = np.abs(ref - mine)
    meta["e2e_mirror_vs_generate_image"] = {"max_abs_u8": int(d.max()), "mean_abs_u8": float(d.mean())}
    print(f"  mirror vs generate_image: max {d.max()} mean {d.mean():.3f} (uint8)")


def part_vae(model: Krea2, out: Path, meta: dict) -> None:
    print("[vae]")
    key = mx.random.key(7)
    z = mx.random.normal((1, 16, 32, 40), key=key)  # 256x320 picture
    dec = model.vae.decode(z)
    src = Image.open(out / "e2e_er_sde_512x512.png").convert("RGB").resize((320, 256))
    x = mx.array(np.asarray(src).astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None, :, :]
    enc = model.vae.encode(x)
    mx.eval(dec, enc)
    save(out / "vae_unit.safetensors", {"z": z, "decoded": dec, "image": x, "encoded": enc})
    meta["vae_unit"] = {"z_shape": list(z.shape), "decoded_shape": list(dec.shape), "encoded_shape": list(enc.shape)}


def part_img2img(model: Krea2, out: Path, meta: dict, fixture_path: Path = DEFAULT_FIXTURE) -> None:
    print(f"[img2img] fixture={fixture_path}")
    assert fixture_path.is_file(), f"img2img fixture not found: {fixture_path}"
    w, h, steps, scheduler = 512, 512, 8, "er_sde"
    embeds, _ = model._encode_prompts(prompt=PROMPTS["p_long"], negative_prompt=None, guidance=1.0)
    encoded = LatentCreator.encode_image(
        vae=model.vae,
        image_path=fixture_path,
        height=h,
        width=w,
        tiling_config=model.tiling_config,
    )
    clean_latents = Krea2LatentCreator.pack_latents(encoded, h, w)
    pure_noise = Krea2LatentCreator.create_noise(SEED, h, w)
    mx.eval(embeds, clean_latents, pure_noise)

    for strength, tag in ((0.4, "s04"), (0.7, "s07")):
        name = f"img2img_{scheduler}_{w}x{h}_{tag}"
        print(f"[{name}] strength={strength}")
        config = Config(
            model_config=model.model_config,
            num_inference_steps=steps,
            height=h,
            width=w,
            guidance=1.0,
            image_path=fixture_path,
            image_strength=strength,
            scheduler=scheduler,
        )
        sigmas = config.scheduler.sigmas
        init_idx = config.init_time_step
        sigma_init = float(sigmas[init_idx])
        init_latents = LatentCreator.add_noise_by_interpolation(
            clean=clean_latents, noise=pure_noise, sigma=sigma_init
        )
        prep_ref = model._prepare_latents(seed=SEED, config=config)
        mx.eval(sigmas, init_latents, prep_ref)
        prep_diff = float(mx.max(mx.abs(init_latents.astype(mx.float32) - prep_ref.astype(mx.float32))))
        assert prep_diff == 0.0, f"krea2 _prepare_latents mirror mismatch: {prep_diff}"

        latents = init_latents
        stepper = Krea2Sampler.make_stepper(scheduler, sigmas, SEED)
        rec: dict[str, mx.array | np.ndarray] = {
            "sigmas": sigmas,
            "init_time_step": np.array([init_idx], dtype=np.int32),
            "clean_latents": clean_latents,
            "pure_noise": pure_noise,
            "init_latents": init_latents,
            "embeds": embeds,
        }
        t0 = time.perf_counter()
        for i in range(init_idx, steps):
            ts = sigmas[i].reshape(1)
            v = model.transformer(latents, ts, embeds)
            denoised = latents - sigmas[i] * v
            latents = stepper.step(i, latents, v, denoised)
            mx.eval(latents)
            rec[f"v_{i}"] = v
            rec[f"latents_{i}"] = latents
        denoise_s = time.perf_counter() - t0
        decoded = model.vae.decode(latents)
        mx.eval(decoded)
        rec["decoded"] = decoded
        save(out / f"{name}.safetensors", rec)
        to_png(np.array(decoded.astype(mx.float32)), out / f"{name}.png")

        img = model.generate_image(
            seed=SEED,
            prompt=PROMPTS["p_long"],
            num_inference_steps=steps,
            height=h,
            width=w,
            image_path=fixture_path,
            image_strength=strength,
            scheduler=scheduler,
        )
        ref = np.asarray(img.image.convert("RGB")).astype(np.int16)
        mine = np.asarray(Image.open(out / f"{name}.png").convert("RGB")).astype(np.int16)
        d = np.abs(ref - mine)
        print(f"  {name} init_time_step={init_idx} actual_steps={steps - init_idx} mirror vs generate_image: max {d.max()} mean {d.mean():.3f}")
        meta[name] = {
            "prompt": PROMPTS["p_long"],
            "fixture": str(fixture_path),
            "seed": SEED,
            "steps": steps,
            "strength": strength,
            "init_time_step": init_idx,
            "actual_steps": steps - init_idx,
            "sigma_init": sigma_init,
            "w": w,
            "h": h,
            "scheduler": scheduler,
            "denoise_s": round(denoise_s, 2),
            "dtype": dtype_of(model),
            "mirror_vs_generate_image": {"max_abs_u8": int(d.max()), "mean_abs_u8": float(d.mean())},
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", default="all", choices=["text", "transformer", "e2e", "vae", "img2img", "all"])
    ap.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    args = ap.parse_args()
    exact_rope.install()  # RoPE frequencies as the Swift engine computes them (host float64)
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    t0 = time.perf_counter()
    model = Krea2(quantize=None)
    meta["load_s"] = round(time.perf_counter() - t0, 1)
    meta["mflux"] = __import__("mflux").__version__ if hasattr(__import__("mflux"), "__version__") else "0.19.0"
    meta["weights_dtype"] = dtype_of(model)
    parts = ["text", "transformer", "e2e", "vae", "img2img"] if args.part == "all" else [args.part]
    handlers = {
        "text": part_text,
        "transformer": part_transformer,
        "e2e": part_e2e,
        "vae": part_vae,
        "img2img": lambda m, o, mt: part_img2img(m, o, mt, fixture_path=args.fixture),
    }
    for p in parts:
        handlers[p](model, args.out, meta)
        meta_path.write_text(json.dumps(meta, indent=2))
    meta["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
