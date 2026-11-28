"""Qwen Image 2.1 model implementation for Quantum Diffusion Server."""

import math
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil
from mlx import nn
from PIL import Image

from qds.qwen21.conditioner import Qwen21TextEncoder, encode_prompt
from qds.qwen21.config import MAX_REFERENCE_IMAGES, VAE_OVERRIDES, qwen_image_21_model_config
from qds.qwen21.latent_creator import Qwen21LatentCreator
from qds.qwen21.scheduler import SCHEDULER_PATH, Qwen21FlowMatchScheduler
from qds.qwen21.transformer import Qwen21KVCache, Qwen21Transformer
from qds.qwen21.vae import Qwen21VAE
from qds.qwen21.weights import Qwen21WeightDefinition, verify_loaded


def calculate_dimensions(target_area: int, ratio: float) -> tuple[int, int]:
    width = round(math.sqrt(target_area * ratio) / 32) * 32
    height = round((math.sqrt(target_area * ratio) / ratio) / 32) * 32
    return max(width, 32), max(height, 32)


def prepare_condition_images(
    images: list[Image.Image],
    *,
    output_resolution: int,
) -> tuple[list[Image.Image], list[Image.Image], list[tuple[int, int]]]:
    """Resize each reference once, retaining RGBA for the VAE and flattening it for Qwen3-VL."""
    vae_images: list[Image.Image] = []
    vision_images: list[Image.Image] = []
    sizes: list[tuple[int, int]] = []
    target_area = output_resolution * output_resolution

    for image in images:
        rgba = image.convert("RGBA")
        size = calculate_dimensions(target_area, rgba.width / rgba.height)
        rgba = rgba.resize(size, Image.Resampling.LANCZOS)
        white = Image.new("RGB", size, (255, 255, 255))
        white.paste(rgba, mask=rgba.getchannel("A"))
        vae_images.append(rgba)
        vision_images.append(white)
        sizes.append(size)

    return vae_images, vision_images, sizes


class Qwen21(nn.Module):
    transformer: Qwen21Transformer
    text_encoder: Qwen21TextEncoder
    vae: Qwen21VAE

    def __init__(
        self,
        quantize: int | None = None,
        model_path: str | None = None,
        model_config: ModelConfig | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
    ):
        super().__init__()
        self.model_config = model_config or qwen_image_21_model_config()
        definition = Qwen21WeightDefinition
        self.prompt_cache: dict[tuple[str, str | None, float], tuple] = {}
        self.callbacks = CallbackRegistry()
        self.tiling_config = None
        self.lora_paths = lora_paths
        self.lora_scales = lora_scales

        path = model_path or self.model_config.model_name
        weights = WeightLoader.load(weight_definition=definition, model_path=path)
        self.tokenizers = TokenizerLoader.load_all(
            definitions=definition.get_tokenizers(), model_path=path
        )

        tr_overrides = getattr(self.model_config, "transformer_overrides", None) or {}
        te_overrides = getattr(self.model_config, "text_encoder_overrides", None) or {}

        self.transformer = Qwen21Transformer(**tr_overrides)
        self.text_encoder = Qwen21TextEncoder(**te_overrides)
        self.vae = Qwen21VAE(**VAE_OVERRIDES)

        models = {
            "transformer": self.transformer,
            "text_encoder": self.text_encoder,
            "vae": self.vae,
        }

        if weights.meta_data.quantization_level is None:
            verify_loaded(weights.components, models)

        self.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=definition,
            models=models,
        )

    def generate_image(
        self,
        seed: int,
        prompt: str,
        num_inference_steps: int = 40,
        height: int = 2048,
        width: int = 2048,
        guidance: float = 1.0,
        negative_prompt: str | None = None,
        image_path: Path | str | None = None,
        image_paths: list[Path | str] | None = None,
        condition_image: Any | None = None,
        image_strength: float | None = None,
        scheduler: str | None = None,
        use_kv_cache: bool = True,
        output_resolution: int = 1024,
        **kwargs: Any,
    ) -> GeneratedImage:
        start_time = time.monotonic()

        # Dimension alignment: multiple of 32 (VAE compression 16 * 2)
        height = (height // 32) * 32
        width = (width // 32) * 32

        config = Config(
            model_config=self.model_config,
            num_inference_steps=num_inference_steps,
            height=height,
            width=width,
            guidance=guidance,
            image_path=image_path,
            image_strength=image_strength,
            scheduler=SCHEDULER_PATH,
        )

        # Resolve condition images
        cond_imgs: list[Image.Image] = []
        if condition_image is not None:
            cond_imgs = [condition_image] if not isinstance(condition_image, list) else list(condition_image)
        elif image_paths:
            cond_imgs = [ImageUtil.load_image(p) for p in image_paths]
        elif image_path is not None and not image_strength:
            cond_imgs = [ImageUtil.load_image(image_path)]

        normalized_cond_imgs = []
        for img in cond_imgs:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            normalized_cond_imgs.append(img)
        if len(normalized_cond_imgs) > MAX_REFERENCE_IMAGES:
            raise ValueError(
                f"Qwen Image 2.1 accepts at most {MAX_REFERENCE_IMAGES} reference images, "
                f"got {len(normalized_cond_imgs)}."
            )
        vae_cond_imgs, vision_cond_imgs, input_image_sizes = prepare_condition_images(
            normalized_cond_imgs,
            output_resolution=output_resolution,
        )

        # 1. Prepare target latents
        latents = Qwen21LatentCreator.create_noise(seed=seed, height=height, width=width)

        # 2. Prepare scheduler
        flow_scheduler = Qwen21FlowMatchScheduler(
            num_inference_steps=num_inference_steps,
            image_seq_len=latents.shape[1],
        )

        # 3. Process condition images through VAE
        input_images_latents = None
        if vae_cond_imgs:
            vae_latent_list = []
            for img in vae_cond_imgs:
                arr = mx.array(np.array(img)).astype(mx.float32) / 127.5 - 1.0  # (H, W, 4) in [-1, 1]
                arr = arr.transpose(2, 0, 1)[None, :, :, :]  # (1, 4, H, W)
                clean_latents = self.vae.encode(arr)  # (1, 64, 1, H//16, W//16) or (1, 64, H//16, W//16)
                if clean_latents.ndim == 5:
                    clean_latents = clean_latents.squeeze(2)
                vae_latent_list.append(Qwen21LatentCreator.pack_latents(clean_latents))
            input_images_latents = mx.concatenate(vae_latent_list, axis=1)

        img_shapes = [
            [
                *[(1, h // 16, w // 16) for w, h in input_image_sizes],
                (1, height // 16, width // 16),
            ]
        ]

        # 4. Encode prompt
        do_true_cfg = guidance > 1.0 and bool(negative_prompt)
        prompt_embeds, prompt_mask, image_pad_mask = encode_prompt(
            text_encoder=self.text_encoder,
            processor=self.tokenizers["processor"],
            prompt=prompt,
            images=vision_cond_imgs or None,
        )

        # Append target image slots (1 slot per 2x2 latent token)
        target_slots = mx.ones((1, latents.shape[1] // 4), dtype=mx.bool_)
        image_pad_mask = mx.concatenate([image_pad_mask, target_slots], axis=1)

        neg_embeds, neg_mask, neg_pad_mask = None, None, None
        if do_true_cfg and negative_prompt is not None:
            neg_embeds, neg_mask, neg_pad_mask = encode_prompt(
                text_encoder=self.text_encoder,
                processor=self.tokenizers["processor"],
                prompt=negative_prompt,
                images=vision_cond_imgs or None,
            )
            neg_pad_mask = mx.concatenate([neg_pad_mask, target_slots], axis=1)

        # 5. KV Cache setup
        num_blocks = len(getattr(self.transformer, "transformer_blocks", []))
        cache_enabled = use_kv_cache and getattr(self.transformer, "causal_condition", True)
        cond_cache = Qwen21KVCache(num_blocks) if cache_enabled else None
        neg_cache = Qwen21KVCache(num_blocks) if (cache_enabled and do_true_cfg) else None

        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(latents)

        # 6. Denoising loop
        for i, t in enumerate(flow_scheduler.timesteps):
            try:
                kv_mode = "extract" if (cache_enabled and i == 0) else ("cached" if cache_enabled else None)
                timestep = mx.array([t / 1000.0], dtype=latents.dtype)

                latent_input = latents
                if input_images_latents is not None:
                    latent_input = mx.concatenate([input_images_latents, latents], axis=1)

                noise_pred = self.transformer(
                    hidden_states=latent_input,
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
                    neg_noise_pred = self.transformer(
                        hidden_states=latent_input,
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
                ctx.in_loop(i, latents)
                mx.eval(latents)
            except KeyboardInterrupt:
                ctx.interruption(i, latents)
                raise StopImageGenerationException(
                    f"Stopping image generation at step {i + 1}/{num_inference_steps}"
                ) from None

        ctx.after_loop(latents)

        # 7. Decode latents to RGBA image
        unpacked_latents = Qwen21LatentCreator.unpack_latents(latents, height=height, width=width)
        decoded = self.vae.decode(unpacked_latents)
        if decoded.ndim == 5:
            decoded = decoded.squeeze(2)  # (1, 4, H, W)
        decoded = decoded.transpose(0, 2, 3, 1)  # (1, H, W, 4)
        pixel_array = mx.clip((decoded[0] + 1.0) * 127.5, 0, 255).astype(mx.uint8)
        pil_image = Image.fromarray(np.array(pixel_array), mode="RGBA")

        elapsed = time.monotonic() - start_time
        return GeneratedImage(
            image=pil_image,
            model_config=self.model_config,
            seed=seed,
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=num_inference_steps,
            guidance=guidance,
            precision=getattr(self.model_config, "precision", "bf16"),
            quantization=self.bits,
            generation_time=elapsed,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            image_path=str(image_path) if image_path else None,
            image_paths=[str(p) for p in image_paths] if image_paths else None,
            image_strength=image_strength,
            height=height,
            width=width,
        )

    def save_model(self, base_path: str) -> None:
        ModelSaver.save_model(
            model=self,
            bits=self.bits,
            base_path=base_path,
            weight_definition=Qwen21WeightDefinition,
        )
