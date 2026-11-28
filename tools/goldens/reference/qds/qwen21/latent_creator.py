"""Qwen Image 2.1 latent creation and packing/unpacking."""

from __future__ import annotations

import mlx.core as mx

from qds.qwen21.config import LATENT_CHANNELS, VAE_SCALE_FACTOR


class Qwen21LatentCreator:
    @staticmethod
    def create_noise(seed: int, height: int, width: int) -> mx.array:
        latent_h = height // VAE_SCALE_FACTOR
        latent_w = width // VAE_SCALE_FACTOR
        raw = mx.random.normal(
            shape=(1, LATENT_CHANNELS, latent_h, latent_w),
            key=mx.random.key(seed),
        )
        return Qwen21LatentCreator.pack_latents(raw)

    @staticmethod
    def pack_latents(latents: mx.array) -> mx.array:
        """Flatten spatial dimensions to sequence: [B, C, H, W] -> [B, H*W, C]."""
        b, c, h, w = latents.shape
        # Flatten spatial: [B, C, H*W] then transpose to [B, H*W, C]
        reshaped = latents.reshape((b, c, h * w))
        return reshaped.transpose(0, 2, 1)

    @staticmethod
    def unpack_latents(latents: mx.array, height: int, width: int) -> mx.array:
        """Unflatten sequence back to [B, C, H, W]."""
        b, seq_len, c = latents.shape
        latent_h = height // VAE_SCALE_FACTOR
        latent_w = width // VAE_SCALE_FACTOR
        # [B, H*W, C] -> [B, C, H*W] -> [B, C, H, W]
        transposed = latents.transpose(0, 2, 1)
        return transposed.reshape((b, c, latent_h, latent_w))
