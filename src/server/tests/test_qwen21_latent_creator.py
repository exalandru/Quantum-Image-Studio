"""Tests for Qwen21LatentCreator: noise creation and latent pack/unpack."""

import mlx.core as mx

from qds.qwen21.config import LATENT_CHANNELS, VAE_SCALE_FACTOR
from qds.qwen21.latent_creator import Qwen21LatentCreator


def test_qwen21_latent_creator_shapes():
    height, width = 1024, 1024
    latent_h = height // VAE_SCALE_FACTOR
    latent_w = width // VAE_SCALE_FACTOR
    seq_len = latent_h * latent_w

    noise = Qwen21LatentCreator.create_noise(seed=42, height=height, width=width)
    assert noise.shape == (1, seq_len, LATENT_CHANNELS)

    unpacked = Qwen21LatentCreator.unpack_latents(noise, height=height, width=width)
    assert unpacked.shape == (1, LATENT_CHANNELS, latent_h, latent_w)

    # Invertibility: packing unpacked latents should recover the original noise
    repacked = Qwen21LatentCreator.pack_latents(unpacked)
    assert mx.allclose(noise, repacked)
