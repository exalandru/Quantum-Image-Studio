"""Tests for native MLX Qwen Image 2.1 VAE.

Asserts:
1. Weight naming and key inventory exactly matches official published checkpoint index (238 keys).
2. Spatial compression ratio is 16.
3. RGBA (4-channel) preserved end-to-end.
4. Numerical parity with upstream Diffusers reference model on tiny configuration.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import torch
from diffusers.models.autoencoders.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

from qds.qwen21.vae import (
    Qwen21VAE,
)


def test_vae_keys_match_index():
    """Every single one of the 238 keys in the official checkpoint must exist in Qwen21VAE."""
    fixture_path = Path(__file__).parent / "fixtures" / "qwen21_tensor_index.json"
    with open(fixture_path) as f:
        data = json.load(f)
    expected_keys = set(data["vae_keys"])
    assert len(expected_keys) == 238

    cfg = data["vae_config"]
    model = Qwen21VAE(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        base_dim=cfg["base_dim"],
        decoder_base_dim=cfg["decoder_base_dim"],
        z_dim=cfg["z_dim"],
        dim_mult=cfg["dim_mult"],
        num_res_blocks=cfg["num_res_blocks"],
        temperal_downsample=cfg["temperal_downsample"],
        latents_mean=cfg["latents_mean"],
        latents_std=cfg["latents_std"],
    )

    from mlx.utils import tree_flatten

    actual_keys = {k for k, _ in tree_flatten(model.parameters())}
    msg = f"Mismatch: missing {expected_keys - actual_keys}, extra {actual_keys - expected_keys}"
    assert actual_keys == expected_keys, msg


def test_vae_numerical_parity_with_upstream():
    """Tiny MLX VAE matches upstream Diffusers PyTorch VAE on encode and decode."""
    init_dict = {
        "base_dim": 4,
        "decoder_base_dim": 4,
        "z_dim": 4,
        "dim_mult": [1, 1, 1, 1, 1],
        "num_res_blocks": 1,
        "attn_scales": [],
        "temperal_downsample": [False, True, True, True],
        "latents_mean": [0.0] * 4,
        "latents_std": [1.0] * 4,
    }

    torch.manual_seed(0)
    pt_vae = AutoencoderKLQwenImage21(**init_dict).eval()
    mlx_vae = Qwen21VAE(**init_dict)

    pt_sd = pt_vae.state_dict()
    mlx_weights = []
    for k, v in pt_sd.items():
        arr = mx.array(v.float().numpy())
        if "weight" in k and arr.ndim == 4:
            arr = arr.transpose(0, 2, 3, 1)
        mlx_weights.append((k, arr))

    mlx_vae.load_weights(mlx_weights)

    sample_pt = torch.randn(1, 4, 1, 96, 96)
    with torch.no_grad():
        pt_latent = pt_vae.encode(sample_pt).latent_dist.mode().numpy()
        pt_dec = pt_vae.decode(torch.tensor(pt_latent)).sample.numpy()

    sample_mx = mx.array(sample_pt.numpy())
    mlx_latent = mlx_vae.encode(sample_mx)
    mlx_dec = mlx_vae.decode(mlx_latent)

    diff_enc = float(mx.max(mx.abs(mlx_latent - mx.array(pt_latent))))
    diff_dec = float(mx.max(mx.abs(mlx_dec - mx.array(pt_dec))))

    assert diff_enc < 1e-5, f"Encode diverged: {diff_enc}"
    assert diff_dec < 1e-5, f"Decode diverged: {diff_dec}"


def test_vae_spatial_compression_and_rgba():
    """Compression factor is 16 and 4 channels (RGBA) are preserved."""
    init_dict = {
        "base_dim": 4,
        "decoder_base_dim": 4,
        "z_dim": 4,
        "dim_mult": [1, 1, 1, 1, 1],
        "num_res_blocks": 1,
        "temperal_downsample": [False, True, True, True],
        "latents_mean": [0.0] * 4,
        "latents_std": [1.0] * 4,
    }
    vae = Qwen21VAE(**init_dict)
    assert vae.spatial_compression_ratio == 16

    sample = mx.random.normal((1, 4, 1, 64, 64))
    latent = vae.encode(sample)
    assert latent.shape == (1, 4, 1, 4, 4)

    recon = vae.decode(latent)
    assert recon.shape == (1, 4, 1, 64, 64)
