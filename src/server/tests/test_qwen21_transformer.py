"""Tests for native MLX Qwen Image 2.1 Transformer.

Asserts:
1. Weight naming and key inventory exactly matches official published checkpoint index (297 keys).
2. Numerical parity with upstream Diffusers reference model on tiny configuration.
3. KV cache extract and cached decode matches full forward.
4. Instruction edit forward (condition image + target image) parity and caching.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import torch
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

from qds.qwen21.transformer import (
    Qwen21Transformer,
)


def test_transformer_keys_match_index():
    """Every single one of the 297 keys in the official checkpoint must exist in Qwen21Transformer."""
    fixture_path = Path(__file__).parent / "fixtures" / "qwen21_tensor_index.json"
    with open(fixture_path) as f:
        data = json.load(f)
    expected_keys = set(data["transformer_keys"])
    assert len(expected_keys) == 297

    # Instantiate full 32-layer transformer architecture without weights
    model = Qwen21Transformer(
        patch_size=1,
        in_channels=64,
        out_channels=64,
        num_layers=32,
        attention_head_dim=128,
        num_attention_heads=32,
        context_in_dim=4096,
        mlp_ratio=3,
        axes_dims_rope=(16, 56, 56),
    )

    from mlx.utils import tree_flatten

    actual_keys = {k for k, _ in tree_flatten(model.parameters())}
    msg = f"Mismatch: missing {expected_keys - actual_keys}, extra {actual_keys - expected_keys}"
    assert actual_keys == expected_keys, msg


def test_transformer_numerical_parity_with_upstream():
    """Tiny MLX transformer matches upstream Diffusers PyTorch transformer output."""
    config = {
        "patch_size": 1,
        "in_channels": 4,
        "out_channels": 4,
        "num_layers": 2,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "context_in_dim": 8,
        "mlp_ratio": 2,
        "axes_dims_rope": (4, 6, 6),
    }

    torch.manual_seed(42)
    pt_model = QwenImage21Transformer2DModel(**config).eval()

    mlx_model = Qwen21Transformer(**config)

    # Transfer PyTorch weights to MLX
    pt_sd = pt_model.state_dict()
    mlx_weights = [(k, mx.array(v.float().numpy())) for k, v in pt_sd.items()]
    mlx_model.load_weights(mlx_weights)

    text_len, target_height, target_width = 4, 2, 2
    target_tokens = target_height * target_width
    batch_size = 1

    torch.manual_seed(123)
    hidden_states_pt = torch.randn(batch_size, target_tokens, 4)
    encoder_hidden_states_pt = torch.randn(batch_size, text_len, 8)
    encoder_hidden_states_mask_pt = torch.ones(batch_size, text_len, dtype=torch.long)
    img_mask_pt = torch.zeros(batch_size, text_len + target_tokens // 4, dtype=torch.bool)
    img_mask_pt[:, text_len:] = True

    with torch.no_grad():
        pt_out = pt_model(
            hidden_states=hidden_states_pt,
            encoder_hidden_states=encoder_hidden_states_pt,
            encoder_hidden_states_mask=encoder_hidden_states_mask_pt,
            timestep=torch.tensor([1.0]),
            img_shapes=[[(1, target_height, target_width)]],
            img_mask=img_mask_pt,
            return_dict=False,
        )[0].numpy()

    hidden_states_mx = mx.array(hidden_states_pt.numpy())
    encoder_hidden_states_mx = mx.array(encoder_hidden_states_pt.numpy())
    timestep_mx = mx.array([1.0])
    img_mask_mx = mx.array(img_mask_pt.numpy())

    mlx_out = mlx_model(
        hidden_states=hidden_states_mx,
        encoder_hidden_states=encoder_hidden_states_mx,
        timestep=timestep_mx,
        img_shapes=[[(1, target_height, target_width)]],
        img_mask=img_mask_mx,
    )

    max_diff = float(mx.max(mx.abs(mlx_out - mx.array(pt_out))))
    assert max_diff < 1e-5, f"Discrepancy with PyTorch upstream: {max_diff}"


def test_kv_cache_matches_full_forward():
    """Decoding from a cache prefilled at a different timestep matches full forward."""
    config = {
        "patch_size": 1,
        "in_channels": 4,
        "out_channels": 4,
        "num_layers": 2,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "context_in_dim": 8,
        "mlp_ratio": 2,
        "axes_dims_rope": (4, 6, 6),
    }
    model = Qwen21Transformer(**config)

    text_len, target_height, target_width = 4, 2, 2
    target_tokens = target_height * target_width
    batch_size = 1

    hidden_states = mx.random.normal((batch_size, target_tokens, 4))
    encoder_hidden_states = mx.random.normal((batch_size, text_len, 8))
    img_mask_list = [False] * text_len + [True] * (target_tokens // 4)
    img_mask = mx.array([img_mask_list])

    kv_cache = [[None, None] for _ in range(config["num_layers"])]
    model(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=mx.array([0.9]),
        img_shapes=[[(1, target_height, target_width)]],
        img_mask=img_mask,
        kv_cache=kv_cache,
        kv_cache_mode="extract",
    )

    decoded = model(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=mx.array([0.4]),
        img_shapes=[[(1, target_height, target_width)]],
        img_mask=img_mask,
        kv_cache=kv_cache,
        kv_cache_mode="cached",
    )

    reference = model(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=mx.array([0.4]),
        img_shapes=[[(1, target_height, target_width)]],
        img_mask=img_mask,
    )

    assert decoded.shape[1] == target_tokens
    max_diff = float(mx.max(mx.abs(decoded - reference[:, -target_tokens:])))
    assert max_diff < 1e-6, f"KV cache decode diverged from full forward: {max_diff}"


def test_edit_multi_image_kv_cache():
    """KV caching holds for multimodal condition image + target image editing."""
    config = {
        "patch_size": 1,
        "in_channels": 4,
        "out_channels": 4,
        "num_layers": 2,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "context_in_dim": 8,
        "mlp_ratio": 2,
        "axes_dims_rope": (4, 6, 6),
    }
    model = Qwen21Transformer(**config)

    text_len = 4
    cond_tokens = 4
    target_tokens = 4
    img_shapes = [[(1, 2, 2), (1, 2, 2)]]
    img_mask = mx.array([[False, False, False, False, True, True]])

    hidden_states = mx.random.normal((1, cond_tokens + target_tokens, 4))
    encoder_hidden_states = mx.random.normal((1, text_len + 1, 8))

    kv_cache = [[None, None] for _ in range(config["num_layers"])]
    model(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=mx.array([0.9]),
        img_shapes=img_shapes,
        img_mask=img_mask,
        kv_cache=kv_cache,
        kv_cache_mode="extract",
    )

    decoded = model(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=mx.array([0.4]),
        img_shapes=img_shapes,
        img_mask=img_mask,
        kv_cache=kv_cache,
        kv_cache_mode="cached",
    )

    reference = model(
        hidden_states=hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=mx.array([0.4]),
        img_shapes=img_shapes,
        img_mask=img_mask,
    )

    assert decoded.shape[1] == target_tokens
    max_diff = float(mx.max(mx.abs(decoded - reference[:, -target_tokens:])))
    assert max_diff < 1e-6, f"Edit mode KV cache diverged: {max_diff}"
