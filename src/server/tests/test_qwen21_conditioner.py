"""Tests for native MLX Qwen Image 2.1 Text Encoder & Conditioner.

Asserts:
1. All 750 weight keys match the official published checkpoint index.
2. Component is constructible with default arguments (for component-wise conversion).
3. Text encoding produces correctly shaped hidden states before final norm.
4. Multimodal prompt encoding marks image slots appropriately.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from qds.qwen21.conditioner import Qwen21TextEncoder, build_position_ids, encode_prompt
from qds.qwen21.weights import text_encoder_weight_transform


def test_text_encoder_keys_match_index():
    """Every single one of the 750 keys in the official checkpoint must exist in Qwen21TextEncoder."""
    fixture_path = Path(__file__).parent / "fixtures" / "qwen21_tensor_index.json"
    with open(fixture_path) as f:
        data = json.load(f)
    expected_keys = set(data["text_encoder_keys"])
    assert len(expected_keys) == 750

    encoder = Qwen21TextEncoder()

    from mlx.utils import tree_flatten

    actual_keys = {k for k, _ in tree_flatten(encoder.parameters())}
    msg = f"Mismatch: missing {expected_keys - actual_keys}, extra {actual_keys - expected_keys}"
    assert actual_keys == expected_keys, msg


def test_text_encoder_default_construction():
    """Text encoder can be built without required arguments."""
    encoder = Qwen21TextEncoder()
    assert encoder is not None
    assert hasattr(encoder, "model")
    assert hasattr(encoder.model, "language_model")
    assert hasattr(encoder.model, "visual")


def test_text_encoder_forward_dummy():
    """Text encoder forward produces hidden states of the last layer before norm."""
    encoder = Qwen21TextEncoder(num_hidden_layers=2, visual_depth=2)
    input_ids = mx.array([[101, 102, 103, 104]])
    out = encoder(input_ids)
    assert out.shape == (1, 4, 4096)


def test_multimodal_position_ids_match_qwen3_vl_layout():
    position_ids = build_position_ids(
        input_ids=mx.array([[7, 8, 31, 31, 31, 31, 9, 10]]),
        mm_token_type_ids=mx.array([[0, 0, 1, 1, 1, 1, 0, 0]]),
        image_grid_thw=mx.array([[1, 4, 4]]),
        attention_mask=mx.ones((1, 8), dtype=mx.int32),
        spatial_merge_size=2,
    )

    expected = np.array(
        [
            [[0, 1, 2, 2, 2, 2, 4, 5]],
            [[0, 1, 2, 2, 3, 3, 4, 5]],
            [[0, 1, 2, 3, 2, 3, 4, 5]],
        ]
    )
    np.testing.assert_array_equal(np.array(position_ids), expected)


class _IdentityLayer:
    def __call__(self, hidden_states, attention_mask, position_embeddings):
        return hidden_states, None


class _FakeVision:
    spatial_merge_size = 2

    def __call__(self, pixel_values, image_grid_thw, return_deepstack=False):
        assert return_deepstack is True
        image_embeds = mx.full((4, 8), 10.0)
        return image_embeds, [mx.full((4, 8), 3.0), mx.full((4, 8), 5.0)]


def test_multimodal_forward_injects_all_deepstack_features():
    encoder = Qwen21TextEncoder(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=16,
        visual_depth=1,
        image_token_id=31,
        mrope_section=[2, 1, 1],
    )
    encoder.model.visual = _FakeVision()
    encoder.model.language_model.layers = [_IdentityLayer(), _IdentityLayer()]

    output = encoder(
        input_ids=mx.array([[1, 31, 31, 31, 31, 2]]),
        attention_mask=mx.ones((1, 6), dtype=mx.int32),
        pixel_values=mx.zeros((16, 12)),
        image_grid_thw=mx.array([[1, 4, 4]]),
        mm_token_type_ids=mx.array([[0, 1, 1, 1, 1, 0]]),
    )

    np.testing.assert_allclose(np.array(output[0, 1:5]), 18.0)


def test_multimodal_forward_rejects_a_slot_feature_mismatch():
    encoder = Qwen21TextEncoder(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=16,
        visual_depth=1,
        image_token_id=31,
        mrope_section=[2, 1, 1],
    )
    encoder.model.visual = _FakeVision()
    encoder.model.language_model.layers = [_IdentityLayer()]

    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        encoder(
            input_ids=mx.array([[1, 31, 31, 31, 2]]),
            attention_mask=mx.ones((1, 5), dtype=mx.int32),
            pixel_values=mx.zeros((16, 12)),
            image_grid_thw=mx.array([[1, 4, 4]]),
            mm_token_type_ids=mx.array([[0, 1, 1, 1, 0]]),
        )


def test_encode_prompt_forwards_multimodal_token_types():
    seen = {}

    def text_encoder(**kwargs):
        seen.update(kwargs)
        return mx.zeros((1, 16, 8))

    def processor(**kwargs):
        return {
            "input_ids": np.arange(16, dtype=np.int64)[None, :],
            "attention_mask": np.ones((1, 16), dtype=np.int64),
            "pixel_values": np.zeros((4, 12), dtype=np.float32),
            "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
            "mm_token_type_ids": np.array([[0] * 15 + [1]], dtype=np.int64),
        }

    encode_prompt(text_encoder=text_encoder, processor=processor, prompt="edit", images=[object()])

    np.testing.assert_array_equal(
        np.array(seen["mm_token_type_ids"]),
        np.array([[0] * 15 + [1]]),
    )


def test_multimodal_conditioner_matches_transformers_reference():
    text_config = {
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rope_parameters": {
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        "rope_theta": 5000000.0,
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
    }
    vision_config = {
        "depth": 2,
        "hidden_size": 8,
        "hidden_act": "gelu_pytorch_tanh",
        "intermediate_size": 16,
        "num_heads": 1,
        "in_channels": 3,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 8,
        "num_position_embeddings": 16,
        "deepstack_visual_indexes": [0, 1],
    }
    config = Qwen3VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=31,
        video_token_id=30,
        vision_start_token_id=29,
        vision_end_token_id=28,
        tie_word_embeddings=False,
    )

    torch.manual_seed(7)
    reference = Qwen3VLForConditionalGeneration(config).eval()
    port = Qwen21TextEncoder(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=2,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=16,
        max_position_embeddings=64,
        rope_theta=5000000.0,
        rms_norm_eps=1e-6,
        mrope_section=[2, 1, 1],
        visual_depth=2,
        visual_hidden_size=8,
        visual_num_heads=1,
        visual_intermediate_size=16,
        visual_patch_size=2,
        visual_temporal_patch_size=2,
        visual_num_position_embeddings=16,
        deepstack_visual_indexes=[0, 1],
        image_token_id=31,
    )
    port.load_weights(
        [
            (key, text_encoder_weight_transform(key, mx.array(value.detach().numpy())))
            for key, value in reference.state_dict().items()
        ]
    )

    input_ids = torch.tensor([[1, 31, 2, 3]])
    attention_mask = torch.ones_like(input_ids)
    mm_token_type_ids = torch.tensor([[0, 1, 0, 0]])
    image_grid_thw = torch.tensor([[1, 2, 2]])
    torch.manual_seed(11)
    pixel_values = torch.randn(4, 24)

    norm_hook = reference.model.language_model.norm.register_forward_hook(
        lambda _module, args, _output: args[0]
    )
    try:
        with torch.no_grad():
            expected = reference(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                output_hidden_states=True,
            ).hidden_states[-1]
    finally:
        norm_hook.remove()

    actual = port(
        input_ids=mx.array(input_ids.numpy()),
        attention_mask=mx.array(attention_mask.numpy()),
        pixel_values=mx.array(pixel_values.numpy()),
        image_grid_thw=mx.array(image_grid_thw.numpy()),
        mm_token_type_ids=mx.array(mm_token_type_ids.numpy()),
    )

    np.testing.assert_allclose(np.array(actual), expected.numpy(), rtol=1e-4, atol=1e-5)
