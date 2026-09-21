"""Tests for Qwen Image 2.1 weight definitions and mappings."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx
import pytest

from qds.qwen21.weights import (
    Qwen21WeightDefinition,
    text_encoder_weight_transform,
    transformer_weight_transform,
    vae_weight_transform,
    verify_loaded,
)


def test_components_list():
    components = Qwen21WeightDefinition.get_components()
    names = [c.name for c in components]
    assert names == ["transformer", "text_encoder", "vae"]

    for c in components:
        assert c.hf_subdir == c.name
        assert not c.skip_quantization


def test_tokenizers_list():
    tokenizers = Qwen21WeightDefinition.get_tokenizers()
    assert len(tokenizers) == 1
    t = tokenizers[0]
    assert t.name == "processor"
    assert t.hf_subdir == "processor"


def test_download_patterns():
    patterns = Qwen21WeightDefinition.get_download_patterns()
    assert "model_index.json" in patterns
    assert "transformer/*.safetensors" in patterns
    assert "text_encoder/*.safetensors" in patterns
    assert "vae/*.safetensors" in patterns
    assert "processor/**" in patterns


def test_vae_weight_transform():
    # 4D tensor: [out, in, kh, kw] -> [out, kh, kw, in]
    torch_conv = mx.zeros((16, 4, 3, 3))
    transformed = vae_weight_transform("encoder.conv_in.weight", torch_conv)
    assert transformed.shape == (16, 3, 3, 4)

    # 1D or 2D tensor unchanged
    bias = mx.zeros((16,))
    assert vae_weight_transform("encoder.conv_in.bias", bias).shape == (16,)


def test_text_encoder_weight_transform():
    # 5D tensor (Conv3d patch_embed): [out, in, kt, kh, kw] -> [out, kt, kh, kw, in]
    torch_conv3d = mx.zeros((1152, 3, 2, 16, 16))
    transformed = text_encoder_weight_transform("model.visual.patch_embed.proj.weight", torch_conv3d)
    assert transformed.shape == (1152, 2, 16, 16, 3)

    # 2D linear weight unchanged
    linear_w = mx.zeros((1024, 1024))
    assert text_encoder_weight_transform("linear.weight", linear_w).shape == (1024, 1024)


def test_transformer_weight_transform():
    tensor = mx.zeros((128, 128))
    assert transformer_weight_transform("linear.weight", tensor) is tensor


def test_quantization_predicate():
    class QuantizableMod:
        def __init__(self, in_features):
            self.weight = mx.zeros((256, in_features))

        def to_quantized(self, **kwargs):
            pass

    class NonQuantizableMod:
        def __init__(self):
            self.weight = mx.zeros((256, 64))

    # Divisible by 64
    assert Qwen21WeightDefinition.quantization_predicate("proj", QuantizableMod(64)) is True
    assert Qwen21WeightDefinition.quantization_predicate("proj", QuantizableMod(128)) is True
    # Not divisible by 64
    assert Qwen21WeightDefinition.quantization_predicate("proj", QuantizableMod(50)) is False
    # No to_quantized method
    assert Qwen21WeightDefinition.quantization_predicate("norm", NonQuantizableMod()) is False


def test_verify_loaded_rejects_a_same_size_but_different_key_set():
    """A wrong checkpoint with a coincidentally equal tensor count must not pass."""
    module = MagicMock()
    module.parameters.return_value = {"blocks.0.attn.q.weight": mx.zeros((8, 8))}
    modules = {"transformer": module}

    renamed = {"transformer": {"blocks.0.attn.query.weight": mx.zeros((8, 8))}}
    with pytest.raises(ValueError, match="blocks.0.attn.q.weight"):
        verify_loaded(renamed, modules)


def test_verify_loaded_rejects_a_shape_mismatch_on_a_correctly_named_key():
    """Right name, wrong geometry is a silent random-init risk under strict=False."""
    module = MagicMock()
    module.parameters.return_value = {"blocks.0.attn.q.weight": mx.zeros((8, 8))}
    modules = {"transformer": module}

    reshaped = {"transformer": {"blocks.0.attn.q.weight": mx.zeros((8, 16))}}
    with pytest.raises(ValueError, match=r"\(8, 8\).*\(8, 16\)"):
        verify_loaded(reshaped, modules)


def test_verify_loaded_accepts_an_exact_key_and_shape_match():
    module = MagicMock()
    module.parameters.return_value = {"blocks.0.attn.q.weight": mx.zeros((8, 8))}
    verify_loaded(
        {"transformer": {"blocks.0.attn.q.weight": mx.zeros((8, 8))}},
        {"transformer": module},
    )


def test_verify_loaded_checks_the_full_published_key_inventory():
    fixture_path = Path(__file__).parent / "fixtures" / "qwen21_tensor_index.json"
    index = json.load(open(fixture_path))

    transformer_keys = index["transformer_keys"]
    vae_keys = index["vae_keys"]
    text_encoder_keys = index["text_encoder_keys"]

    # Mock modules with parameters matching expected counts
    mock_transformer = MagicMock()
    mock_transformer.parameters.return_value = {k: mx.zeros(1) for k in transformer_keys}

    mock_vae = MagicMock()
    mock_vae.parameters.return_value = {k: mx.zeros(1) for k in vae_keys}

    mock_text_encoder = MagicMock()
    mock_text_encoder.parameters.return_value = {k: mx.zeros(1) for k in text_encoder_keys}

    modules = {
        "transformer": mock_transformer,
        "vae": mock_vae,
        "text_encoder": mock_text_encoder,
    }

    # When all components have matching counts
    components = {
        "transformer": {k: mx.zeros(1) for k in transformer_keys},
        "vae": {k: mx.zeros(1) for k in vae_keys},
        "text_encoder": {k: mx.zeros(1) for k in text_encoder_keys},
    }
    verify_loaded(components, modules)

    # When a component is missing keys entirely
    bad_components = dict(components)
    bad_components["transformer"] = {"only_one_key": mx.zeros(1)}
    with pytest.raises(ValueError, match="transformer"):
        verify_loaded(bad_components, modules)

