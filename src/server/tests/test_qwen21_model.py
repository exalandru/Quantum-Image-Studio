"""Tests for Qwen Image 2.1 model class and generation."""

from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from qds.qwen21.conditioner import Qwen21TextEncoder
from qds.qwen21.config import LATENTS_MEAN, LATENTS_STD, VAE_OVERRIDES, qwen_image_21_model_config
from qds.qwen21.model import Qwen21, prepare_condition_images
from qds.qwen21.transformer import Qwen21Transformer
from qds.qwen21.vae import Qwen21VAE
from qds.qwen21.weights import Qwen21WeightDefinition
from qds.registry import family_structure


def test_qwen21_annotations():
    annotations = Qwen21.__annotations__
    assert annotations["transformer"] == Qwen21Transformer
    assert annotations["text_encoder"] == Qwen21TextEncoder
    assert annotations["vae"] == Qwen21VAE


def test_family_structure_qwen21():
    model_cls, def_cls = family_structure("qwen21")
    assert model_cls is Qwen21
    assert def_cls is Qwen21WeightDefinition


def test_save_model():
    with (
        patch("mflux.models.common.weights.loading.weight_loader.WeightLoader.load") as mock_load,
        patch("mflux.models.common.tokenizer.TokenizerLoader.load_all") as mock_tok,
        patch("mflux.models.common.weights.loading.weight_applier.WeightApplier.apply_and_quantize")
        as mock_apply,
        patch("mflux.models.common.weights.saving.model_saver.ModelSaver.save_model") as mock_save,
    ):

        mock_weights = MagicMock()
        mock_weights.meta_data.quantization_level = 4
        mock_load.return_value = mock_weights
        mock_apply.return_value = 4
        mock_tok.return_value = {"processor": MagicMock()}

        model = Qwen21(model_config=qwen_image_21_model_config())
        model.save_model("/fake/dest")

        mock_save.assert_called_once_with(
            model=model,
            bits=model.bits,
            base_path="/fake/dest",
            weight_definition=Qwen21WeightDefinition,
        )


def test_model_constructs_vae_with_the_published_latent_statistics():
    assert len(LATENTS_MEAN) == len(LATENTS_STD) == 64
    assert VAE_OVERRIDES["latents_mean"] == LATENTS_MEAN
    assert VAE_OVERRIDES["latents_std"] == LATENTS_STD

    applier = "mflux.models.common.weights.loading.weight_applier.WeightApplier.apply_and_quantize"
    with (
        patch("mflux.models.common.weights.loading.weight_loader.WeightLoader.load") as mock_load,
        patch("mflux.models.common.tokenizer.TokenizerLoader.load_all", return_value={}),
        patch(applier, return_value=4),
        patch("qds.qwen21.model.Qwen21Transformer"),
        patch("qds.qwen21.model.Qwen21TextEncoder"),
        patch("qds.qwen21.model.Qwen21VAE") as vae_cls,
    ):
        mock_weights = MagicMock()
        mock_weights.meta_data.quantization_level = 4
        mock_load.return_value = mock_weights

        Qwen21(model_config=qwen_image_21_model_config())

    vae_cls.assert_called_once_with(**VAE_OVERRIDES)


def test_generate_image_txt2img_smoke():
    with (
        patch("mflux.models.common.weights.loading.weight_loader.WeightLoader.load") as mock_load,
        patch("mflux.models.common.tokenizer.TokenizerLoader.load_all") as mock_tok,
        patch("mflux.models.common.weights.loading.weight_applier.WeightApplier.apply_and_quantize")
        as mock_apply,
    ):

        mock_weights = MagicMock()
        mock_weights.meta_data.quantization_level = 4
        mock_load.return_value = mock_weights
        mock_apply.return_value = 4

        # Mock processor tokenizer
        mock_proc = MagicMock()
        mock_proc.side_effect = lambda **kw: {
            "input_ids": np.ones((1, 20), dtype=np.int64),
            "attention_mask": np.ones((1, 20), dtype=np.int64),
        }
        mock_tok.return_value = {"processor": mock_proc}

        model = Qwen21(model_config=qwen_image_21_model_config())

        # Mock submodules so smoke test runs in milliseconds without real forward passes
        model.text_encoder = MagicMock()
        model.text_encoder.return_value = mx.zeros((1, 20, 1024))

        model.transformer = MagicMock()
        model.transformer.return_value = mx.zeros((1, 64, 64))
        model.transformer.transformer_blocks = [MagicMock()]
        model.transformer.causal_condition = True

        model.vae = MagicMock()
        # VAE decode output: (1, 4, 1, H, W) in [-1, 1]
        model.vae.decode.return_value = mx.zeros((1, 4, 1, 128, 128))

        gen = model.generate_image(
            seed=42,
            prompt="a cat",
            num_inference_steps=2,
            height=128,
            width=128,
            guidance=1.0,
        )

        assert gen.image.mode == "RGBA"
        assert gen.image.size == (128, 128)
        assert gen.seed == 42


def test_condition_images_share_geometry_and_vision_flattens_alpha_over_white():
    source = Image.new("RGBA", (64, 32), (255, 0, 0, 0))
    source.putpixel((32, 16), (0, 0, 255, 255))

    vae_images, vision_images, sizes = prepare_condition_images([source], output_resolution=64)

    assert sizes == [(96, 32)]
    assert vae_images[0].size == vision_images[0].size == sizes[0]
    assert vae_images[0].mode == "RGBA"
    assert vision_images[0].mode == "RGB"
    assert vision_images[0].getpixel((0, 0)) == (255, 255, 255)
    assert vision_images[0].getpixel((48, 16))[2] > 0


def test_generate_rejects_more_than_ten_reference_images():
    model = Qwen21.__new__(Qwen21)
    model.model_config = MagicMock()
    model.processor = MagicMock(side_effect=AssertionError("processor should not run"))

    with pytest.raises(ValueError, match="at most 10"):
        model.generate_image(
            seed=1,
            prompt="x",
            width=64,
            height=64,
            num_steps=1,
            condition_image=[Image.new("RGBA", (32, 32)) for _ in range(11)],
        )


def test_generate_image_edit_smoke():
    with (
        patch("mflux.models.common.weights.loading.weight_loader.WeightLoader.load") as mock_load,
        patch("mflux.models.common.tokenizer.TokenizerLoader.load_all") as mock_tok,
        patch("mflux.models.common.weights.loading.weight_applier.WeightApplier.apply_and_quantize")
        as mock_apply,
    ):

        mock_weights = MagicMock()
        mock_weights.meta_data.quantization_level = 4
        mock_load.return_value = mock_weights
        mock_apply.return_value = 4

        mock_proc = MagicMock()
        mock_proc.side_effect = lambda **kw: {
            "input_ids": np.ones((1, 30), dtype=np.int64),
            "attention_mask": np.ones((1, 30), dtype=np.int64),
            "pixel_values": np.zeros((16, 1152), dtype=np.float32),
            "image_grid_thw": np.array([[1, 4, 4]], dtype=np.int64),
        }
        mock_tok.return_value = {"processor": mock_proc}

        model = Qwen21(model_config=qwen_image_21_model_config())

        model.text_encoder = MagicMock()
        model.text_encoder.return_value = mx.zeros((1, 30, 1024))

        model.transformer = MagicMock()
        # Latent seq_len for 128x128 target = 64. Plus condition latents for 64x64 input = 16. Total = 80.
        model.transformer.return_value = mx.zeros((1, 80, 64))
        model.transformer.transformer_blocks = [MagicMock()]
        model.transformer.causal_condition = True

        model.vae = MagicMock()
        model.vae.encode.return_value = mx.zeros((1, 64, 4, 4))
        model.vae.decode.return_value = mx.zeros((1, 4, 1, 128, 128))

        input_img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        gen = model.generate_image(
            seed=42,
            prompt="turn cat into dog",
            num_inference_steps=2,
            height=128,
            width=128,
            guidance=1.0,
            condition_image=input_img,
        )

        assert gen.image.mode == "RGBA"
        assert gen.image.size == (128, 128)
        assert gen.seed == 42


def test_engine_instance_reuse_between_txt2img_and_edit():
    from qds.engine import ModelEngine
    from qds.registry import BASE_SPECS_BY_KEY

    spec = BASE_SPECS_BY_KEY["qwen-image-2.1"]
    engine = ModelEngine()

    fake_model = MagicMock()
    fake_model.callbacks = MagicMock()

    with patch("qds.engine.load_model", return_value=fake_model) as mock_load, \
         patch.object(engine, "_unload_sync") as mock_unload:

        # 1. First ensure txt2img: loads model
        m1 = engine._ensure_model(spec, kind="txt2img")
        assert m1 is fake_model
        assert mock_load.call_count == 1
        assert mock_unload.call_count == 0

        # 2. Next ensure edit: reuses model instance without unloading
        m2 = engine._ensure_model(spec, kind="edit")
        assert m2 is fake_model
        assert mock_load.call_count == 1
        assert mock_unload.call_count == 0
        assert engine._loaded == (spec.key, "edit")

        # 3. Next ensure txt2img again: reuses model instance without unloading
        m3 = engine._ensure_model(spec, kind="txt2img")
        assert m3 is fake_model
        assert mock_load.call_count == 1
        assert mock_unload.call_count == 0
        assert engine._loaded == (spec.key, "txt2img")

