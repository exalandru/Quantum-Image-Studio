"""Weight definition and tensor mappings for Qwen Image 2.1."""

from __future__ import annotations

from typing import Any

import mlx.core as mx


def vae_weight_transform(key: str, tensor: mx.array) -> mx.array:
    """Torch's conv layout [out, in, kh, kw] to MLX's [out, kh, kw, in]."""
    if tensor.ndim == 4:
        return tensor.transpose(0, 2, 3, 1)
    return tensor


def text_encoder_weight_transform(key: str, tensor: mx.array) -> mx.array:
    """Torch's Conv3d layout [out, in, kt, kh, kw] to MLX's [out, kt, kh, kw, in]."""
    if tensor.ndim == 5:
        return tensor.transpose(0, 2, 3, 4, 1)
    return tensor


def transformer_weight_transform(key: str, tensor: mx.array) -> mx.array:
    """Identity transform for transformer weights (no conv layers)."""
    return tensor


class Qwen21WeightDefinition:
    """Component and tokenizer definitions for Qwen Image 2.1."""

    @staticmethod
    def get_components() -> list:
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.common.weights.loading.weight_definition import ComponentDefinition

        return [
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                precision=ModelConfig.precision,
                weight_files=None,
                mapping_getter=None,
                weight_transform=transformer_weight_transform,
            ),
            ComponentDefinition(
                name="text_encoder",
                hf_subdir="text_encoder",
                precision=ModelConfig.precision,
                weight_files=None,
                mapping_getter=None,
                weight_transform=text_encoder_weight_transform,
            ),
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                precision=ModelConfig.precision,
                weight_files=None,
                mapping_getter=None,
                weight_transform=vae_weight_transform,
            ),
        ]

    @staticmethod
    def get_tokenizers() -> list:
        from mflux.models.common.weights.loading.weight_definition import TokenizerDefinition

        from qds.qwen21.tokenizer import Qwen21Tokenizer

        return [
            TokenizerDefinition(
                name="processor",
                hf_subdir="processor",
                tokenizer_class="AutoProcessor",
                encoder_class=Qwen21Tokenizer,
                max_length=1024,
                download_patterns=["processor/**"],
            ),
        ]

    @staticmethod
    def get_download_patterns(model_name: str | None = None) -> list[str]:
        return [
            "model_index.json",
            "scheduler/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
            "vae/*.safetensors",
            "vae/*.json",
            "processor/**",
        ]

    @staticmethod
    def quantization_predicate(path: str, module: Any) -> bool:
        """MLX quantizes in groups of 64 along the last axis; skip what will not divide."""
        if not hasattr(module, "to_quantized"):
            return False
        weight = getattr(module, "weight", None)
        return weight is not None and weight.shape[-1] % 64 == 0


def verify_loaded(components: dict, modules: dict) -> None:
    """Verify every module received exactly its expected parameters from the checkpoint.

    Identity, not cardinality: `WeightApplier` updates non-strictly, so a renamed or
    reshaped key silently leaves a randomly initialized parameter behind. Counting
    tensors cannot see that — a same-size wrong key set passes. Compare the key sets
    and each tensor's shape instead.
    """
    from mlx.utils import tree_flatten

    for name, module in modules.items():
        expected = {str(k): tuple(v.shape) for k, v in tree_flatten(module.parameters())}  # type: ignore[union-attr]
        found = {str(k): tuple(v.shape) for k, v in tree_flatten(components.get(name) or {})}  # type: ignore[union-attr]

        missing = sorted(set(expected) - set(found))
        unknown = sorted(set(found) - set(expected))
        reshaped = sorted(k for k in set(expected) & set(found) if expected[k] != found[k])

        if not (missing or unknown or reshaped):
            continue

        problems = []
        if missing:
            problems.append(f"{len(missing)} missing (e.g. {', '.join(missing[:3])})")
        if unknown:
            problems.append(f"{len(unknown)} unknown (e.g. {', '.join(unknown[:3])})")
        if reshaped:
            examples = ", ".join(f"{k} expects {expected[k]} but got {found[k]}" for k in reshaped[:3])
            problems.append(f"{len(reshaped)} mis-shaped ({examples})")

        raise ValueError(
            f"Qwen 2.1's {name!r} weights do not match this package's modules: "
            + "; ".join(problems)
            + ". The source's tensor names or shapes are not the ones this package "
            "reads — check that the model path is a diffusers-layout "
            "Qwen-Image-2.1 repository."
        )

