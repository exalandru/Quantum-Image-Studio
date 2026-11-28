"""Qwen Image 2.1 native MLX integration for Quantum Diffusion Server."""

from __future__ import annotations

from typing import Any

from qds.qwen21.config import (
    DEFAULT_HEIGHT,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
    DIMENSION_STEP,
    LATENT_CHANNELS,
    NUM_TRAIN_TIMESTEPS,
    REPO,
    VAE_SCALE_FACTOR,
    qwen_image_21_model_config,
)

_LAZY: dict[str, str] = {
    "Qwen21": "qds.qwen21.model",
    "Qwen21Transformer": "qds.qwen21.transformer",
    "Qwen21TextEncoder": "qds.qwen21.conditioner",
    "Qwen21VAE": "qds.qwen21.vae",
    "Qwen21LatentCreator": "qds.qwen21.latent_creator",
    "Qwen21FlowMatchScheduler": "qds.qwen21.scheduler",
    "Qwen21Tokenizer": "qds.qwen21.tokenizer",
    "Qwen21WeightDefinition": "qds.qwen21.weights",
}

__all__ = [
    "DEFAULT_HEIGHT",
    "DEFAULT_STEPS",
    "DEFAULT_WIDTH",
    "DIMENSION_STEP",
    "LATENT_CHANNELS",
    "NUM_TRAIN_TIMESTEPS",
    "REPO",
    "VAE_SCALE_FACTOR",
    "Qwen21",
    "Qwen21Transformer",
    "Qwen21TextEncoder",
    "Qwen21VAE",
    "Qwen21LatentCreator",
    "Qwen21FlowMatchScheduler",
    "Qwen21Tokenizer",
    "Qwen21WeightDefinition",
    "qwen_image_21_model_config",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(module_name), name)
