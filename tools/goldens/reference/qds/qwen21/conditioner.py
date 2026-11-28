"""Native MLX Qwen3-VL text encoder & conditioner for Qwen Image 2.1.

Checkpoint parameter paths match `Qwen3VLForConditionalGeneration` 1:1 (750 keys).
Text encoder hidden states are extracted after the final decoder layer *before* the final RMSNorm,
as the diffusion transformer was trained on unnormalized representations.
"""

from __future__ import annotations

from itertools import groupby
from typing import Any

import mlx.core as mx
import numpy as np
from mflux.models.common_models.qwen3_vl.qwen3_vl_decoder_layer import Qwen3VLDecoderLayer
from mflux.models.common_models.qwen3_vl.qwen3_vl_rms_norm import Qwen3VLRMSNorm
from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_model import Qwen3VLVisionModel
from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_rotary_embedding import Qwen3VLVisionRotaryEmbedding
from mlx import nn


class _NonParamVisionRotary(Qwen3VLVisionRotaryEmbedding):
    """Vision rotary embedding that does not register `inv_freq` as a learnable parameter."""

    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__(dim=dim, theta=theta)
        del self.inv_freq
        self._inv_freq = mx.array(1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim)))

    @property
    def inv_freq(self) -> mx.array:
        return self._inv_freq


class _TextRotaryEmbedding(nn.Module):
    """Qwen3-VL multimodal rotary embedding."""

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 262144,
        base: float = 5000000.0,
        mrope_section: list[int] | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.mrope_section = mrope_section or [24, 20, 20]
        inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
        self._inv_freq = mx.array(inv_freq)

    def __call__(self, x: mx.array, position_ids: mx.array) -> tuple[mx.array, mx.array]:
        if position_ids.ndim == 2:
            position_ids = mx.broadcast_to(position_ids[None, :, :], (3, *position_ids.shape))

        pos = position_ids.astype(mx.float32)
        freqs = pos[:, :, :, None] * self._inv_freq[None, None, None, :]
        mixed = freqs[0]
        frequency_index = mx.arange(self._inv_freq.shape[0])
        for axis in (1, 2):
            section_end = self.mrope_section[axis] * 3
            axis_mask = (frequency_index % 3 == axis) & (frequency_index < section_end)
            mixed = mx.where(axis_mask[None, None, :], freqs[axis], mixed)

        emb = mx.concatenate([mixed, mixed], axis=-1)
        return mx.cos(emb), mx.sin(emb)


class Qwen21LanguageModel(nn.Module):
    """Qwen3 language model component matching `model.language_model.*`."""

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 4096,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 12288,
        max_position_embeddings: int = 262144,
        rope_theta: float = 5000000.0,
        rms_norm_eps: float = 1e-06,
        mrope_section: list[int] | None = None,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [
            Qwen3VLDecoderLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                head_dim=head_dim,
                max_position_embeddings=max_position_embeddings,
                rope_theta=rope_theta,
                mrope_section=mrope_section or [24, 20, 20],
                attention_bias=False,
                rms_norm_eps=rms_norm_eps,
                intermediate_size=intermediate_size,
            )
            for _ in range(num_hidden_layers)
        ]
        self.norm = Qwen3VLRMSNorm(hidden_size, eps=rms_norm_eps)
        self.rotary_emb = _TextRotaryEmbedding(
            dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            base=rope_theta,
            mrope_section=mrope_section,
        )


class Qwen21Model(nn.Module):
    """Combined language and vision models matching `model.*`."""

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 4096,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 12288,
        max_position_embeddings: int = 262144,
        rope_theta: float = 5000000.0,
        rms_norm_eps: float = 1e-06,
        mrope_section: list[int] | None = None,
        visual_depth: int = 27,
        visual_hidden_size: int = 1152,
        visual_num_heads: int = 16,
        visual_intermediate_size: int = 4304,
        visual_patch_size: int = 16,
        visual_temporal_patch_size: int = 2,
        visual_in_channels: int = 3,
        visual_spatial_merge_size: int = 2,
        visual_num_position_embeddings: int = 2304,
        deepstack_visual_indexes: list[int] | None = None,
    ):
        super().__init__()
        self.language_model = Qwen21LanguageModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            mrope_section=mrope_section,
        )
        self.visual = Qwen3VLVisionModel(
            patch_size=visual_patch_size,
            temporal_patch_size=visual_temporal_patch_size,
            in_channels=visual_in_channels,
            hidden_size=visual_hidden_size,
            num_heads=visual_num_heads,
            intermediate_size=visual_intermediate_size,
            depth=visual_depth,
            spatial_merge_size=visual_spatial_merge_size,
            num_position_embeddings=visual_num_position_embeddings,
            out_hidden_size=hidden_size,
            deepstack_visual_indexes=(
                deepstack_visual_indexes
                if deepstack_visual_indexes is not None
                else ([8, 16, 24] if visual_depth >= 27 else [min(1, visual_depth - 1)])
            ),
            hidden_act="gelu_pytorch_tanh",
        )
        self.visual.rotary_pos_emb = _NonParamVisionRotary(
            visual_hidden_size // visual_num_heads // 2
        )


def build_position_ids(
    *,
    input_ids: mx.array,
    mm_token_type_ids: mx.array,
    image_grid_thw: mx.array,
    attention_mask: mx.array | None,
    spatial_merge_size: int,
) -> mx.array:
    """Build Qwen3-VL temporal/height/width positions for image prompts."""
    ids = np.asarray(input_ids)
    token_types = np.asarray(mm_token_type_ids)
    if attention_mask is None:
        mask = np.ones_like(ids, dtype=bool)
    else:
        mask = np.asarray(attention_mask).astype(bool)
    grids = np.asarray(image_grid_thw)
    positions = np.zeros((3, ids.shape[0], ids.shape[1]), dtype=np.int32)
    grid_index = 0

    for batch_index in range(ids.shape[0]):
        valid_indices = np.flatnonzero(mask[batch_index])
        valid_types = token_types[batch_index, valid_indices]
        current_position = 0
        chunks: list[np.ndarray] = []

        for modality, grouped in groupby(enumerate(valid_types.tolist()), key=lambda item: item[1]):
            group = list(grouped)
            group_length = len(group)
            if modality == 0:
                text_positions = np.arange(group_length, dtype=np.int32) + current_position
                chunks.append(np.broadcast_to(text_positions[None, :], (3, group_length)))
                current_position += group_length
                continue
            if modality != 1:
                raise ValueError(
                    f"Qwen Image 2.1 only accepts text and image tokens, got modality {modality}."
                )
            if grid_index >= len(grids):
                raise ValueError("Image token groups outnumber image_grid_thw entries.")

            temporal, height, width = (int(value) for value in grids[grid_index])
            grid_index += 1
            llm_height = height // spatial_merge_size
            llm_width = width // spatial_merge_size
            expected_tokens = temporal * llm_height * llm_width
            if group_length != expected_tokens:
                raise ValueError(
                    f"Image token group has {group_length} slots but its grid requires {expected_tokens}."
                )

            temporal_ids, height_ids, width_ids = np.meshgrid(
                np.arange(temporal, dtype=np.int32),
                np.arange(llm_height, dtype=np.int32),
                np.arange(llm_width, dtype=np.int32),
                indexing="ij",
            )
            vision_positions = np.stack([temporal_ids, height_ids, width_ids]).reshape(3, -1)
            chunks.append(vision_positions + current_position)
            current_position += max(height, width) // spatial_merge_size

        if chunks:
            positions[:, batch_index, valid_indices] = np.concatenate(chunks, axis=1)

    if grid_index != len(grids):
        raise ValueError("image_grid_thw entries outnumber image token groups.")
    return mx.array(positions)


def _replace_visual_tokens(
    hidden_states: mx.array,
    visual_positions: mx.array,
    visual_features: mx.array,
    *,
    add: bool,
) -> mx.array:
    positions = np.asarray(visual_positions).reshape(-1).astype(bool)
    feature_count = int(visual_features.shape[0])
    slot_count = int(positions.sum())
    if slot_count != feature_count:
        raise ValueError(
            f"Image features and image tokens do not match: {feature_count} features for {slot_count} tokens."
        )

    flattened = hidden_states.reshape(-1, hidden_states.shape[-1])
    output = []
    feature_index = 0
    for index, is_visual in enumerate(positions):
        if is_visual:
            feature = visual_features[feature_index]
            output.append(flattened[index] + feature if add else feature)
            feature_index += 1
        else:
            output.append(flattened[index])
    return mx.stack(output).reshape(hidden_states.shape)


class Qwen21TextEncoder(nn.Module):
    """Full Qwen3-VL text and multimodal encoder matching official checkpoint layout (750 keys)."""

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 4096,
        num_hidden_layers: int = 36,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 12288,
        max_position_embeddings: int = 262144,
        rope_theta: float = 5000000.0,
        rms_norm_eps: float = 1e-06,
        mrope_section: list[int] | None = None,
        visual_depth: int = 27,
        visual_hidden_size: int = 1152,
        visual_num_heads: int = 16,
        visual_intermediate_size: int = 4304,
        visual_patch_size: int = 16,
        visual_temporal_patch_size: int = 2,
        visual_in_channels: int = 3,
        visual_spatial_merge_size: int = 2,
        visual_num_position_embeddings: int = 2304,
        deepstack_visual_indexes: list[int] | None = None,
        image_token_id: int = 151655,
        **kwargs: Any,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.image_token_id = image_token_id
        self.model = Qwen21Model(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            mrope_section=mrope_section,
            visual_depth=visual_depth,
            visual_hidden_size=visual_hidden_size,
            visual_num_heads=visual_num_heads,
            visual_intermediate_size=visual_intermediate_size,
            visual_patch_size=visual_patch_size,
            visual_temporal_patch_size=visual_temporal_patch_size,
            visual_in_channels=visual_in_channels,
            visual_spatial_merge_size=visual_spatial_merge_size,
            visual_num_position_embeddings=visual_num_position_embeddings,
            deepstack_visual_indexes=deepstack_visual_indexes,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
        pixel_values: mx.array | None = None,
        image_grid_thw: mx.array | None = None,
        mm_token_type_ids: mx.array | None = None,
    ) -> mx.array:
        """Return the final decoder-layer state before the language model's RMSNorm."""
        batch_size, seq_len = input_ids.shape
        inputs_embeds = self.model.language_model.embed_tokens(input_ids)
        image_positions = input_ids == self.image_token_id
        deepstack_visual_embeds: list[mx.array] | None = None

        if pixel_values is not None and image_grid_thw is not None:
            image_embeds, deepstack_visual_embeds = self.model.visual(
                pixel_values,
                image_grid_thw,
                return_deepstack=True,
            )
            inputs_embeds = _replace_visual_tokens(
                inputs_embeds,
                image_positions,
                image_embeds,
                add=False,
            )

        if attention_mask is None:
            attention_mask = mx.ones((batch_size, seq_len), dtype=mx.int32)

        mask_dtype = inputs_embeds.dtype
        padding_mask = mx.where(
            attention_mask == 1,
            mx.zeros(attention_mask.shape, dtype=mask_dtype),
            mx.full(attention_mask.shape, -float("inf"), dtype=mask_dtype),
        )[:, None, None, :]

        indices = mx.arange(seq_len, dtype=mx.int32)
        triangular = mx.where(
            indices[None, :] > indices[:, None],
            mx.full((seq_len, seq_len), -float("inf"), dtype=mask_dtype),
            mx.zeros((seq_len, seq_len), dtype=mask_dtype),
        )[None, None, :, :]
        attention_mask_4d = triangular + padding_mask

        if image_grid_thw is not None and mm_token_type_ids is not None:
            position_ids = build_position_ids(
                input_ids=input_ids,
                mm_token_type_ids=mm_token_type_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                spatial_merge_size=self.model.visual.spatial_merge_size,
            )
        else:
            sequential = mx.broadcast_to(mx.arange(seq_len)[None, :], (batch_size, seq_len))
            position_ids = mx.broadcast_to(sequential[None, :, :], (3, batch_size, seq_len))
        position_embeddings = self.model.language_model.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        for layer_index, layer in enumerate(self.model.language_model.layers):
            layer_output = layer(hidden_states, attention_mask_4d, position_embeddings)
            hidden_states = layer_output[0] if isinstance(layer_output, tuple) else layer_output
            if deepstack_visual_embeds is not None and layer_index < len(deepstack_visual_embeds):
                hidden_states = _replace_visual_tokens(
                    hidden_states,
                    image_positions,
                    deepstack_visual_embeds[layer_index],
                    add=True,
                )

        return hidden_states


SYS_PROMPT = "Comprehend and analyze the provided prompt."
DROP_IDX = 14
IMAGE_PAD_TOKEN_ID = 151655


def format_prompt(prompt: str, num_images: int = 0) -> str:
    """Format user prompt with system prompt and multimodal tags."""
    if num_images == 0:
        return (
            f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    replace = "<image1><|vision_start|><|image_pad|><|vision_end|>"
    for i in range(2, num_images + 1):
        replace += f" <image{i}><|vision_start|><|image_pad|><|vision_end|>"
    return (
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{replace}{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def encode_prompt(
    text_encoder: Qwen21TextEncoder,
    processor: Any,
    prompt: str,
    images: list[Any] | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Encode prompt into embeddings, attention mask, and image slot mask.

    Returns:
        (prompt_embeds, encoder_attention_mask, image_pad_mask)
    """
    condition_images = images or []
    formatted = format_prompt(prompt, num_images=len(condition_images))

    proc_kwargs: dict[str, Any] = {
        "text": [formatted],
        "padding": True,
        "padding_side": "left",
        "return_tensors": "np",
    }
    if condition_images:
        proc_kwargs["images"] = condition_images

    inputs = processor(**proc_kwargs)
    input_ids_np = inputs["input_ids"]
    attention_mask_np = inputs["attention_mask"]

    input_ids = mx.array(input_ids_np)
    attention_mask = mx.array(attention_mask_np)

    pixel_values = mx.array(inputs["pixel_values"]) if "pixel_values" in inputs else None
    image_grid_thw = mx.array(inputs["image_grid_thw"]) if "image_grid_thw" in inputs else None
    mm_token_type_ids = mx.array(inputs["mm_token_type_ids"]) if "mm_token_type_ids" in inputs else None

    hidden_states = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
    )

    # Extract valid tokens and drop system prompt prefix (DROP_IDX = 14)
    valid_mask = attention_mask[0].tolist()
    valid_indices = [i for i, v in enumerate(valid_mask) if v]
    valid_hidden = hidden_states[0, mx.array(valid_indices)]
    prompt_embeds = valid_hidden[DROP_IDX:][None, :, :]

    input_ids_list = input_ids[0].tolist()
    valid_ids = [input_ids_list[i] for i in valid_indices]
    image_pad_mask_list = [token_id == IMAGE_PAD_TOKEN_ID for token_id in valid_ids[DROP_IDX:]]
    image_pad_mask = mx.array([image_pad_mask_list])

    encoder_attention_mask = mx.ones((1, prompt_embeds.shape[1]), dtype=mx.bool_)
    return prompt_embeds, encoder_attention_mask, image_pad_mask
