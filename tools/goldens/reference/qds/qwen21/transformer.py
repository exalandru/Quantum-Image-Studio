"""Qwen Image 2.1 Transformer in native MLX.

Direct MLX port of Diffusers' `QwenImage21Transformer2DModel`. Module and parameter
names match the upstream checkpoint layout 1:1 so weights load without renames.

Key architectural features:
1. Unified joint sequence: text tokens and image latents share one sequence. Image latents
   are unpacked and inserted at the vision-language encoder's image slots.
2. Block-causal attention: joint sequence is causal (`q_idx >= kv_idx`), while every image block
   (each condition image and target image) is internally bidirectional (`same_image_block`).
3. `causal_condition`: text and condition-image tokens are modulated from `t = 0`, making
   their activations timestep-independent and cacheable in KV-cache across denoising steps.
4. 3-axis Rotary Position Embeddings (RoPE) over frame, height, width axes.
"""

from __future__ import annotations

import math

import mlx.core as mx
from mlx import nn

NORM_EPS = 1e-6
TIME_PROJ_DIM = 256


def timestep_features(
    timesteps: mx.array,
    dim: int = TIME_PROJ_DIM,
    max_period: int = 10000,
    time_factor: float = 1000.0,
) -> mx.array:
    """Sinusoidal timestep features. `cos` in first half, `sin` in second half."""
    half = dim // 2
    exponent = -math.log(max_period) * mx.arange(half, dtype=mx.float32) / half
    freqs = (time_factor * timesteps.astype(mx.float32))[:, None] * mx.exp(exponent)[None, :]
    return mx.concatenate([mx.cos(freqs), mx.sin(freqs)], axis=-1)


class Qwen21ZeroCenterRMSNorm(nn.Module):
    """RMSNorm whose learnable weight is stored zero-centered: effective scale is `weight + 1`."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        in_dtype = x.dtype
        x_f = x.astype(mx.float32)
        rrms = mx.rsqrt(mx.mean(x_f**2, axis=-1, keepdims=True) + self.eps)
        scale = self.weight.astype(mx.float32) + 1.0
        return (x_f * rrms * scale).astype(in_dtype)


class Qwen21TextProjection(nn.Module):
    """Projects text encoder context into the transformer's inner hidden size."""

    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = Qwen21ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.text_norm(x)
        x = self.in_layer(x)
        x = nn.gelu_approx(x)
        return self.out_layer(x)


class _MLPEmbedder(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.linear_2 = nn.Linear(out_features, out_features, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_2(nn.silu(self.linear_1(x)))


class Qwen21TimestepProjEmbeddings(nn.Module):
    """Sinusoidal projection followed by 2-layer MLP."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = _MLPEmbedder(TIME_PROJ_DIM, embedding_dim)

    def __call__(self, timestep: mx.array, dtype: mx.Dtype) -> mx.array:
        features = timestep_features(timestep).astype(dtype)
        return self.timestep_embedder(features)


class Qwen21SwiGLUFeedForward(nn.Module):
    """SwiGLU feed-forward network with no biases."""

    def __init__(self, hidden_size: int, mlp_hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out(nn.silu(self.gate_layer(x)) * self.proj(x))


def _select_modulation_rows(params: mx.array, target_token_mask: mx.array | None) -> mx.array:
    """Select appropriate modulation row per token (real timestep vs t=0 for condition tokens)."""
    if target_token_mask is None:
        return params[:, None, :]
    real = params[:-1][:, None, :]
    zero = params[-1:][None, :, :]
    mask = target_token_mask.reshape(1, -1, 1)
    return mx.where(mask, real, zero)


class Qwen21AdaLayerNormContinuous(nn.Module):
    """Final adaptive norm with scale-only modulation."""

    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-6):
        super().__init__()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim, bias=False)
        self.eps = eps

    def __call__(self, x: mx.array, temb: mx.array, target_token_mask: mx.array | None = None) -> mx.array:
        scale = self.linear(nn.silu(temb)).astype(x.dtype)
        scale = _select_modulation_rows(scale, target_token_mask)
        normed = mx.fast.layer_norm(x, None, None, self.eps)
        return normed * (1.0 + scale)


def apply_rotary_emb(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotary embedding application using real arithmetic."""
    orig_shape = x.shape
    x_pairs = x.reshape(*x.shape[:-1], -1, 2)
    x0, x1 = x_pairs[..., 0], x_pairs[..., 1]
    cos_exp = cos[None, :, None, :]
    sin_exp = sin[None, :, None, :]
    out0 = x0 * cos_exp - x1 * sin_exp
    out1 = x0 * sin_exp + x1 * cos_exp
    return mx.stack([out0, out1], axis=-1).reshape(orig_shape).astype(x.dtype)


class Qwen21Rope:
    """3-axis (frame, height, width) rotary embeddings table generator."""

    def __init__(self, theta: int = 10000, axes_dim: tuple[int, ...] = (16, 56, 56)):
        self.theta = theta
        self.axes_dim = axes_dim
        pos_index = mx.arange(8192)
        neg_index = mx.arange(1024)[::-1] * -1 - 1
        all_indices = mx.concatenate([pos_index, neg_index], axis=0)

        self.cos_tables: list[mx.array] = []
        self.sin_tables: list[mx.array] = []
        for dim in axes_dim:
            scale = 1.0 / (theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
            angles = mx.outer(all_indices.astype(mx.float32), scale)
            self.cos_tables.append(mx.cos(angles))
            self.sin_tables.append(mx.sin(angles))

    def __call__(
        self, img_shapes: list[tuple[int, int, int]], image_pad_mask: list[bool]
    ) -> tuple[mx.array, mx.array]:
        frame_index = []
        image_height_index, image_width_index = [], []
        cursor, position = 0, 0
        total_len = len(image_pad_mask)

        for _, height, width in img_shapes:
            block_start = image_pad_mask.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)

            image_height_index.extend(
                [h for h in range(-(height - height // 2), height // 2) for _ in range(width)]
            )
            image_width_index.extend(
                [w for _ in range(height) for w in range(-(width - width // 2), width // 2)]
            )

        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))

        frame_idx = mx.array(frame_index)
        height_idx = mx.array(frame_index)
        width_idx = mx.array(frame_index)
        mask_indices = [i for i, v in enumerate(image_pad_mask) if v]
        for i, h_val, w_val in zip(mask_indices, image_height_index, image_width_index, strict=True):
            height_idx[i] = h_val
            width_idx[i] = w_val

        cos_out = mx.concatenate(
            [self.cos_tables[0][frame_idx], self.cos_tables[1][height_idx], self.cos_tables[2][width_idx]],
            axis=-1,
        )
        sin_out = mx.concatenate(
            [self.sin_tables[0][frame_idx], self.sin_tables[1][height_idx], self.sin_tables[2][width_idx]],
            axis=-1,
        )
        return cos_out, sin_out


class Qwen21Attention(nn.Module):
    """Qwen 2.1 Multi-Head Attention module matching checkpoint keys."""

    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = heads * dim_head
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = [nn.Linear(self.inner_dim, dim, bias=False)]
        self.norm_q = nn.RMSNorm(dim_head, eps=eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array | None = None,
        layer_cache: list[mx.array | None] | None = None,
        kv_cache_mode: str | None = None,
        prefix_len: int = 0,
    ) -> mx.array:
        B, S, _ = x.shape
        q = self.norm_q(self.to_q(x).reshape(B, S, self.heads, self.dim_head))
        k = self.norm_k(self.to_k(x).reshape(B, S, self.heads, self.dim_head))
        v = self.to_v(x).reshape(B, S, self.heads, self.dim_head)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if layer_cache is not None:
            if kv_cache_mode == "extract":
                layer_cache[0] = k[:, :prefix_len]
                layer_cache[1] = v[:, :prefix_len]
            elif kv_cache_mode == "cached":
                k = mx.concatenate([layer_cache[0], k], axis=1)
                v = mx.concatenate([layer_cache[1], v], axis=1)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(self.dim_head)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, S, self.inner_dim)
        return self.to_out[0](attn)


class Qwen21TransformerBlock(nn.Module):
    """Single-stream transformer block."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.attn = Qwen21Attention(dim, num_attention_heads, attention_head_dim, eps=eps)
        self.img_mlp = Qwen21SwiGLUFeedForward(dim, dim * mlp_ratio)

    def __call__(
        self,
        x: mx.array,
        modulation: mx.array,
        cos: mx.array,
        sin: mx.array,
        target_token_mask: mx.array | None = None,
        mask: mx.array | None = None,
        layer_cache: list[mx.array | None] | None = None,
        kv_cache_mode: str | None = None,
        prefix_len: int = 0,
    ) -> mx.array:
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        scale1, gate1 = mx.split(mod1, 2, axis=-1)
        scale2, gate2 = mx.split(mod2, 2, axis=-1)

        scale1 = _select_modulation_rows(scale1, target_token_mask)
        gate1 = _select_modulation_rows(gate1, target_token_mask)
        scale2 = _select_modulation_rows(scale2, target_token_mask)
        gate2 = _select_modulation_rows(gate2, target_token_mask)

        norm1 = mx.fast.layer_norm(x, None, None, self.eps)
        x_mod1 = norm1 * (1.0 + scale1)
        attn_out = self.attn(
            x_mod1,
            cos,
            sin,
            mask=mask,
            layer_cache=layer_cache,
            kv_cache_mode=kv_cache_mode,
            prefix_len=prefix_len,
        )
        x = x + mx.tanh(gate1) * attn_out

        norm2 = mx.fast.layer_norm(x, None, None, self.eps)
        x_mod2 = norm2 * (1.0 + scale2)
        mlp_out = self.img_mlp(x_mod2)
        x = x + mx.tanh(gate2) * mlp_out
        return x


class Qwen21Transformer(nn.Module):
    """Native MLX implementation of Qwen Image 2.1 single-stream Transformer."""

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: int | None = 64,
        num_layers: int = 32,
        attention_head_dim: int = 128,
        num_attention_heads: int = 32,
        context_in_dim: int = 4096,
        mlp_ratio: int = 3,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
        eps: float = 1e-6,
        causal_condition: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.num_layers = num_layers
        self.causal_condition = causal_condition

        self.pos_embed = Qwen21Rope(theta=10000, axes_dim=axes_dims_rope)
        self.time_text_embed = Qwen21TimestepProjEmbeddings(self.inner_dim)
        self.txt_in = Qwen21TextProjection(context_in_dim, self.inner_dim, eps=eps)
        self.img_in = nn.Linear(in_channels * patch_size * patch_size, self.inner_dim, bias=False)

        # Modulation projection shared across all blocks: [Identity, Linear]
        self.modulation = [nn.Identity(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False)]

        self.transformer_blocks = [
            Qwen21TransformerBlock(
                self.inner_dim,
                num_attention_heads,
                attention_head_dim,
                mlp_ratio=mlp_ratio,
                eps=eps,
            )
            for _ in range(num_layers)
        ]

        self.norm_out = Qwen21AdaLayerNormContinuous(self.inner_dim, self.inner_dim, eps=eps)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        timestep: mx.array,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: mx.array,
        encoder_hidden_states_mask: mx.array | None = None,
        kv_cache: list[list[mx.array | None]] | None = None,
        kv_cache_mode: str | None = None,
    ) -> mx.array:
        B = hidden_states.shape[0]
        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        img_mask_list = img_mask[0].tolist()
        repeats = [4 if m else 1 for m in img_mask_list]
        image_pad_mask = []
        for m, rep in zip(img_mask_list, repeats, strict=True):
            image_pad_mask.extend([bool(m)] * rep)

        # Target tokens
        target_tokens = math.prod(img_shapes[0][-1])
        zeros_pad = mx.zeros((B, target_tokens // 4, encoder_hidden_states.shape[2]))
        concat_vlm = mx.concatenate([encoder_hidden_states, zeros_pad], axis=1)

        repeated_list = []
        for i, rep in enumerate(repeats):
            repeated_list.append(mx.repeat(concat_vlm[:, i : i + 1, :], rep, axis=1))
        joint_hidden_states = mx.concatenate(repeated_list, axis=1)

        img_pos = [i for i, v in enumerate(image_pad_mask) if v]
        joint_hidden_states[:, mx.array(img_pos), :] = hidden_states

        cos, sin = self.pos_embed(img_shapes[0], image_pad_mask)

        block_lengths = [math.prod(s) for s in img_shapes[0]]
        block_ids = []
        for b_idx, b_len in enumerate(block_lengths):
            block_ids.extend([b_idx] * b_len)
        image_ids = [-1] * len(image_pad_mask)
        for p, b_id in zip(img_pos, block_ids, strict=True):
            image_ids[p] = b_id
        image_ids_arr = mx.array(image_ids)

        target_token_mask = [False] * len(image_pad_mask)
        for p in img_pos[-block_lengths[-1] :]:
            target_token_mask[p] = True
        target_token_mask_arr = mx.array(target_token_mask)

        prefix_len = int((~target_token_mask_arr).sum().item())

        if self.causal_condition:
            timestep_inp = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)], axis=0)
            modulation_mask = target_token_mask_arr
        else:
            timestep_inp = timestep
            modulation_mask = None

        temb = self.time_text_embed(timestep_inp, hidden_states.dtype)
        modulation = self.modulation[1](nn.silu(temb))

        if kv_cache_mode == "cached":
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            cos = cos[prefix_len:]
            sin = sin[prefix_len:]
            modulation_mask = modulation_mask[prefix_len:]
            attn_mask = None
        else:
            seq_len = len(image_pad_mask)
            q_idx = mx.arange(seq_len)[:, None]
            kv_idx = mx.arange(seq_len)[None, :]
            q_img = image_ids_arr[:, None]
            kv_img = image_ids_arr[None, :]
            same_block = (q_img == kv_img) & (q_img >= 0)
            causal = q_idx >= kv_idx
            allowed = causal | same_block
            attn_mask = allowed[None, None, :, :]

        for i, block in enumerate(self.transformer_blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            joint_hidden_states = block(
                joint_hidden_states,
                modulation,
                cos,
                sin,
                target_token_mask=modulation_mask,
                mask=attn_mask,
                layer_cache=layer_cache,
                kv_cache_mode=kv_cache_mode,
                prefix_len=prefix_len,
            )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        out = self.proj_out(joint_hidden_states)
        return out


class Qwen21KVCache(list):
    """KV cache container for Qwen21Transformer layers."""

    def __init__(self, num_layers: int):
        super().__init__([[None, None] for _ in range(num_layers)])

