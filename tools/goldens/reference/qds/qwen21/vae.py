"""Native MLX implementation of AutoencoderKLQwenImage21.

Preserves 4 channels end-to-end (RGBA support) with 16x spatial compression ratio.
Checkpoint parameter paths match upstream Diffusers AutoencoderKLQwenImage21 1:1.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
from mlx import nn


class Qwen21CausalConv(nn.Module):
    """2D convolution adapted for 5D (B, C, T, H, W) image tensors with T=1."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        super().__init__()
        self.stride = stride
        self.padding = padding
        scale = math.sqrt(1.0 / (in_channels * kernel_size * kernel_size))
        self.weight = mx.random.uniform(-scale, scale, (out_channels, kernel_size, kernel_size, in_channels))
        self.bias = mx.zeros((out_channels,))

    def __call__(self, x: mx.array) -> mx.array:
        B, C, T, H, W = x.shape
        x_2d = x.reshape(B * T, C, H, W).transpose(0, 2, 3, 1)
        y = mx.conv2d(x_2d, self.weight, stride=self.stride, padding=self.padding) + self.bias
        y = y.transpose(0, 3, 1, 2).reshape(B, -1, T, y.shape[1], y.shape[2])
        return y


class Qwen21RMSNorm(nn.Module):
    """Channel-first RMS normalization matching QwenImage21RMS_norm."""

    def __init__(self, dim: int, images: bool = True):
        super().__init__()
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.gamma = mx.ones(shape)
        self.scale = dim**0.5

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        norm = mx.sqrt(mx.sum(x_f**2, axis=1, keepdims=True) + 1e-12)
        normalized = x_f / norm
        return (normalized * self.scale * self.gamma).astype(x.dtype)


class Qwen21ResidualBlock(nn.Module):
    """Residual block with two causal convolutions and RMS norms."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = Qwen21RMSNorm(in_dim, images=False)
        self.conv1 = Qwen21CausalConv(in_dim, out_dim, 3, padding=1)
        self.norm2 = Qwen21RMSNorm(out_dim, images=False)
        self.conv2 = Qwen21CausalConv(out_dim, out_dim, 3, padding=1)
        if in_dim != out_dim:
            self.conv_shortcut = Qwen21CausalConv(in_dim, out_dim, 1)
        else:
            self.conv_shortcut = None

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        x = self.norm1(x)
        x = nn.silu(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = nn.silu(x)
        x = self.conv2(x)
        return x + h


class Qwen21AttentionBlock(nn.Module):
    """Self-attention block within VAE mid_block."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = Qwen21RMSNorm(dim, images=True)
        self.to_qkv = nn.Module()
        self.to_qkv.weight = mx.zeros((dim * 3, 1, 1, dim))
        self.to_qkv.bias = mx.zeros((dim * 3,))
        self.proj = nn.Module()
        self.proj.weight = mx.zeros((dim, 1, 1, dim))
        self.proj.bias = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        B, C, T, H, W = x.shape
        x_2d = x.transpose(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x_norm = self.norm(x_2d).transpose(0, 2, 3, 1)
        qkv = mx.conv2d(x_norm, self.to_qkv.weight) + self.to_qkv.bias
        qkv = qkv.reshape(B * T, H * W, 3 * C)
        q, k, v = mx.split(qkv, 3, axis=-1)
        scale = 1.0 / math.sqrt(C)
        attn = mx.fast.scaled_dot_product_attention(
            q[:, None, :, :], k[:, None, :, :], v[:, None, :, :], scale=scale
        )
        attn = attn.squeeze(1).reshape(B * T, H, W, C)
        out = mx.conv2d(attn, self.proj.weight) + self.proj.bias
        out = out.transpose(0, 3, 1, 2).reshape(B, C, T, H, W)
        return out + identity


class Qwen21MidBlock(nn.Module):
    """Mid-block containing residual blocks and self-attention."""

    def __init__(self, dim: int, dropout: float = 0.0, num_layers: int = 1):
        super().__init__()
        self.attentions = [Qwen21AttentionBlock(dim) for _ in range(num_layers)]
        self.resnets = [Qwen21ResidualBlock(dim, dim, dropout=dropout) for _ in range(num_layers + 1)]

    def __call__(self, x: mx.array) -> mx.array:
        x = self.resnets[0](x)
        for attn, resnet in zip(self.attentions, self.resnets[1:], strict=True):
            x = attn(x)
            x = resnet(x)
        return x


class Qwen21Resample(nn.Module):
    """Spatial downsampling or upsampling with checkpoint-compatible parameter naming."""

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None):
        super().__init__()
        self.mode = mode
        out_dim = upsample_out_dim or (dim // 2)

        # Uses a list `[None, conv]` so parameter key path is `resample.1.weight` / `bias`
        self.resample = [None, nn.Module()]
        if "upsample" in mode:
            self.resample[1].weight = mx.zeros((out_dim, 3, 3, dim))
            self.resample[1].bias = mx.zeros((out_dim,))
        elif "downsample" in mode:
            self.resample[1].weight = mx.zeros((dim, 3, 3, dim))
            self.resample[1].bias = mx.zeros((dim,))

        if mode == "upsample3d":
            self.time_conv = Qwen21CausalConv(dim, dim * 2, 1)
        elif mode == "downsample3d":
            self.time_conv = Qwen21CausalConv(dim, dim, 1)
        else:
            self.time_conv = None

    def __call__(self, x: mx.array) -> mx.array:
        if "upsample" in self.mode:
            # 2x nearest neighbor spatial upsample
            x_up = mx.repeat(mx.repeat(x, 2, axis=3), 2, axis=4)
            x_2d = x_up.squeeze(2).transpose(0, 2, 3, 1)
            y = mx.conv2d(x_2d, self.resample[1].weight, stride=1, padding=1) + self.resample[1].bias
            return y.transpose(0, 3, 1, 2)[:, :, None, :, :]
        elif "downsample" in self.mode:
            x_pad = mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, 1), (0, 1)])
            x_2d = x_pad.squeeze(2).transpose(0, 2, 3, 1)
            y = mx.conv2d(x_2d, self.resample[1].weight, stride=2, padding=0) + self.resample[1].bias
            return y.transpose(0, 3, 1, 2)[:, :, None, :, :]
        return x


def _avg_down_3d(
    x: mx.array, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1
) -> mx.array:
    factor = factor_t * factor_s * factor_s
    group_size = in_channels * factor // out_channels
    pad_t = (factor_t - x.shape[2] % factor_t) % factor_t
    if pad_t > 0:
        x = mx.pad(x, [(0, 0), (0, 0), (pad_t, 0), (0, 0), (0, 0)])
    B, C, T, H, W = x.shape
    x = x.reshape(B, C, T // factor_t, factor_t, H // factor_s, factor_s, W // factor_s, factor_s)
    x = x.transpose(0, 1, 3, 5, 7, 2, 4, 6)
    x = x.reshape(B, C * factor, T // factor_t, H // factor_s, W // factor_s)
    x = x.reshape(B, out_channels, group_size, T // factor_t, H // factor_s, W // factor_s)
    return mx.mean(x, axis=2)


def _dup_up_3d(
    x: mx.array,
    in_channels: int,
    out_channels: int,
    factor_t: int,
    factor_s: int = 1,
    first_chunk: bool = False,
) -> mx.array:
    factor = factor_t * factor_s * factor_s
    repeats = out_channels * factor // in_channels
    B, C, T, H, W = x.shape
    x = mx.repeat(x, repeats, axis=1)
    x = x.reshape(B, out_channels, factor_t, factor_s, factor_s, T, H, W)
    x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
    x = x.reshape(B, out_channels, T * factor_t, H * factor_s, W * factor_s)
    if first_chunk:
        x = x[:, :, factor_t - 1 :, :, :]
    return x


class Qwen21ResidualDownBlock(nn.Module):
    """Encoder downsampling stage with shortcut and residual blocks."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.factor_t = 2 if temperal_downsample else 1
        self.factor_s = 2 if down_flag else 1

        resnets = []
        cur_dim = in_dim
        for _ in range(num_res_blocks):
            resnets.append(Qwen21ResidualBlock(cur_dim, out_dim, dropout=dropout))
            cur_dim = out_dim
        self.resnets = resnets

        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = Qwen21Resample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def __call__(self, x: mx.array) -> mx.array:
        x_copy = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        shortcut = _avg_down_3d(x_copy, self.in_dim, self.out_dim, self.factor_t, self.factor_s)
        return x + shortcut


class Qwen21ResidualUpBlock(nn.Module):
    """Decoder upsampling stage with shortcut and residual blocks."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.factor_t = 2 if temperal_upsample else 1
        self.factor_s = 2 if up_flag else 1
        self.up_flag = up_flag

        resnets = []
        cur_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(Qwen21ResidualBlock(cur_dim, out_dim, dropout=dropout))
            cur_dim = out_dim
        self.resnets = resnets

        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = Qwen21Resample(out_dim, mode=mode, upsample_out_dim=out_dim)
        else:
            self.upsampler = None

    def __call__(self, x: mx.array, first_chunk: bool = False) -> mx.array:
        x_copy = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        if self.up_flag:
            shortcut = _dup_up_3d(
                x_copy,
                self.in_dim,
                self.out_dim,
                self.factor_t,
                self.factor_s,
                first_chunk=first_chunk,
            )
            x = x + shortcut
        return x


class Qwen21Encoder(nn.Module):
    """3D VAE Encoder module matching `encoder.*` checkpoint keys."""

    def __init__(
        self,
        in_channels: int = 4,
        dim: int = 96,
        z_dim: int = 64,
        dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        temperal_downsample: tuple[bool, ...] = (False, True, True, True),
        dropout: float = 0.0,
    ):
        super().__init__()
        dims = [dim * u for u in (1, *dim_mult)]
        self.conv_in = Qwen21CausalConv(in_channels, dims[0], 3, padding=1)

        down_blocks = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            down_blocks.append(
                Qwen21ResidualDownBlock(
                    in_d,
                    out_d,
                    num_res_blocks,
                    temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                    down_flag=i != len(dim_mult) - 1,
                    dropout=dropout,
                )
            )
        self.down_blocks = down_blocks
        self.mid_block = Qwen21MidBlock(dims[-1], dropout=dropout)
        self.norm_out = Qwen21RMSNorm(dims[-1], images=False)
        self.conv_out = Qwen21CausalConv(dims[-1], 2 * z_dim, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        x = self.norm_out(x)
        x = nn.silu(x)
        x = self.conv_out(x)
        return x


class Qwen21Decoder(nn.Module):
    """3D VAE Decoder module matching `decoder.*` checkpoint keys."""

    def __init__(
        self,
        out_channels: int = 4,
        dim: int = 144,
        z_dim: int = 64,
        dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        temperal_upsample: tuple[bool, ...] = (True, True, True, False),
        dropout: float = 0.0,
    ):
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult[::-1])]
        self.conv_in = Qwen21CausalConv(z_dim, dims[0], 3, padding=1)
        self.mid_block = Qwen21MidBlock(dims[0], dropout=dropout)

        up_blocks = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            up_flag = i != len(dim_mult) - 1
            up_blocks.append(
                Qwen21ResidualUpBlock(
                    in_d,
                    out_d,
                    num_res_blocks,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                    dropout=dropout,
                )
            )
        self.up_blocks = up_blocks
        self.norm_out = Qwen21RMSNorm(dims[-1], images=False)
        self.conv_out = Qwen21CausalConv(dims[-1], out_channels, 3, padding=1)

    def __call__(self, x: mx.array, first_chunk: bool = True) -> mx.array:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x, first_chunk=first_chunk)
        x = self.norm_out(x)
        x = nn.silu(x)
        x = self.conv_out(x)
        return x


class Qwen21VAE(nn.Module):
    """Complete native MLX AutoencoderKL for Qwen Image 2.1."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_dim: int = 96,
        decoder_base_dim: int = 144,
        z_dim: int = 64,
        dim_mult: tuple[int, ...] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        temperal_downsample: tuple[bool, ...] = (False, True, True, True),
        latents_mean: list[float] | None = None,
        latents_std: list[float] | None = None,
        dropout: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__()
        self.spatial_compression_ratio = 2 ** (len(dim_mult) - 1)
        self.z_dim = z_dim

        self.encoder = Qwen21Encoder(
            in_channels=in_channels,
            dim=base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_downsample=temperal_downsample,
            dropout=dropout,
        )

        self.quant_conv = nn.Module()
        self.quant_conv.weight = mx.zeros((2 * z_dim, 1, 1, 2 * z_dim))
        self.quant_conv.bias = mx.zeros((2 * z_dim,))

        self.post_quant_conv = nn.Module()
        self.post_quant_conv.weight = mx.zeros((z_dim, 1, 1, z_dim))
        self.post_quant_conv.bias = mx.zeros((z_dim,))

        temperal_upsample = temperal_downsample[::-1]
        self.decoder = Qwen21Decoder(
            out_channels=out_channels,
            dim=decoder_base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_upsample=temperal_upsample,
            dropout=dropout,
        )

        self._latents_mean = mx.array(latents_mean or [0.0] * z_dim).reshape(1, z_dim, 1, 1, 1)
        self._latents_std = mx.array(latents_std or [1.0] * z_dim).reshape(1, z_dim, 1, 1, 1)

    def encode(self, x: mx.array) -> mx.array:
        """Encode image tensor `(B, 4, 1, H, W)` or `(B, 4, H, W)` into latents."""
        if x.ndim == 4:
            x = x[:, :, None, :, :]
        h = self.encoder(x)
        B, C2, T, H, W = h.shape
        h_2d = h.squeeze(2).transpose(0, 2, 3, 1)
        enc = mx.conv2d(h_2d, self.quant_conv.weight) + self.quant_conv.bias
        enc = enc.transpose(0, 3, 1, 2)[:, :, None, :, :]
        mean, _ = mx.split(enc, 2, axis=1)
        latents = (mean - self._latents_mean) / self._latents_std
        return latents

    def decode(self, z: mx.array) -> mx.array:
        """Decode latents `(B, 64, 1, H, W)` or `(B, 64, H, W)` back to 4-channel image in [-1, 1]."""
        if z.ndim == 4:
            z = z[:, :, None, :, :]
        z = z * self._latents_std + self._latents_mean
        B, C, T, H, W = z.shape
        z_2d = z.squeeze(2).transpose(0, 2, 3, 1)
        x = mx.conv2d(z_2d, self.post_quant_conv.weight) + self.post_quant_conv.bias
        x = x.transpose(0, 3, 1, 2)[:, :, None, :, :]
        out = self.decoder(x, first_chunk=True)
        return mx.clip(out, -1.0, 1.0)
