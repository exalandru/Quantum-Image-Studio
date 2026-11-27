"""Exact RoPE inverse frequencies for the goldens.

`1 / base ** (2k / dim)` evaluated with MLX's GPU `pow` is not reproducible across Metal compilers:
MLX's AOT metallib and mlx-swift's JIT kernels round 1-2 ULP apart, and models that offset positions
(Ideogram 4 adds 65536 to image positions) amplify that into visible drift. The Swift engine computes
these frequencies on the host in float64 and rounds once to float32 (`Core/RoPE.swift`); `install()`
makes mflux do exactly the same, so the goldens and the port share one definition.

Call `install()` before any mflux model is constructed.
"""

import mlx.core as mx
import numpy as np


def inverse_frequencies(base: float, dim: int) -> mx.array:
    exponents = np.arange(0, dim, 2, dtype=np.float64) / float(dim)
    return mx.array((1.0 / np.power(np.float64(base), exponents)).astype(np.float32))


def install() -> None:
    from mflux.models.common_models.qwen3_vl import qwen3_vl_rope
    from mflux.models.flux2.model.flux2_text_encoder import qwen3_text_rotary_embedding as qwen3_text_rope
    from mflux.models.ideogram4.model.ideogram4_transformer import rope_embedder as ideogram_rope
    from mflux.models.krea2.model.krea2_transformer import rope_embedder as krea_rope

    def krea_rope_fn(pos: mx.array, dim: int, theta: float) -> mx.array:
        omega = inverse_frequencies(theta, dim)
        out = mx.expand_dims(pos, axis=-1).astype(mx.float32) * mx.expand_dims(omega, axis=0)
        cos, sin = mx.cos(out), mx.sin(out)
        stacked = mx.stack([cos, -sin, sin, cos], axis=-1)
        return mx.reshape(stacked, (*pos.shape, dim // 2, 2, 2))

    krea_rope.Krea2RopeEmbedder._rope = staticmethod(krea_rope_fn)

    ideogram_init = ideogram_rope.Ideogram4MRoPE.__init__

    def ideogram_init_exact(self, head_dim, base, mrope_section):
        ideogram_init(self, head_dim, base, mrope_section)
        self.inv_freq = inverse_frequencies(base, head_dim)

    ideogram_rope.Ideogram4MRoPE.__init__ = ideogram_init_exact

    qwen_init = qwen3_vl_rope.Qwen3VLRotaryEmbedding.__init__

    def qwen_init_exact(self, dim, *args, **kwargs):
        qwen_init(self, dim, *args, **kwargs)
        self.inv_freq = inverse_frequencies(self.base, dim)

    qwen3_vl_rope.Qwen3VLRotaryEmbedding.__init__ = qwen_init_exact

    text_init = qwen3_text_rope.Qwen3TextRotaryEmbedding.__init__

    def text_init_exact(self, dim, *args, **kwargs):
        text_init(self, dim, *args, **kwargs)
        self.inv_freq = inverse_frequencies(self.base, dim)

    qwen3_text_rope.Qwen3TextRotaryEmbedding.__init__ = text_init_exact

    # FLUX 3 Image Klein (mflux 0.24+): Flux3PosEmbed already evaluates 1 / theta^(2k/dim)
    # on host float64; patch __call__ with the same host float64 definition so it stays locked
    # to Core/RoPE.swift even if upstream changes.
    try:
        from mflux.models.flux3.model.flux3_transformer import flux3_pos_embed as flux3_rope

        def flux3_pos_call_exact(self, ids: mx.array) -> tuple[mx.array, mx.array]:
            pos = np.array(ids.astype(mx.float32), dtype=np.float64)
            cos_out, sin_out = [], []
            for i, dim in enumerate(self.axes_dim):
                omega = 1.0 / np.power(np.float64(self.theta), np.arange(0, dim, 2, dtype=np.float64) / float(dim))
                angles = pos[..., i : i + 1] * omega
                cos_out.append(np.cos(angles))
                sin_out.append(np.sin(angles))
            cos = np.concatenate(cos_out, axis=-1).astype(np.float32)
            sin = np.concatenate(sin_out, axis=-1).astype(np.float32)
            return mx.array(cos), mx.array(sin)

        flux3_rope.Flux3PosEmbed.__call__ = flux3_pos_call_exact
    except ImportError:
        pass

    # QDS's Qwen-Image 2.1 RoPE classes (only present when PYTHONPATH includes src/server).
    try:
        from qds.qwen21 import conditioner as qwen21_cond
        from qds.qwen21 import transformer as qwen21_tr
    except ImportError:
        return

    q21_text_init = qwen21_cond._TextRotaryEmbedding.__init__

    def q21_text_init_exact(self, dim, *args, **kwargs):
        q21_text_init(self, dim, *args, **kwargs)
        self._inv_freq = inverse_frequencies(self.base, dim)

    qwen21_cond._TextRotaryEmbedding.__init__ = q21_text_init_exact

    q21_vis_init = qwen21_cond._NonParamVisionRotary.__init__

    def q21_vis_init_exact(self, dim, theta=10000.0):
        q21_vis_init(self, dim, theta=theta)
        self._inv_freq = inverse_frequencies(theta, dim)

    qwen21_cond._NonParamVisionRotary.__init__ = q21_vis_init_exact

    def q21_rope_init_exact(self, theta=10000, axes_dim=(16, 56, 56)):
        self.theta = theta
        self.axes_dim = axes_dim
        pos_index = mx.arange(8192)
        neg_index = mx.arange(1024)[::-1] * -1 - 1
        all_indices = mx.concatenate([pos_index, neg_index], axis=0)
        self.cos_tables = []
        self.sin_tables = []
        for dim in axes_dim:
            scale = inverse_frequencies(theta, dim)
            angles = mx.outer(all_indices.astype(mx.float32), scale)
            self.cos_tables.append(mx.cos(angles))
            self.sin_tables.append(mx.sin(angles))

    qwen21_tr.Qwen21Rope.__init__ = q21_rope_init_exact
