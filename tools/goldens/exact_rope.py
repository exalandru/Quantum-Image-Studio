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
