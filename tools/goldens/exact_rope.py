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

    # Z-Image / FIBO 2 RopeEmbedder (mflux 0.24+): host float64 inverse frequencies.
    try:
        from mflux.models.z_image.model.z_image_transformer import rope_embedder as zimage_rope

        def zimage_precompute_exact(axes_dims, axes_lens, theta) -> list[mx.array]:
            freqs_cis = []
            for d, e in zip(axes_dims, axes_lens):
                freqs = inverse_frequencies(theta, d)
                timestep = mx.arange(e, dtype=mx.float32)
                angles = mx.outer(timestep, freqs)
                freqs_cis.append(mx.stack([mx.cos(angles), mx.sin(angles)], axis=-1))
            return freqs_cis

        zimage_rope.RopeEmbedder._precompute_freqs_cis = staticmethod(zimage_precompute_exact)
    except ImportError:
        pass

    # Qwen3-VL vision rotary embedding (mflux 0.24+): host float64 inverse frequencies.
    try:
        from mflux.models.common_models.qwen3_vl import qwen3_vl_vision_rotary_embedding as qwen3_vis_rope

        def qwen3_vis_rope_init_exact(self, dim: int, theta: float = 10000.0):
            super(qwen3_vis_rope.Qwen3VLVisionRotaryEmbedding, self).__init__()
            self.inv_freq = inverse_frequencies(theta, dim)

        qwen3_vis_rope.Qwen3VLVisionRotaryEmbedding.__init__ = qwen3_vis_rope_init_exact
    except ImportError:
        pass

    # MOSS-Image 4-axis RoPE (mflux 0.24+): host float64 frequency bands.
    try:
        from mflux.models.moss_image.model.moss_image_transformer import moss_image_rope as moss_rope

        def moss_rope_init_exact(self, head_dim: int, base: float):
            self._bands = inverse_frequencies(base, head_dim // 4)

        moss_rope.MOSSImageRoPE.__init__ = moss_rope_init_exact
    except ImportError:
        pass

    # QDS's Qwen-Image 2.1 RoPE classes (only present when PYTHONPATH includes tools/goldens/reference).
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

    # QDS's Anima RoPE helpers (only present when PYTHONPATH includes tools/goldens/reference).
    try:
        from qds.anima import conditioner as anima_cond
        from qds.anima import transformer as anima_tr
    except ImportError:
        return

    def anima_cond_rope_tables_exact(
        seq_len: int, head_dim: int, theta: float = 10000.0, dtype: mx.Dtype = mx.float32
    ) -> tuple[mx.array, mx.array]:
        inv_freq = inverse_frequencies(theta, head_dim)
        freqs = mx.outer(mx.arange(seq_len, dtype=mx.float32), inv_freq)
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)

    anima_cond._rope_tables = anima_cond_rope_tables_exact

    def anima_cosmos_rope_call_exact(
        self, num_frames: int, height: int, width: int
    ) -> tuple[mx.array, mx.array]:
        p_t, p_h, p_w = self.patch_size
        pe_t, pe_h, pe_w = num_frames // p_t, height // p_h, width // p_w
        seq = mx.arange(max(self.max_size), dtype=mx.float32)

        def axis(dim: int, theta: float, extent: int) -> mx.array:
            inv_freq = inverse_frequencies(theta, dim)
            return mx.outer(seq[:extent], inv_freq)

        emb_t = axis(self.dim_t, 10000.0 * self.t_ntk, pe_t)
        emb_h = axis(self.dim_h, 10000.0 * self.h_ntk, pe_h)
        emb_w = axis(self.dim_w, 10000.0 * self.w_ntk, pe_w)

        emb_t = mx.broadcast_to(emb_t[:, None, None, :], (pe_t, pe_h, pe_w, emb_t.shape[-1]))
        emb_h = mx.broadcast_to(emb_h[None, :, None, :], (pe_t, pe_h, pe_w, emb_h.shape[-1]))
        emb_w = mx.broadcast_to(emb_w[None, None, :, :], (pe_t, pe_h, pe_w, emb_w.shape[-1]))

        freqs = mx.concatenate([emb_t, emb_h, emb_w] * 2, axis=-1).reshape(pe_t * pe_h * pe_w, -1)
        return mx.cos(freqs), mx.sin(freqs)

    anima_tr.CosmosRotaryPosEmbed.__call__ = anima_cosmos_rope_call_exact
