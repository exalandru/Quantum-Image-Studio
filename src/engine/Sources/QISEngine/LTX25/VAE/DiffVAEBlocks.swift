import Foundation
import MLX
import MLXFast
import MLXNN

/// Building blocks of the LTX-2.5 diffusion video decoder (`ltx_core/model/video_vae/transformer`): interleaved 3-axis RoPE,
/// neighborhood-attention block, SwiGLU, AdaLN, patchify and the Linear + pixel-shuffle upsample. All activations are
/// channels-last `(1, T, H, W, C)` (one clip), as the official decoder keeps them.
typealias DiffVAETap = (String, MLXArray) -> Void

// MARK: - RoPE (interleaved even/odd pairs, three axes, integer local positions, rotation in fp32)

enum DiffVAERope {
    /// `1 / base^(i/dim)` for `i` in `0, 2, ..< dim` (official `rope_inv_freqs`: float64 math, stored fp32).
    static func inverseFrequencies(dim: Int, base: Double = 10000) -> [Float] {
        stride(from: 0, to: dim, by: 2).map { Float(1.0 / pow(base, Double($0) / Double(dim))) }
    }

    /// cos / sin tables `(extent, dim/2)` fp32 of the integer positions `0 ..< extent`. The angle is the fp32 product the reference
    /// forms, the trigonometry is evaluated on the host (never GPU `sin`/`cos`, which differ from torch by an ulp or more).
    static func tables(extent: Int, dim: Int) -> (cos: MLXArray, sin: MLXArray) {
        let inv = inverseFrequencies(dim: dim)
        var c = [Float](), s = [Float]()
        c.reserveCapacity(extent * inv.count); s.reserveCapacity(extent * inv.count)
        for p in 0 ..< extent {
            for f in inv {
                let a = Float(p) * f
                c.append(Float(Foundation.cos(Double(a)))); s.append(Float(Foundation.sin(Double(a))))
            }
        }
        return (MLXArray(c, [extent, inv.count]), MLXArray(s, [extent, inv.count]))
    }

    /// Rotates `x: (..., D)` slice-wise: axis 0 (T) takes `split[0]` channels, axis 1 (H) `split[1]`, axis 2 (W) `split[2]`.
    /// `x` is `(1, T, H, W, NH, D)`; the output has the input dtype, the rotation is computed in fp32. Works in T slabs of at
    /// most `budgetBytes` of fp32 temporaries so a stage-5 volume never materialises a whole fp32 copy.
    static func apply(
        _ x: MLXArray, split: [Int], budgetBytes: Int = 256 << 20
    ) -> MLXArray {
        let (T, H, W, NH, D) = (x.dim(1), x.dim(2), x.dim(3), x.dim(4), x.dim(5))
        let tabs = [tables(extent: T, dim: split[0]), tables(extent: H, dim: split[1]), tables(extent: W, dim: split[2])]
        let perT = H * W * NH * D * 4 * 4  // fp32 slice, two halves, products
        let slab = max(1, min(T, budgetBytes / max(perT, 1)))
        var parts: [MLXArray] = []
        var t0 = 0
        while t0 < T {
            let t1 = min(T, t0 + slab)
            let xs = x[0..., t0 ..< t1]
            var chans: [MLXArray] = []
            var off = 0
            for axis in 0 ..< 3 {
                let d = split[axis]
                let xc = xs[.ellipsis, off ..< (off + d)].reshaped(1, t1 - t0, H, W, NH, d / 2, 2).asType(.float32)
                let xe = xc[.ellipsis, 0], xo = xc[.ellipsis, 1]
                var cs = tabs[axis].cos, sn = tabs[axis].sin
                switch axis {
                case 0: cs = cs[t0 ..< t1].reshaped(1, t1 - t0, 1, 1, 1, d / 2); sn = sn[t0 ..< t1].reshaped(1, t1 - t0, 1, 1, 1, d / 2)
                case 1: cs = cs.reshaped(1, 1, H, 1, 1, d / 2); sn = sn.reshaped(1, 1, H, 1, 1, d / 2)
                default: cs = cs.reshaped(1, 1, 1, W, 1, d / 2); sn = sn.reshaped(1, 1, 1, W, 1, d / 2)
                }
                let re = xe * cs - xo * sn
                let ro = xe * sn + xo * cs
                chans.append(stacked([re, ro], axis: -1).reshaped(1, t1 - t0, H, W, NH, d).asType(x.dtype))
                off += d
            }
            let part = concatenated(chans, axis: -1)
            if slab < T { eval(part) }
            parts.append(part)
            t0 = t1
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
    }
}

// MARK: - modulation / MLP helpers

/// `x * (1 + scale) + shift` (official `modulate`), per-op rounding in the activation dtype.
func diffVAEModulate(_ x: MLXArray, scale: MLXArray, shift: MLXArray) -> MLXArray { x * (1 + scale) + shift }

/// SwiGLU: `w_down(silu(w_gate y) * w_up y)`, no biases. Applied to row chunks sized from a byte budget so the hidden volume
/// (4x width per token) is never materialised whole.
struct DiffVAESwiGLU {
    let gate: LTXLinear, up: LTXLinear, down: LTXLinear
    let hidden: Int
    init(_ s: LTXWeights, _ name: String) throws {
        gate = try LTXLinear(s, "\(name).w_gate")
        up = try LTXLinear(s, "\(name).w_up")
        down = try LTXLinear(s, "\(name).w_down")
        hidden = gate.w.dim(0)
    }

    func callAsFunction(_ y: MLXArray) -> MLXArray { down(silu(gate(y)) * up(y)) }

    /// Rows per chunk so that gate, up and their product (3 x hidden x bytes per row) stay within `budget`.
    static func chunkRows(hidden: Int, bytesPerElement: Int, budget: Int) -> Int {
        max(1, budget / (3 * hidden * bytesPerElement))
    }
}

/// `x + mlp(prep(x))` over row chunks of the `(1, T, H, W, C)` volume. `prep` is the per-chunk RMSNorm (+ modulation).
func diffVAEResidualMLP(
    _ x: MLXArray, mlp: DiffVAESwiGLU, budget: Int, prep: (MLXArray) -> MLXArray
) -> MLXArray {
    let c = x.dim(-1)
    let rows = x.size / c
    let chunk = DiffVAESwiGLU.chunkRows(hidden: mlp.hidden, bytesPerElement: x.dtype.size, budget: budget)
    if rows <= chunk { return x + mlp(prep(x)) }
    let flat = x.reshaped(rows, c)
    var outs: [MLXArray] = []
    var r0 = 0
    while r0 < rows {
        let r1 = min(rows, r0 + chunk)
        let xs = flat[r0 ..< r1]
        let o = xs + mlp(prep(xs))
        eval(o)
        outs.append(o)
        r0 = r1
    }
    return concatenated(outs, axis: 0).reshaped(x.shape)
}

// MARK: - neighborhood attention module

/// Q/K/V projections (the fused `qkv` weight split into q|k|v rows), q/k RMSNorm over head_dim, Q x head_dim^-0.5, interleaved
/// 3-axis RoPE on Q and K, 3D neighborhood attention, output projection. Returns `proj(NA(...))` (the caller adds the residual).
struct DiffVAEAttention {
    let q: LTXLinear, k: LTXLinear, v: LTXLinear, proj: LTXLinear
    let qNorm: LTXRMS, kNorm: LTXRMS
    let dim: Int, heads: Int, headDim: Int
    let kernel: (Int, Int, Int)
    let ropeSplit: [Int]

    init(_ s: LTXWeights, _ name: String, dim: Int, headDim: Int, kernel: [Int], ropeSplit: [Int]) throws {
        let w = try s["\(name).qkv.weight"], b = try s["\(name).qkv.bias"]
        let parts = LTXWeights(tensors: [
            "q.weight": w[0 ..< dim], "q.bias": b[0 ..< dim],
            "k.weight": w[dim ..< 2 * dim], "k.bias": b[dim ..< 2 * dim],
            "v.weight": w[(2 * dim)...], "v.bias": b[(2 * dim)...],
        ])
        q = try LTXLinear(parts, "q"); k = try LTXLinear(parts, "k"); v = try LTXLinear(parts, "v")
        proj = try LTXLinear(s, "\(name).proj")
        qNorm = try LTXRMS(s, "\(name).q_norm"); kNorm = try LTXRMS(s, "\(name).k_norm")
        self.dim = dim; self.headDim = headDim; heads = dim / headDim
        self.kernel = (kernel[0], kernel[1], kernel[2])
        self.ropeSplit = ropeSplit
    }

    func callAsFunction(_ y: MLXArray, tap: DiffVAETap? = nil) -> MLXArray {
        let (T, H, W) = (y.dim(1), y.dim(2), y.dim(3))
        precondition(T >= kernel.0 && H >= kernel.1 && W >= kernel.2,
            "3D neighborhood attention requires dims >= kernel; got (T,H,W)=(\(T),\(H),\(W)) vs kernel=\(kernel)")
        let shape = [1, T, H, W, heads, headDim]
        let scale = Float(1.0 / Double(headDim).squareRoot())
        var qq = qNorm(q(y).reshaped(shape))
        var kk = kNorm(k(y).reshaped(shape))
        let vv = v(y).reshaped(shape)
        qq = qq * scale
        tap?("q_pre_rope", qq); tap?("k_pre_rope", kk)
        qq = DiffVAERope.apply(qq, split: ropeSplit)
        kk = DiffVAERope.apply(kk, split: ropeSplit)
        eval(qq, kk, vv)
        tap?("na_q", qq); tap?("na_k", kk); tap?("na_v", vv)
        let o = NeighborhoodAttention3D.attend(q: qq, k: kk, v: vv, kernel: kernel)
        tap?("na_out", o)
        return proj(o.reshaped(1, T, H, W, dim))
    }
}

// MARK: - deterministic block (stages 1-4)

struct DiffVAEBlock {
    let norm1: LTXRMS, norm2: LTXRMS
    let attn: DiffVAEAttention
    let mlp: DiffVAESwiGLU

    init(_ s: LTXWeights, _ name: String, dim: Int, config: DiffVAEConfig, kernel: [Int]) throws {
        norm1 = try LTXRMS(s, "\(name).norm1"); norm2 = try LTXRMS(s, "\(name).norm2")
        attn = try DiffVAEAttention(s, "\(name).attn", dim: dim, headDim: config.headDim, kernel: kernel, ropeSplit: config.ropeSplit)
        mlp = try DiffVAESwiGLU(s, "\(name).mlp")
    }

    /// `x + NA(RMSNorm x)`, then `x + SwiGLU(RMSNorm x)`.
    func callAsFunction(_ x: MLXArray, mlpBudget: Int, tap: DiffVAETap? = nil) -> MLXArray {
        tap?("in", x)
        let n1 = norm1(x)
        tap?("norm1", n1)
        let a = attn(n1, tap: tap)
        tap?("attn_out", a)
        var h = x + a
        eval(h)
        tap?("norm2", norm2(h))
        h = diffVAEResidualMLP(h, mlp: mlp, budget: mlpBudget, prep: { norm2($0) })
        tap?("out", h)
        return h
    }
}

// MARK: - upsample

/// `LinearPixelShuffleUpsample`: Linear(c -> prod(stride) * c / reduction), channels-last pixel shuffle `(c p1 p2 p3)`, first
/// frame dropped when the temporal stride is 2.
struct DiffVAEUpsample {
    let proj: LTXLinear
    let stride: [Int]

    init(_ s: LTXWeights, _ name: String, stride: [Int]) throws {
        proj = try LTXLinear(s, "\(name).proj")
        self.stride = stride
    }

    /// `dropLeading`: official `drop_leading_frame`; false only on a non-origin stage-4 tile (tiled decode), whose first frame
    /// is a real frame, not the causal duplicate.
    func callAsFunction(_ x: MLXArray, dropLeading: Bool = true) -> MLXArray {
        let y = proj(x)
        let (b, t, h, w) = (y.dim(0), y.dim(1), y.dim(2), y.dim(3))
        let (p1, p2, p3) = (stride[0], stride[1], stride[2])
        let c = y.dim(4) / (p1 * p2 * p3)
        var z = y.reshaped(b, t, h, w, c, p1, p2, p3).transposed(0, 1, 5, 2, 6, 3, 7, 4)
        z = z.reshaped(b, t * p1, h * p2, w * p3, c)
        if p1 == 2 && dropLeading { z = z[0..., 1...] }
        return z
    }
}

// MARK: - patchify

enum DiffVAEPatch {
    /// `(1, F, H*q, W*q, c)` channels-last pixels -> `(1, F, H, W, c*q*q)` with channel order `(c r q)`
    /// (official `patchify_channels_last`: `b c f (h q) (w r) -> b f h w (c r q)`).
    static func patchify(_ x: MLXArray, patch q: Int) -> MLXArray {
        let (b, f, h, w, c) = (x.dim(0), x.dim(1), x.dim(2) / q, x.dim(3) / q, x.dim(4))
        return x.reshaped(b, f, h, q, w, q, c).transposed(0, 1, 2, 4, 6, 5, 3).reshaped(b, f, h, w, c * q * q)
    }

    /// `(1, F, H, W, c*q*q)` (channels `(c r q)`, r -> width, q -> height) -> `(1, F, H*q, W*q, c)` channels-last pixels
    /// (official `unpatchify`, patch_size_t 1, in the channels-last layout).
    static func unpatchify(_ x: MLXArray, patch q: Int, channels c: Int) -> MLXArray {
        let (b, f, h, w) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return x.reshaped(b, f, h, w, c, q, q).transposed(0, 1, 2, 6, 3, 5, 4).reshaped(b, f, h * q, w * q, c)
    }
}

// MARK: - timestep conditioning

/// `t_embedder` (sinusoid 256 -> Linear -> SiLU -> Linear) and the shared AdaLN (SiLU -> Linear -> 7 chunks).
struct DiffVAETimeConditioning {
    let l1: LTXLinear, l2: LTXLinear, adaln: LTXLinear
    let chunks: Int

    init(_ s: LTXWeights, chunks: Int = 7) throws {
        l1 = try LTXLinear(s, "t_embedder.mlp.0"); l2 = try LTXLinear(s, "t_embedder.mlp.2")
        adaln = try LTXLinear(s, "shared_adaln.proj")
        self.chunks = chunks
    }

    /// `scaledT` = `timestep_scale_multiplier * t`. Returns `(sinusoid, t_emb, chunks)`; each chunk is `(1, 1, 1, 1, C)`.
    func callAsFunction(scaledT: Float, dtype: DType) -> (sinusoid: MLXArray, tEmb: MLXArray, chunks: [MLXArray]) {
        let sin = TimestepSinusoid.embed(MLXArray([scaledT]))
        let e = l2(silu(l1(sin.asType(dtype))))
        let h = adaln(silu(e))
        let parts = split(h, parts: chunks, axis: -1).map { $0.reshaped(1, 1, 1, 1, -1) }
        return (sin, e, parts)
    }
}

// MARK: - diffusion block (stage 5)

/// `CombinedDiffusionNABlock`: `x += context_proj(context)`, `x += proj(NA(modulate(RMSNorm x)))`,
/// `x += SwiGLU(modulate(RMSNorm x))`. Residuals are ungated (the shipped file has no gate keys).
struct DiffVAEDiffusionBlock {
    let contextProj: LTXLinear
    let table: MLXArray  // (7, C)
    let norm1: LTXRMS, norm2: LTXRMS
    let attn: DiffVAEAttention
    let mlp: DiffVAESwiGLU

    init(_ s: LTXWeights, _ name: String, dim: Int, config: DiffVAEConfig) throws {
        contextProj = try LTXLinear(s, "\(name).context_proj")
        table = try s["\(name).scale_shift_table"]
        norm1 = try LTXRMS(s, "\(name).norm1"); norm2 = try LTXRMS(s, "\(name).norm2")
        attn = try DiffVAEAttention(s, "\(name).attn", dim: dim, headDim: config.headDim, kernel: config.stage5Kernel, ropeSplit: config.ropeSplit)
        mlp = try DiffVAESwiGLU(s, "\(name).mlp")
    }

    /// (scale_msa, shift_msa, scale_mlp, shift_mlp) = chunks 0, 1, 3, 4 + the block's table rows.
    func modulation(_ chunks: [MLXArray]) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        func m(_ i: Int) -> MLXArray {
            // (C) vectors: they broadcast against both the 5-D volume and the 2-D row chunks of the MLP
            (chunks[i] + table[i].asType(chunks[i].dtype).reshaped(1, 1, 1, 1, -1)).reshaped(-1)
        }
        return (m(0), m(1), m(3), m(4))
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray, chunks: [MLXArray], mlpBudget: Int, tap: DiffVAETap? = nil) -> MLXArray {
        let (scaleMsa, shiftMsa, scaleMlp, shiftMlp) = modulation(chunks)
        tap?("in", x)
        var h = x + contextProj(context)
        eval(h)
        tap?("after_inject", h)
        let y = diffVAEModulate(norm1(h), scale: scaleMsa, shift: shiftMsa)
        h = h + attn(y, tap: tap)
        eval(h)
        tap?("after_attn", h)
        h = diffVAEResidualMLP(h, mlp: mlp, budget: mlpBudget, prep: { diffVAEModulate(norm2($0), scale: scaleMlp, shift: shiftMlp) })
        tap?("after_mlp", h)
        return h
    }
}
