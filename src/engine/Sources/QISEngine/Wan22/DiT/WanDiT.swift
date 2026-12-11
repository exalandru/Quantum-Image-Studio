import Foundation
import MLX
import MLXFast
import MLXNN

public struct WanDiTConfig: Sendable, Equatable {
    public var dim: Int, ffnDim: Int, heads: Int, layers: Int, inDim: Int, outDim: Int
    public var textDim = 4096, freqDim = 256, textLen = 512
    public var patchT = 1, patchH = 2, patchW = 2
    public var eps: Float = 1e-6
    public var headDim: Int { dim / heads }

    /// `Wan2.2-TI2V-5B/config.json`
    public static let ti2v5B = WanDiTConfig(dim: 3072, ffnDim: 14336, heads: 24, layers: 30, inDim: 48, outDim: 48)
    /// `Wan2.2-T2V-A14B/{high,low}_noise_model/config.json`
    public static let t2vA14B = WanDiTConfig(dim: 5120, ffnDim: 13824, heads: 40, layers: 40, inDim: 16, outDim: 16)
    /// `Wan2.2-I2V-A14B`: 16 noisy channels + 20 conditioning channels (4 mask + 16 first-frame latent), `in_dim` 36.
    public static let i2vA14B = WanDiTConfig(dim: 5120, ffnDim: 13824, heads: 40, layers: 40, inDim: 36, outDim: 16)
}

/// Time of a run of tokens (the TI2V first-frame conditioning gives the first latent frame's tokens t = 0, every other token the step's t).
public struct WanTimeSegment: Sendable, Equatable {
    public var tokenStart: Int, tokenEnd: Int, t: Float
    public init(tokenStart: Int, tokenEnd: Int, t: Float) { self.tokenStart = tokenStart; self.tokenEnd = tokenEnd; self.t = t }
}

/// What the blocks need besides the residual stream: one `(e0 (6, dim))` per time segment, text context, rope tables.
struct WanBlockInputs {
    var segments: [WanTimeSegment]
    var e0: [MLXArray]            // per segment (6, dim) float32: time_projection(silu(time_embedding(sinusoid(t))))
    var context: MLXArray         // (1, textLen, dim) compute dtype: text_embedding(zero-padded umT5 output)
    var cos: MLXArray, sin: MLXArray
}

/// Applies `f(slice, segmentIndex)` to each segment's token run of `x` `(1, S, D)` and joins the results (one segment: no slicing).
@inline(__always)
func wanSegmented(_ x: MLXArray, _ segs: [WanTimeSegment], _ f: (MLXArray, Int) -> MLXArray) -> MLXArray {
    if segs.count == 1 { return f(x, 0) }
    return concatenated(segs.enumerated().map { i, s in f(x[0..., s.tokenStart..<s.tokenEnd, 0...], i) }, axis: 1)
}

/// `WanAttentionBlock` (`model.py:183`). The residual stream is float32 as in the official model (gates and modulation are float32 there);
/// every Linear runs in the compute dtype (bf16 in production, float32 for the exact-twin parity).
final class WanBlock {
    let cfg: WanDiTConfig
    let dtype: DType
    /// dtype of the residual stream, modulation and norms: float32, or float64 when the block itself runs in float64 (CPU, parity evidence only).
    let acc: DType
    let sq: WanLinear, sk: WanLinear, sv: WanLinear, so: WanLinear
    let cq: WanLinear, ck: WanLinear, cv: WanLinear, co: WanLinear
    let ffn0: WanLinear, ffn2: WanLinear
    let sNormQ: MLXArray, sNormK: MLXArray, cNormQ: MLXArray, cNormK: MLXArray   // float32
    let norm3W: MLXArray, norm3B: MLXArray
    let modulation: MLXArray                                                      // (1, 6, dim) float32

    init(_ s: LTXWeights, config: WanDiTConfig, dtype: DType) throws {
        cfg = config
        self.dtype = dtype
        acc = dtype == .float64 ? .float64 : .float32
        let acc = self.acc
        func f32(_ a: MLXArray) -> MLXArray { a.dtype == acc ? a : a.asType(acc) }
        sq = try WanLinear(s, "self_attn.q", dtype: dtype); sk = try WanLinear(s, "self_attn.k", dtype: dtype)
        sv = try WanLinear(s, "self_attn.v", dtype: dtype); so = try WanLinear(s, "self_attn.o", dtype: dtype)
        cq = try WanLinear(s, "cross_attn.q", dtype: dtype); ck = try WanLinear(s, "cross_attn.k", dtype: dtype)
        cv = try WanLinear(s, "cross_attn.v", dtype: dtype); co = try WanLinear(s, "cross_attn.o", dtype: dtype)
        ffn0 = try WanLinear(s, "ffn.0", dtype: dtype); ffn2 = try WanLinear(s, "ffn.2", dtype: dtype)
        sNormQ = f32(try s["self_attn.norm_q.weight"]); sNormK = f32(try s["self_attn.norm_k.weight"])
        cNormQ = f32(try s["cross_attn.norm_q.weight"]); cNormK = f32(try s["cross_attn.norm_k.weight"])
        norm3W = f32(try s["norm3.weight"]); norm3B = f32(try s["norm3.bias"])
        modulation = f32(try s["modulation"])
    }

    /// `WanRMSNorm`: `_norm(x.float()).type_as(x) * weight` -> float32.
    private func qkNorm(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        let n = WanOps.rmsNorm(x.asType(acc), eps: cfg.eps).asType(dtype)
        return n.asType(acc) * w
    }

    private func layerNorm(_ x: MLXArray) -> MLXArray { WanOps.layerNorm(x, weight: nil, bias: nil, eps: cfg.eps) }

    private func heads(_ x: MLXArray) -> MLXArray {   // (1, S, D) -> (1, n, S, d)
        x.reshaped(1, x.dim(1), cfg.heads, cfg.headDim).transposed(0, 2, 1, 3)
    }

    /// Self-attention on the modulated input `h` `(1, S, dim)` float32 (official `WanSelfAttention.forward`) -> `(1, S, dim)` compute dtype.
    func selfAttention(_ h: MLXArray, _ inp: WanBlockInputs) -> MLXArray {
        let S = h.dim(1)
        let hc = h.asType(dtype)
        let q = RoPE(qkNorm(sq(hc), sNormQ).reshaped(1, S, cfg.heads, cfg.headDim), inp)
        let k = RoPE(qkNorm(sk(hc), sNormK).reshaped(1, S, cfg.heads, cfg.headDim), inp)
        let a = WanOps.attention(
            q.asType(dtype).transposed(0, 2, 1, 3), k.asType(dtype).transposed(0, 2, 1, 3), heads(sv(hc)), scale: 1 / Float(cfg.headDim).squareRoot())
        return so(a.transposed(0, 2, 1, 3).reshaped(1, S, cfg.dim))
    }

    /// Cross-attention on `n3 = norm3(x)` (official `WanCrossAttention.forward`; no mask: the official model passes `context_lens=None`,
    /// the context is zero padded to 512 rows).
    func crossAttention(_ n3: MLXArray, _ context: MLXArray) -> MLXArray {
        let ca = WanOps.attention(
            heads(qkNorm(cq(n3.asType(dtype)), cNormQ).asType(dtype)), heads(qkNorm(ck(context), cNormK).asType(dtype)),
            heads(cv(context)), scale: 1 / Float(cfg.headDim).squareRoot())
        return co(ca.transposed(0, 2, 1, 3).reshaped(1, n3.dim(1), cfg.dim))
    }

    func feedForward(_ h: MLXArray) -> MLXArray { ffn2(WanOps.geluTanh(ffn0(h.asType(dtype)))) }

    func norm3(_ x: MLXArray) -> MLXArray { WanOps.layerNorm(x, weight: norm3W, bias: norm3B, eps: cfg.eps) }

    /// `x`: `(1, S, dim)` float32. Returns float32.
    func callAsFunction(_ x0: MLXArray, _ inp: WanBlockInputs) -> MLXArray {
        let segs = inp.segments
        // modulation rows per segment: (6, dim) = modulation + e0
        let e = inp.e0.map { (modulation[0] + $0) }
        func row(_ i: Int, _ k: Int) -> MLXArray { e[i][k] }
        let h1 = wanSegmented(layerNorm(x0), segs) { h, i in h * (1 + row(i, 1)) + row(i, 0) }
        var x = x0 + wanSegmented(selfAttention(h1, inp).asType(acc), segs) { t, i in t * row(i, 2) }
        x = x + crossAttention(norm3(x), inp.context).asType(acc)
        let h2 = wanSegmented(layerNorm(x), segs) { h, i in h * (1 + row(i, 4)) + row(i, 3) }
        return x + wanSegmented(feedForward(h2).asType(acc), segs) { t, i in t * row(i, 5) }
    }

    private func RoPE(_ x: MLXArray, _ inp: WanBlockInputs) -> MLXArray { WanRoPE.apply(x, cos: inp.cos, sin: inp.sin, dtype: acc) }
}

/// The Wan 2.2 diffusion transformer (`WanModel`, `model.py:294`) for one expert / one TI2V model.
public final class WanDiT {
    public let config: WanDiTConfig
    let dtype: DType
    let patch: WanLinear
    let textEmb0: WanLinear, textEmb2: WanLinear
    let time0: WanLinear, time2: WanLinear, timeProj: WanLinear     // float32 compute
    let headLinear: WanLinear                                        // float32 compute (official: autocast float32)
    let headModulation: MLXArray                                     // (1, 2, dim)
    let blocks: [WanBlock]
    private var ropeCache: (key: [Int], cos: MLXArray, sin: MLXArray)?

    public init(weights s: LTXWeights, config: WanDiTConfig, dtype: DType = .bfloat16) throws {
        self.config = config
        self.dtype = dtype
        let pw = try s["patch_embedding.weight"]            // (dim, in, 1, 2, 2)
        patch = WanLinear(weight: pw.reshaped(pw.dim(0), -1), bias: try s["patch_embedding.bias"], name: "patch_embedding", dtype: dtype)
        textEmb0 = try WanLinear(s, "text_embedding.0", dtype: dtype)
        textEmb2 = try WanLinear(s, "text_embedding.2", dtype: dtype)
        time0 = try WanLinear(s, "time_embedding.0", dtype: .float32)
        time2 = try WanLinear(s, "time_embedding.2", dtype: .float32)
        timeProj = try WanLinear(s, "time_projection.1", dtype: .float32)
        headLinear = try WanLinear(s, "head.head", dtype: .float32)
        let hm = try s["head.modulation"]
        headModulation = hm.dtype == .float32 ? hm : hm.asType(.float32)
        blocks = try (0..<config.layers).map { try WanBlock(s.sub("blocks.\($0)."), config: config, dtype: dtype) }
    }

    /// Time embedding of one timestep: `e = time_embedding(sinusoid(t))` `(1, dim)` and `e0 = time_projection(e)` `(6, dim)`, float32.
    func timeEmbedding(_ t: Float) -> (e: MLXArray, e0: MLXArray) {
        let e = time2(silu(time0(WanRoPE.sinusoid(t, dim: config.freqDim))))
        let e0 = timeProj(silu(e)).reshaped(6, config.dim)
        return (e, e0)
    }

    /// Text context: the umT5 output `(n <= 512, 4096)` zero padded to 512 rows, through `text_embedding` -> `(1, 512, dim)` in the compute dtype.
    func embedContext(_ ctx: MLXArray) -> MLXArray {
        let n = ctx.dim(0)
        var c = ctx.asType(dtype)
        if n < config.textLen { c = concatenated([c, MLXArray.zeros([config.textLen - n, ctx.dim(1)], dtype: dtype)], axis: 0) }
        return textEmb2(WanOps.geluTanh(textEmb0(c.reshaped(1, config.textLen, -1))))
    }

    /// Patch tokens `(1, S, dim)` float32 of `x` `(C, F, H, W)`.
    func embedPatches(_ x: MLXArray) -> (tokens: MLXArray, grid: (f: Int, h: Int, w: Int)) {
        let c = x.dim(0), f = x.dim(1) / config.patchT, h = x.dim(2) / config.patchH, w = x.dim(3) / config.patchW
        let p = x.reshaped(c, f, config.patchT, h, config.patchH, w, config.patchW)
            .transposed(1, 3, 5, 0, 2, 4, 6).reshaped(1, f * h * w, c * config.patchT * config.patchH * config.patchW)
        return (patch(p.asType(dtype)).asType(.float32), (f, h, w))
    }

    func prepare(grid: (f: Int, h: Int, w: Int), segments: [WanTimeSegment], context: MLXArray) -> (WanBlockInputs, [MLXArray]) {
        let te = segments.map { timeEmbedding($0.t) }
        if ropeCache?.key != [grid.f, grid.h, grid.w] {
            let t = WanRoPE.tables(grid: grid, headDim: config.headDim)
            eval(t.cos, t.sin)
            ropeCache = (key: [grid.f, grid.h, grid.w], cos: t.cos, sin: t.sin)
        }
        let (cs, sn) = (ropeCache!.cos, ropeCache!.sin)
        return (WanBlockInputs(segments: segments, e0: te.map(\.e0), context: embedContext(context), cos: cs, sin: sn), te.map(\.e))
    }

    /// Head + unpatchify: `x` `(1, S, dim)` float32 -> `(outDim, F*pt, H*ph, W*pw)` float32.
    func finish(_ x: MLXArray, segments: [WanTimeSegment], e: [MLXArray], grid: (f: Int, h: Int, w: Int)) -> MLXArray {
        let out = wanSegmented(x, segments) { h, i in
            let m = headModulation[0] + e[i]                        // (2, dim): `e.unsqueeze(2)` is `(1, dim)` here
            let hn = WanOps.layerNorm(h, weight: nil, bias: nil, eps: config.eps) * (1 + m[1]) + m[0]
            return headLinear(hn)
        }
        let c = config.outDim, (f, h, w) = grid
        let u = out.reshaped(f, h, w, config.patchT, config.patchH, config.patchW, c)
        return u.transposed(6, 0, 3, 1, 4, 2, 5).reshaped(c, f * config.patchT, h * config.patchH, w * config.patchW)
    }

    /// One denoiser evaluation. `latent` `(C, F, H, W)` float32 (+ `y` `(Cy, F, H, W)` channel-concatenated for the I2V model);
    /// `context` the umT5 output of ONE prompt `(n, 4096)`. Returns the predicted velocity `(outDim, F, H, W)` float32.
    /// `observe(blockIndex, residual)` sees the residual stream after each block (parity and bisection only).
    public func forward(latent: MLXArray, y: MLXArray? = nil, segments: [WanTimeSegment], context: MLXArray,
                        observe: ((Int, MLXArray) -> Void)? = nil) -> MLXArray {
        let x = y.map { concatenated([latent, $0], axis: 0) } ?? latent
        let (tokens, grid) = embedPatches(x)
        precondition(segments.first?.tokenStart == 0 && segments.last?.tokenEnd == tokens.dim(1), "time segments must cover the token sequence")
        let (inp, es) = prepare(grid: grid, segments: segments, context: context)
        var h = tokens
        for (i, b) in blocks.enumerated() { h = b(h, inp); observe?(i, h) }
        return finish(h, segments: segments, e: es, grid: grid)
    }
}
