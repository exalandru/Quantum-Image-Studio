import Foundation
import MLX
import MLXFast
import MLXNN

/// Architecture constants of the LTX-2.5 22B AV transformer (checkpoint `config.transformer`).
public struct LTXConfig {
    public var numLayers = 48
    public var videoHeads = 32, videoHeadDim = 128
    public var audioHeads = 32, audioHeadDim = 64
    public var inChannels = 128
    public var timestepScale: Float = 1000
    public var avCaTimestepScale: Float = 1000
    public var normEps: Float = 1e-6
    public var theta = 10000.0
    public var videoMaxPos: [Float] = [20, 2048, 2048]
    public var audioMaxPos: [Float] = [20]
    public var videoDim: Int { videoHeads * videoHeadDim }  // 4096
    public var audioDim: Int { audioHeads * audioHeadDim }  // 2048
    public init() {}
}

/// Per-token timestep conditioning: `values` are the distinct timesteps (K of them, `sigma * denoise_mask`), `indices`
/// map every token to one of them (nil: K == 1 broadcast, or K == tokens).
public struct TokenTimesteps {
    public var values: MLXArray  // (K,)
    public var indices: MLXArray?  // (N,) int32
    public init(values: MLXArray, indices: MLXArray? = nil) {
        self.values = values
        self.indices = indices
    }
}

public struct LTXModality {
    public var latent: MLXArray  // (1, N, 128)
    public var sigma: Float
    public var timesteps: TokenTimesteps
    public var context: MLXArray  // (1, L, dim)
    public var mids: [[Float]]  // host positions (see LTXRoPE)
    /// Leading tokens whose latent encodes a single standalone pixel frame (the first latent frame of a video):
    /// `keyframes_abs_pos_embedding` is added to them. Video only; 0 for audio.
    public var keyframeTokens: Int
    /// Cache key for the host-built RoPE tables (identical grids reuse them across steps); nil = no caching.
    public var ropeKey: String?
    public init(latent: MLXArray, sigma: Float, timesteps: TokenTimesteps, context: MLXArray, mids: [[Float]],
                keyframeTokens: Int = 0, ropeKey: String? = nil) {
        self.ropeKey = ropeKey
        self.latent = latent
        self.sigma = sigma
        self.timesteps = timesteps
        self.context = context
        self.mids = mids
        self.keyframeTokens = keyframeTokens
    }
}

/// Everything the blocks need about one stream, built once per forward (`TransformerArgs`).
struct StreamArgs {
    var x: MLXArray
    var context: MLXArray
    var modulation: MLXArray  // (1, K, 9 * dim)
    var embedded: MLXArray  // (1, K, dim)
    var indices: MLXArray?
    var promptTs: MLXArray  // (1, 1, 2 * dim)
    var pe: (MLXArray, MLXArray)
    var crossPE: (MLXArray, MLXArray)
    var crossScaleShift: MLXArray  // (1, K, 4 * dim)
    var crossGate: MLXArray  // (1, 1, dim)

    func gather(_ v: MLXArray) -> MLXArray {
        guard let indices else { return v }
        return v.take(indices, axis: 1)
    }
}

/// `AdaLayerNormSingle`: sinusoid -> Linear -> SiLU -> Linear (embedded), then SiLU -> Linear (modulation).
struct AdaLN {
    let l1: LTXLinear, l2: LTXLinear, out: LTXLinear
    init(_ s: LTXWeights, _ name: String) throws {
        l1 = try LTXLinear(s, "\(name).emb.timestep_embedder.linear_1")
        l2 = try LTXLinear(s, "\(name).emb.timestep_embedder.linear_2")
        out = try LTXLinear(s, "\(name).linear")
    }
    /// `t`: (K,) already scaled. Returns (modulation (K, coef*dim), embedded (K, dim)).
    func callAsFunction(_ t: MLXArray, dtype: DType) -> (MLXArray, MLXArray) {
        let proj = TimestepSinusoid.embed(t).asType(dtype)
        let emb = l2(silu(l1(proj)))
        return (out(silu(emb)), emb)
    }
}

/// Multi-head attention of the reference (`Attention`): QK RMSNorm over the whole inner dim, split RoPE, per-head gate.
struct LTXAttention {
    let q: LTXLinear, k: LTXLinear, v: LTXLinear, o: LTXLinear, gate: LTXLinear?
    let qn: LTXRMS, kn: LTXRMS
    let heads: Int, dimHead: Int

    init(_ s: LTXWeights, _ name: String, heads: Int, dimHead: Int) throws {
        q = try LTXLinear(s, "\(name).to_q"); k = try LTXLinear(s, "\(name).to_k"); v = try LTXLinear(s, "\(name).to_v")
        o = try LTXLinear(s, "\(name).to_out.0")
        gate = s.has("\(name).to_gate_logits.weight") ? try LTXLinear(s, "\(name).to_gate_logits") : nil
        qn = try LTXRMS(s, "\(name).q_norm"); kn = try LTXRMS(s, "\(name).k_norm")
        self.heads = heads
        self.dimHead = dimHead
    }

    func callAsFunction(
        _ x: MLXArray, context: MLXArray? = nil, pe: (MLXArray, MLXArray)? = nil, kPE: (MLXArray, MLXArray)? = nil
    ) -> MLXArray {
        let ctx = context ?? x
        let b = x.dim(0), t = x.dim(1)
        var qq = qn(q(x)), kk = kn(k(ctx))
        let vv = v(ctx)
        func split(_ a: MLXArray) -> MLXArray { a.reshaped(b, a.dim(1), heads, dimHead).transposed(0, 2, 1, 3) }
        qq = split(qq); kk = split(kk)
        if let pe {
            qq = applySplitRotary(qq, cos: pe.0, sin: pe.1)
            let kp = kPE ?? pe
            kk = applySplitRotary(kk, cos: kp.0, sin: kp.1)
        }
        var out = MLXFast.scaledDotProductAttention(
            queries: qq, keys: kk, values: split(vv), scale: 1.0 / Float(dimHead).squareRoot(), mask: nil)
        if let gate {
            let g = 2.0 * sigmoid(gate(x))  // (B, T, H)
            out = out * g.transposed(0, 2, 1).expandedDimensions(axis: -1)
        }
        out = out.transposed(0, 2, 1, 3).reshaped(b, t, heads * dimHead)
        return o(out)
    }
}

struct LTXFeedForward {
    let up: LTXLinear, down: LTXLinear
    init(_ s: LTXWeights, _ name: String) throws {
        up = try LTXLinear(s, "\(name).net.0.proj"); down = try LTXLinear(s, "\(name).net.2")
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(geluTanh(up(x))) }
}

/// `BasicAVTransformerBlock` with cross-attention AdaLN and gated attention (LTX-2.5).
public final class LTXBlock {
    let attn1: LTXAttention, attn2: LTXAttention, aAttn1: LTXAttention, aAttn2: LTXAttention
    let a2v: LTXAttention, v2a: LTXAttention
    let ff: LTXFeedForward, aFF: LTXFeedForward
    let sst: MLXArray, aSST: MLXArray, promptSST: MLXArray, aPromptSST: MLXArray
    let caV: MLXArray, caA: MLXArray
    let eps: Float

    init(_ s: LTXWeights, config c: LTXConfig) throws {
        attn1 = try LTXAttention(s, "attn1", heads: c.videoHeads, dimHead: c.videoHeadDim)
        attn2 = try LTXAttention(s, "attn2", heads: c.videoHeads, dimHead: c.videoHeadDim)
        aAttn1 = try LTXAttention(s, "audio_attn1", heads: c.audioHeads, dimHead: c.audioHeadDim)
        aAttn2 = try LTXAttention(s, "audio_attn2", heads: c.audioHeads, dimHead: c.audioHeadDim)
        a2v = try LTXAttention(s, "audio_to_video_attn", heads: c.audioHeads, dimHead: c.audioHeadDim)
        v2a = try LTXAttention(s, "video_to_audio_attn", heads: c.audioHeads, dimHead: c.audioHeadDim)
        ff = try LTXFeedForward(s, "ff"); aFF = try LTXFeedForward(s, "audio_ff")
        sst = try s["scale_shift_table"]; aSST = try s["audio_scale_shift_table"]
        promptSST = try s["prompt_scale_shift_table"]; aPromptSST = try s["audio_prompt_scale_shift_table"]
        caV = try s["scale_shift_table_a2v_ca_video"]; caA = try s["scale_shift_table_a2v_ca_audio"]
        eps = c.normEps
    }

    /// `get_ada_values`: table rows `rows` + modulation rows, gathered per token. Returns one (1, N|1, dim) per row.
    private func ada(_ table: MLXArray, _ a: StreamArgs, rows: Range<Int>, modulation: MLXArray? = nil) -> [MLXArray] {
        let nParams = table.dim(0), dim = table.dim(1)
        let m = (modulation ?? a.modulation).reshaped(1, -1, nParams, dim)[0..., 0..., rows.lowerBound ..< rows.upperBound, 0...]
        let g = a.gather(m)  // (1, N|K, k, dim)
        let t = table[rows.lowerBound ..< rows.upperBound].asType(g.dtype).expandedDimensions(axes: [0, 1])
        let sum = t + g
        return (0 ..< rows.count).map { sum[0..., 0..., $0, 0...] }
    }

    /// `get_av_ca_ada_values` -> (scale, shift, gate).
    private func avAda(_ table: MLXArray, _ a: StreamArgs, rows: Range<Int>) -> (MLXArray, MLXArray, MLXArray) {
        let ss = ada(table[0 ..< 4], a, rows: rows, modulation: a.crossScaleShift)
        let gateTable = table[4 ..< 5].asType(a.crossGate.dtype)  // (1, dim)
        let gate = gateTable.expandedDimensions(axes: [0, 1])[0..., 0..., 0, 0...] + a.crossGate  // (1, 1, dim)
        return (ss[0], ss[1], gate)
    }

    private func textCross(
        _ xn: MLXArray, _ a: StreamArgs, attn: LTXAttention, table: MLXArray, promptTable: MLXArray
    ) -> MLXArray {
        let q = ada(table, a, rows: 6 ..< 8)  // shift_q, scale_q
        let gate = ada(table, a, rows: 8 ..< 9)[0]
        let kv = promptTable.asType(xn.dtype).expandedDimensions(axes: [0]) + a.promptTs.reshaped(1, 1, 2, -1)  // (1,1,2,dim)
        let shiftKV = kv[0..., 0..., 0, 0...], scaleKV = kv[0..., 0..., 1, 0...]
        let input = xn * (1 + q[1]) + q[0]
        let ctx = a.context * (1 + scaleKV) + shiftKV
        return attn(input, context: ctx) * gate
    }

    func callAsFunction(video v: inout StreamArgs, audio au: inout StreamArgs) {
        var vx = v.x, ax = au.x
        // video: self attention + text cross attention
        do {
            let m = ada(sst, v, rows: 0 ..< 3)
            let n = Norm.rms(vx, eps: eps) * (1 + m[1]) + m[0]
            vx = vx + attn1(n, pe: v.pe) * m[2]
            vx = vx + textCross(Norm.rms(vx, eps: eps), v, attn: attn2, table: sst, promptTable: promptSST)
        }
        do {
            let m = ada(aSST, au, rows: 0 ..< 3)
            let n = Norm.rms(ax, eps: eps) * (1 + m[1]) + m[0]
            ax = ax + aAttn1(n, pe: au.pe) * m[2]
            ax = ax + textCross(Norm.rms(ax, eps: eps), au, attn: aAttn2, table: aSST, promptTable: aPromptSST)
        }
        // audio <-> video cross attention (both read the post-text states)
        let vPre = vx, aPre = ax
        do {
            let (sv, hv, gate) = avAda(caV, v, rows: 0 ..< 2)
            let q = Norm.rms(vPre, eps: eps) * (1 + sv) + hv
            let (sa, ha, _) = avAda(caA, au, rows: 0 ..< 2)
            let c = Norm.rms(aPre, eps: eps) * (1 + sa) + ha
            vx = vx + a2v(q, context: c, pe: v.crossPE, kPE: au.crossPE) * gate
        }
        do {
            let (sa, ha, gate) = avAda(caA, au, rows: 2 ..< 4)
            let q = Norm.rms(aPre, eps: eps) * (1 + sa) + ha
            let (sv, hv, _) = avAda(caV, v, rows: 2 ..< 4)
            let c = Norm.rms(vPre, eps: eps) * (1 + sv) + hv
            ax = ax + v2a(q, context: c, pe: au.crossPE, kPE: v.crossPE) * gate
        }
        // feed forward
        do {
            let m = ada(sst, v, rows: 3 ..< 6)
            vx = vx + ff(Norm.rms(vx, eps: eps) * (1 + m[1]) + m[0]) * m[2]
        }
        do {
            let m = ada(aSST, au, rows: 3 ..< 6)
            ax = ax + aFF(Norm.rms(ax, eps: eps) * (1 + m[1]) + m[0]) * m[2]
        }
        v.x = vx
        au.x = ax
    }
}

/// The LTX-2.5 AV transformer. `computeDtype` is the activation dtype: `.float32` (parity) or `.bfloat16` (shipping);
/// weights stay in whatever dtype the store holds and are cast at use.
public final class LTXDiT {
    public let config: LTXConfig
    public let computeDtype: DType
    let patchify: LTXLinear, aPatchify: LTXLinear, projOut: LTXLinear, aProjOut: LTXLinear
    let adaln: AdaLN, aAdaln: AdaLN, promptAdaln: AdaLN, aPromptAdaln: AdaLN
    let caVss: AdaLN, caAss: AdaLN, caVgate: AdaLN, caAgate: AdaLN
    let outSST: MLXArray, aOutSST: MLXArray
    let keyframesEmbedding: MLXArray?
    public let blocks: [LTXBlock]
    var ropeCache: [String: (MLXArray, MLXArray)] = [:]
    /// Evaluate after every block (bounds the command-buffer size and the lazy graph).
    public var evalEveryBlock = true

    /// `blockIndices`: which transformer blocks to materialise (nil = all). Tests use [0, 47] with nothing else.
    public init(store: LTXWeights, config: LTXConfig = LTXConfig(), computeDtype: DType, blockIndices: [Int]? = nil) throws {
        self.config = config
        self.computeDtype = computeDtype
        let s = store
        patchify = try LTXLinear(s, "patchify_proj"); aPatchify = try LTXLinear(s, "audio_patchify_proj")
        projOut = try LTXLinear(s, "proj_out"); aProjOut = try LTXLinear(s, "audio_proj_out")
        adaln = try AdaLN(s, "adaln_single"); aAdaln = try AdaLN(s, "audio_adaln_single")
        promptAdaln = try AdaLN(s, "prompt_adaln_single"); aPromptAdaln = try AdaLN(s, "audio_prompt_adaln_single")
        caVss = try AdaLN(s, "av_ca_video_scale_shift_adaln_single"); caAss = try AdaLN(s, "av_ca_audio_scale_shift_adaln_single")
        caVgate = try AdaLN(s, "av_ca_a2v_gate_adaln_single"); caAgate = try AdaLN(s, "av_ca_v2a_gate_adaln_single")
        outSST = try s["scale_shift_table"]; aOutSST = try s["audio_scale_shift_table"]
        keyframesEmbedding = s.optional("keyframes_abs_pos_embedding")
        let idx = blockIndices ?? Array(0 ..< config.numLayers)
        blocks = try idx.map { try LTXBlock(s.sub("transformer_blocks.\($0)."), config: config) }
    }

    /// `TransformerArgsPreprocessor.prepare` + `MultiModalTransformerArgsPreprocessor.prepare` for one stream.
    func prepare(
        _ m: LTXModality, own: (LTXLinear, AdaLN, AdaLN, AdaLN, AdaLN), other: LTXModality, heads: Int, dim: Int,
        maxPos: [Float], otherCrossGateSigma: Float
    ) -> StreamArgs {
        let dt = computeDtype
        let (patch, ada, promptAda, ssAda, gateAda) = own
        var x = patch(m.latent.asType(dt))
        if m.keyframeTokens > 0, let emb = keyframesEmbedding {
            // x + mask * embedding with mask = 1 on the first latent frame's tokens
            let n = x.dim(1)
            let mask = (MLXArray(0 ..< Int32(n)) .< Int32(m.keyframeTokens)).reshaped(1, n, 1).asType(dt)
            x = x + mask * emb.asType(dt)
        }
        let scaled = m.timesteps.values.asType(.float32) * config.timestepScale
        let (mod, emb) = ada(scaled, dtype: dt)
        let (pmod, _) = promptAda(MLXArray([m.sigma * config.timestepScale]), dtype: dt)
        func cached(_ key: String?, _ make: () -> (MLXArray, MLXArray)) -> (MLXArray, MLXArray) {
            guard let key else { return make() }
            if let hit = ropeCache[key] { return hit }
            let t = make()
            eval(t.0, t.1)
            ropeCache[key] = t
            return t
        }
        let pe = cached(m.ropeKey.map { "pe-\($0)-\(dt)" }) {
            LTXRoPE.tables(mids: m.mids, maxPos: maxPos, innerDim: dim, heads: heads, theta: config.theta, dtype: dt)
        }
        let crossPE = cached(m.ropeKey.map { "cross-\($0)-\(dt)" }) {
            LTXRoPE.tables(
                mids: [m.mids[0]], maxPos: [max(config.videoMaxPos[0], config.audioMaxPos[0])],
                innerDim: config.audioDim, heads: config.videoHeads, theta: config.theta, dtype: dt)
        }
        let (ss, _) = ssAda(scaled, dtype: dt)
        let avFactor = config.avCaTimestepScale / config.timestepScale
        let (gate, _) = gateAda(MLXArray([otherCrossGateSigma * config.timestepScale * avFactor]), dtype: dt)
        return StreamArgs(
            x: x, context: m.context.asType(dt), modulation: mod.expandedDimensions(axis: 0),
            embedded: emb.expandedDimensions(axis: 0), indices: m.timesteps.indices.map { $0.reshaped(-1) },
            promptTs: pmod.expandedDimensions(axis: 0), pe: pe, crossPE: crossPE,
            crossScaleShift: ss.expandedDimensions(axis: 0), crossGate: gate.expandedDimensions(axis: 0))
    }

    func prepareBoth(video: LTXModality, audio: LTXModality) -> (StreamArgs, StreamArgs) {
        let c = config
        let v = prepare(
            video, own: (patchify, adaln, promptAdaln, caVss, caVgate), other: audio, heads: c.videoHeads, dim: c.videoDim,
            maxPos: c.videoMaxPos, otherCrossGateSigma: audio.sigma)
        let a = prepare(
            audio, own: (aPatchify, aAdaln, aPromptAdaln, caAss, caAgate), other: video, heads: c.audioHeads, dim: c.audioDim,
            maxPos: c.audioMaxPos, otherCrossGateSigma: video.sigma)
        return (v, a)
    }

    /// Output head of one stream: `proj_out(norm_out(x) * (1 + scale) + shift)` with the embedded timestep.
    func head(_ x: MLXArray, _ a: StreamArgs, sst: MLXArray, proj: LTXLinear) -> MLXArray {
        let e = a.gather(a.embedded)  // (1, N|K, dim)
        let t = sst.asType(x.dtype).expandedDimensions(axes: [0, 1]) + e.expandedDimensions(axis: 2)
        let shift = t[0..., 0..., 0, 0...], scale = t[0..., 0..., 1, 0...]
        return proj(Norm.layer(x, eps: config.normEps) * (1 + scale) + shift)
    }

    /// Velocity prediction for both streams (public entry for tools and tests).
    public func velocities(video: LTXModality, audio: LTXModality) -> (video: MLXArray, audio: MLXArray) { velocity(video: video, audio: audio) }

    /// Velocity prediction for both streams.
    func velocity(video: LTXModality, audio: LTXModality, onBlock: ((Int, StreamArgs, StreamArgs) -> Void)? = nil)
        -> (video: MLXArray, audio: MLXArray)
    {
        var (v, a) = prepareBoth(video: video, audio: audio)
        for (i, b) in blocks.enumerated() {
            b(video: &v, audio: &a)
            if evalEveryBlock { eval(v.x, a.x) }
            if let onBlock { onBlock(i, v, a) }
        }
        return (head(v.x, v, sst: outSST, proj: projOut), head(a.x, a, sst: aOutSST, proj: aProjOut))
    }

    /// `X0Model`: denoised = sample - velocity * timestep (fp32 math, rounded to the latent dtype).
    public func denoised(video: LTXModality, audio: LTXModality) -> (video: MLXArray, audio: MLXArray) {
        let (vv, av) = velocity(video: video, audio: audio)
        func x0(_ sample: MLXArray, _ vel: MLXArray, _ m: LTXModality) -> MLXArray {
            var ts = m.timesteps.values.asType(.float32)
            if let idx = m.timesteps.indices { ts = ts.take(idx.reshaped(-1), axis: 0) }
            return (sample.asType(.float32) - vel.asType(.float32) * ts.reshaped(1, -1, 1)).asType(sample.dtype)
        }
        return (x0(video.latent, vv, video), x0(audio.latent, av, audio))
    }
}
