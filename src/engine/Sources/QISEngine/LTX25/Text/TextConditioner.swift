import Foundation
import MLX
import MLXNN

/// Gemma hidden states -> video / audio text contexts: `FeatureExtractorV2` (per-token LTXRMS over the hidden dim,
/// 49 layers flattened, two aggregate projections) followed by the two `Embeddings1DConnector`s (8 gated-attention
/// blocks, 128 learnable registers replacing padding). Weights: `text_embedding_projection.*` from the text-encoder
/// file, connectors from the DiT checkpoint (`model.diffusion_model.{video,audio}_embeddings_connector.*`).
public final class TextConditioner {
    let videoProj: (w: MLXArray, b: MLXArray), audioProj: (w: MLXArray, b: MLXArray)
    let video: Connector, audio: Connector
    let embeddingDim = 3840
    public let computeDtype: DType

    final class Connector {
        let registers: MLXArray
        let blocks: [(attn: LTXAttention, ff: LTXFeedForward)]
        let heads: Int, dim: Int
        let maxPos: Float

        init(_ s: LTXWeights, heads: Int, headDim: Int, layers: Int = 8, maxPos: Float = 4096) throws {
            registers = try s["learnable_registers"]
            blocks = try (0 ..< layers).map {
                (try LTXAttention(s, "transformer_1d_blocks.\($0).attn1", heads: heads, dimHead: headDim),
                 try LTXFeedForward(s, "transformer_1d_blocks.\($0).ff"))
            }
            self.heads = heads
            dim = heads * headDim
            self.maxPos = maxPos
        }

        /// `features`: (1, T, dim) with valid tokens moved to the front; `valid`: number of real tokens.
        func callAsFunction(_ features: MLXArray, valid: Int, theta: Double) -> MLXArray {
            let t = features.dim(1)
            let reps = t / registers.dim(0)
            let regs = tiled(registers.asType(features.dtype), repetitions: [reps, 1]).expandedDimensions(axis: 0)
            let keep = (MLXArray(0 ..< Int32(t)) .< Int32(valid)).reshaped(1, t, 1)
            var h = which(keep, features, regs)
            let mids = [(0 ..< t).map { Float($0) }]
            let pe = LTXRoPE.tables(mids: mids, maxPos: [maxPos], innerDim: dim, heads: heads, theta: theta, dtype: h.dtype)
            for b in blocks {
                h = h + b.attn(Norm.rms(h), pe: pe)
                h = h + b.ff(Norm.rms(h))
            }
            return Norm.rms(h)
        }
    }

    /// `textStore`: text-encoder file weights; `ditStore`: DiT checkpoint weights (prefix `model.diffusion_model.`).
    public init(textStore: LTXWeights, ditStore: LTXWeights, computeDtype: DType) throws {
        self.computeDtype = computeDtype
        videoProj = (try textStore["text_embedding_projection.video_aggregate_embed.weight"],
                     try textStore["text_embedding_projection.video_aggregate_embed.bias"])
        audioProj = (try textStore["text_embedding_projection.audio_aggregate_embed.weight"],
                     try textStore["text_embedding_projection.audio_aggregate_embed.bias"])
        video = try Connector(ditStore.sub("video_embeddings_connector."), heads: 32, headDim: 128)
        audio = try Connector(ditStore.sub("audio_embeddings_connector."), heads: 32, headDim: 64)
    }

    /// `norm_and_concat_per_token_rms`: (T, D*L) in `computeDtype`, zero at padding.
    public func normalized(_ hidden: [MLXArray], mask: MLXArray) -> MLXArray {
        let enc = stacked(hidden.map { $0.asType(computeDtype) }, axis: -1)  // (1, T, D, L)
        let variance = mean(enc * enc, axis: 2, keepDims: true)
        let normed = enc * rsqrt(variance + 1e-6)
        let (b, t, d, l) = (normed.dim(0), normed.dim(1), normed.dim(2), normed.dim(3))
        let flat = normed.reshaped(b, t, d * l)
        return which((mask .> 0).reshaped(b, t, 1), flat, MLXArray(0).asType(flat.dtype))
    }

    func project(_ x: MLXArray, _ p: (w: MLXArray, b: MLXArray), outDim: Int) -> MLXArray {
        let scale = Float((Double(outDim) / Double(embeddingDim)).squareRoot())
        let w = p.w.asType(x.dtype)
        let bias = p.b.asType(x.dtype)
        var parts: [MLXArray] = []
        let t = x.dim(1)
        var s = 0
        while s < t {  // bound each command buffer (the 188160-wide projection is large)
            let e = min(s + 128, t)
            let y = addMM(bias, x[0..., s ..< e, 0...] * scale, w.T)
            eval(y)
            parts.append(y)
            s = e
        }
        return concatenated(parts, axis: 1)
    }

    /// Features before the connectors (video, audio) — `FeatureExtractorV2.forward`.
    public func features(_ hidden: [MLXArray], mask: MLXArray) -> (video: MLXArray, audio: MLXArray) {
        let n = normalized(hidden, mask: mask)
        return (project(n, videoProj, outDim: 4096), project(n, audioProj, outDim: 2048))
    }

    /// Right-pad order: valid tokens first (stable), as `_compute_right_pad_order` / `_apply_right_pad_order`.
    static func rightPad(_ f: MLXArray, mask: MLXArray) -> (MLXArray, Int) {
        let m = mask.asType(.int32).reshaped(-1)
        let t = m.dim(0)
        let valid = Int(m.sum().item(Int32.self))
        // left-padded input: valid tokens already contiguous at the end; rotate them to the front, pad after.
        let host = m.asArray(Int32.self)
        let validIdx = (0 ..< t).filter { host[$0] > 0 } + (0 ..< t).filter { host[$0] == 0 }
        let idx = MLXArray(validIdx.map { Int32($0) })
        return (f.take(idx, axis: 1), valid)
    }

    /// Full path: hidden states -> (video context (1,T,4096), audio context (1,T,2048)).
    public func contexts(_ hidden: [MLXArray], mask: MLXArray, theta: Double = 10000) -> (video: MLXArray, audio: MLXArray) {
        let (vf, af) = features(hidden, mask: mask)
        let (vr, valid) = Self.rightPad(vf, mask: mask)
        let (ar, _) = Self.rightPad(af, mask: mask)
        let v = video(vr, valid: valid, theta: theta)
        let a = audio(ar, valid: valid, theta: theta)
        eval(v, a)
        return (v, a)
    }
}
