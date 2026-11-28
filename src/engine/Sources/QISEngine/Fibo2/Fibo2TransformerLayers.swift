import Foundation
import MLX
import MLXNN

// MARK: - RMSNorm & Linear helpers

final class Fibo2RMSNorm {
    let weight: MLXArray
    let eps: Float

    init(weight: MLXArray, eps: Float = 1e-5) {
        self.weight = weight
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

final class Fibo2Linear {
    private enum Storage {
        case dense(weight: MLXArray, bias: MLXArray?)
        case quantized(QuantizedLinear)
    }

    private let storage: Storage

    init(store: WeightStore, prefix: String, inFeatures: Int, outFeatures: Int, bias: Bool) throws {
        let w = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures]).asType(.bfloat16)
        let b: MLXArray? = bias ? try store.take("\(prefix).bias", shape: [outFeatures]).asType(.bfloat16) : nil
        self.storage = .dense(weight: w, bias: b)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, inFeatures: Int, outFeatures: Int, bias: Bool) throws {
        let q = try quantizedStore.takeLinear(prefix, inFeatures: inFeatures, outFeatures: outFeatures, hasBias: bias)
        self.storage = .quantized(q)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight, let bias):
            if let bias {
                return addMM(bias, x, weight.transposed())
            }
            return matmul(x, weight.transposed())
        case .quantized(let q):
            return q(x)
        }
    }
}

// MARK: - TimestepEmbedder (Z-Image)

final class Fibo2TimestepEmbedder {
    let frequencyEmbeddingSize: Int
    let linear1: Fibo2Linear
    let linear2: Fibo2Linear

    init(store: WeightStore, prefix: String, outSize: Int, midSize: Int = 1024, frequencyEmbeddingSize: Int = 256) throws {
        self.frequencyEmbeddingSize = frequencyEmbeddingSize
        self.linear1 = try Fibo2Linear(store: store, prefix: "\(prefix).mlp.0", inFeatures: frequencyEmbeddingSize, outFeatures: midSize, bias: true)
        self.linear2 = try Fibo2Linear(store: store, prefix: "\(prefix).mlp.2", inFeatures: midSize, outFeatures: outSize, bias: true)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, outSize: Int, midSize: Int = 1024, frequencyEmbeddingSize: Int = 256) throws {
        self.frequencyEmbeddingSize = frequencyEmbeddingSize
        self.linear1 = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).mlp.0", inFeatures: frequencyEmbeddingSize, outFeatures: midSize, bias: true)
        self.linear2 = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).mlp.2", inFeatures: midSize, outFeatures: outSize, bias: true)
    }

    func callAsFunction(_ t: MLXArray) -> MLXArray {
        let freq = Self.timestepEmbedding(t, dim: frequencyEmbeddingSize)
        return linear2(silu(linear1(freq)))
    }

    private static func timestepEmbedding(_ t: MLXArray, dim: Int, maxPeriod: Double = 10000.0) -> MLXArray {
        let half = dim / 2
        let logPeriod = Float(-log(maxPeriod))
        let freqs = exp(logPeriod * MLXArray(Int32(0) ..< Int32(half)).asType(.float32) / Float(half))
        let args = t.asType(.float32).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
        return concatenated([cos(args), sin(args)], axis: -1)
    }
}

// MARK: - RopeEmbedder (Z-Image 3-axis complex RoPE with host float64 frequencies)

final class Fibo2RopeEmbedder {
    let axesDims: [Int]
    let freqsCis: [MLXArray]  // each [axisLen, axisDim/2, 2] float32

    init(theta: Double, axesDims: [Int], axesLens: [Int]) {
        self.axesDims = axesDims
        var tables: [MLXArray] = []
        tables.reserveCapacity(axesDims.count)
        for (d, e) in zip(axesDims, axesLens) {
            let freqs = ropeInverseFrequencies(base: theta, dim: d)  // [d/2], float32
            let positions = MLXArray(Int32(0) ..< Int32(e)).asType(.float32)  // [e]
            let angles = positions.expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)  // [e, d/2]
            let table = stacked([cos(angles), sin(angles)], axis: -1)  // [e, d/2, 2]
            tables.append(table)
        }
        eval(tables)
        self.freqsCis = tables
    }

    /// `ids`: `[N, 3]` int32 -> `[N, sum(axesDims)/2, 2]` float32.
    func callAsFunction(_ ids: MLXArray) -> MLXArray {
        var parts: [MLXArray] = []
        parts.reserveCapacity(axesDims.count)
        for i in 0 ..< axesDims.count {
            let idx = ids[0..., i].asType(.int32)
            parts.append(freqsCis[i][idx])
        }
        return concatenated(parts, axis: 1)
    }
}

// MARK: - Fibo2Attention

final class Fibo2Attention {
    let nHeads: Int
    let headDim: Int
    let scale: Float
    let toQ: Fibo2Linear
    let toK: Fibo2Linear
    let toV: Fibo2Linear
    let toOut: Fibo2Linear
    let normQ: Fibo2RMSNorm
    let normK: Fibo2RMSNorm

    init(store: WeightStore, prefix: String, dim: Int, nHeads: Int, kvDim: Int? = nil, eps: Float = 1e-5) throws {
        self.nHeads = nHeads
        self.headDim = dim / nHeads
        self.scale = 1.0 / Float(headDim).squareRoot()
        let kv = kvDim ?? dim
        self.toQ = try Fibo2Linear(store: store, prefix: "\(prefix).to_q", inFeatures: dim, outFeatures: dim, bias: false)
        self.toK = try Fibo2Linear(store: store, prefix: "\(prefix).to_k", inFeatures: kv, outFeatures: dim, bias: false)
        self.toV = try Fibo2Linear(store: store, prefix: "\(prefix).to_v", inFeatures: kv, outFeatures: dim, bias: false)
        self.toOut = try Fibo2Linear(store: store, prefix: "\(prefix).to_out.0", inFeatures: dim, outFeatures: dim, bias: false)
        self.normQ = Fibo2RMSNorm(weight: try store.take("\(prefix).norm_q.weight", shape: [headDim]).asType(.bfloat16), eps: eps)
        self.normK = Fibo2RMSNorm(weight: try store.take("\(prefix).norm_k.weight", shape: [headDim]).asType(.bfloat16), eps: eps)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, dim: Int, nHeads: Int, kvDim: Int? = nil, eps: Float = 1e-5) throws {
        self.nHeads = nHeads
        self.headDim = dim / nHeads
        self.scale = 1.0 / Float(headDim).squareRoot()
        let kv = kvDim ?? dim
        self.toQ = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).to_q", inFeatures: dim, outFeatures: dim, bias: false)
        self.toK = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).to_k", inFeatures: kv, outFeatures: dim, bias: false)
        self.toV = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).to_v", inFeatures: kv, outFeatures: dim, bias: false)
        self.toOut = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).to_out.0", inFeatures: dim, outFeatures: dim, bias: false)
        self.normQ = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).norm_q.weight", shape: [headDim]).asType(.bfloat16), eps: eps)
        self.normK = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).norm_k.weight", shape: [headDim]).asType(.bfloat16), eps: eps)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray? = nil,
        freqsCis: MLXArray? = nil
    ) -> MLXArray {
        let context = encoderHiddenStates ?? hiddenStates
        let b = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)
        let kvLen = context.dim(1)

        var q = normQ(toQ(hiddenStates).reshaped(b, seqLen, nHeads, headDim))
        var k = normK(toK(context).reshaped(b, kvLen, nHeads, headDim))
        var v = toV(context).reshaped(b, kvLen, nHeads, headDim)

        if let freqsCis {
            q = Self.applyRotaryEmb(q, freqsCis: freqsCis)
            k = Self.applyRotaryEmb(k, freqsCis: freqsCis)
        }

        q = q.transposed(0, 2, 1, 3)
        k = k.transposed(0, 2, 1, 3)
        v = v.transposed(0, 2, 1, 3)

        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        let flat = attn.transposed(0, 2, 1, 3).reshaped(b, seqLen, nHeads * headDim)
        return toOut(flat)
    }

    /// Exact port of `ZImageAttention.apply_rotary_emb` (`keep_float32 = false`).
    static func applyRotaryEmb(_ x: MLXArray, freqsCis: MLXArray) -> MLXArray {
        let dtype = x.dtype
        let b = x.dim(0)
        let seqLen = x.dim(1)
        let nHeads = x.dim(2)
        let headDim = x.dim(3)

        let pairs = x.reshaped(b, seqLen, nHeads, headDim / 2, 2)
        let xReal = pairs[0..., 0..., 0..., 0..., 0]
        let xImag = pairs[0..., 0..., 0..., 0..., 1]

        let freqsExp = freqsCis.expandedDimensions(axes: [0, 2])  // [1, S, 1, headDim/2, 2]
        let fCos = freqsExp[0..., 0..., 0..., 0..., 0]
        let fSin = freqsExp[0..., 0..., 0..., 0..., 1]

        let outReal = xReal * fCos - xImag * fSin
        let outImag = xReal * fSin + xImag * fCos
        return stacked([outReal, outImag], axis: -1)
            .reshaped(b, seqLen, nHeads, headDim)
            .asType(dtype)
    }
}

// MARK: - FeedForward (SwiGLU)

final class Fibo2FeedForward {
    let w1: Fibo2Linear
    let w2: Fibo2Linear
    let w3: Fibo2Linear

    init(store: WeightStore, prefix: String, dim: Int, hiddenDim: Int) throws {
        self.w1 = try Fibo2Linear(store: store, prefix: "\(prefix).w1", inFeatures: dim, outFeatures: hiddenDim, bias: false)
        self.w2 = try Fibo2Linear(store: store, prefix: "\(prefix).w2", inFeatures: hiddenDim, outFeatures: dim, bias: false)
        self.w3 = try Fibo2Linear(store: store, prefix: "\(prefix).w3", inFeatures: dim, outFeatures: hiddenDim, bias: false)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, dim: Int, hiddenDim: Int) throws {
        self.w1 = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).w1", inFeatures: dim, outFeatures: hiddenDim, bias: false)
        self.w2 = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).w2", inFeatures: hiddenDim, outFeatures: dim, bias: false)
        self.w3 = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).w3", inFeatures: dim, outFeatures: hiddenDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(silu(w1(x)) * w3(x))
    }
}

// MARK: - Fibo2Perceiver

final class Fibo2PerceiverLayer {
    let crossAttnNorm: Fibo2RMSNorm
    let crossAttention: Fibo2Attention
    let selfAttnNorm: Fibo2RMSNorm
    let selfAttention: Fibo2Attention
    let ffnNorm: Fibo2RMSNorm
    let ffn: Fibo2FeedForward

    init(store: WeightStore, prefix: String, config: Fibo2TransformerConfig) throws {
        let dim = config.dim
        let eps = config.normEps
        self.crossAttnNorm = Fibo2RMSNorm(weight: try store.take("\(prefix).cross_attn_norm.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.crossAttention = try Fibo2Attention(store: store, prefix: "\(prefix).cross_attention", dim: dim, nHeads: config.nHeads, kvDim: config.capFeatDim, eps: eps)
        self.selfAttnNorm = Fibo2RMSNorm(weight: try store.take("\(prefix).self_attn_norm.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.selfAttention = try Fibo2Attention(store: store, prefix: "\(prefix).self_attention", dim: dim, nHeads: config.nHeads, eps: eps)
        self.ffnNorm = Fibo2RMSNorm(weight: try store.take("\(prefix).ffn_norm.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.ffn = try Fibo2FeedForward(store: store, prefix: "\(prefix).ffn", dim: dim, hiddenDim: config.ffnHiddenDim)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Fibo2TransformerConfig) throws {
        let dim = config.dim
        let eps = config.normEps
        self.crossAttnNorm = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).cross_attn_norm.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.crossAttention = try Fibo2Attention(quantizedStore: quantizedStore, prefix: "\(prefix).cross_attention", dim: dim, nHeads: config.nHeads, kvDim: config.capFeatDim, eps: eps)
        self.selfAttnNorm = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).self_attn_norm.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.selfAttention = try Fibo2Attention(quantizedStore: quantizedStore, prefix: "\(prefix).self_attention", dim: dim, nHeads: config.nHeads, eps: eps)
        self.ffnNorm = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).ffn_norm.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.ffn = try Fibo2FeedForward(quantizedStore: quantizedStore, prefix: "\(prefix).ffn", dim: dim, hiddenDim: config.ffnHiddenDim)
    }

    func callAsFunction(_ latents: MLXArray, encoderHiddenStates: MLXArray) -> MLXArray {
        var h = latents + crossAttention(crossAttnNorm(latents), encoderHiddenStates: encoderHiddenStates)
        h = h + selfAttention(selfAttnNorm(h))
        return h + ffn(ffnNorm(h))
    }
}

final class Fibo2Perceiver {
    let minGist: Int
    let maxGist: Int
    let gistStep: Int
    let minTextLen: Int
    let maxTextLen: Int
    let latentQueries: MLXArray  // [maxGist, dim], bf16
    let layers: [Fibo2PerceiverLayer]
    let normOut: Fibo2RMSNorm

    init(store: WeightStore, prefix: String, config: Fibo2TransformerConfig) throws {
        self.minGist = config.minNumGistTokens
        self.maxGist = config.maxNumGistTokens
        self.gistStep = config.gistStep
        self.minTextLen = config.minTextLen
        self.maxTextLen = config.maxTextLen
        self.latentQueries = try store.take("\(prefix).latent_queries", shape: [config.maxNumGistTokens, config.dim]).asType(.bfloat16)
        var loaded: [Fibo2PerceiverLayer] = []
        loaded.reserveCapacity(config.perceiverNumLayers)
        for i in 0 ..< config.perceiverNumLayers {
            loaded.append(try Fibo2PerceiverLayer(store: store, prefix: "\(prefix).layers.\(i)", config: config))
        }
        self.layers = loaded
        self.normOut = Fibo2RMSNorm(weight: try store.take("\(prefix).norm_out.weight", shape: [config.dim]).asType(.bfloat16), eps: config.normEps)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Fibo2TransformerConfig) throws {
        self.minGist = config.minNumGistTokens
        self.maxGist = config.maxNumGistTokens
        self.gistStep = config.gistStep
        self.minTextLen = config.minTextLen
        self.maxTextLen = config.maxTextLen
        self.latentQueries = try quantizedStore.takeDense("\(prefix).latent_queries", shape: [config.maxNumGistTokens, config.dim]).asType(.bfloat16)
        var loaded: [Fibo2PerceiverLayer] = []
        loaded.reserveCapacity(config.perceiverNumLayers)
        for i in 0 ..< config.perceiverNumLayers {
            loaded.append(try Fibo2PerceiverLayer(quantizedStore: quantizedStore, prefix: "\(prefix).layers.\(i)", config: config))
        }
        self.layers = loaded
        self.normOut = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).norm_out.weight", shape: [config.dim]).asType(.bfloat16), eps: config.normEps)
    }

    func gistCount(textLength: Int) -> Int {
        let ratio = min(1.0, max(0.0, Double(textLength - minTextLen) / Double(maxTextLen - minTextLen)))
        let raw = Double(minGist) + ratio * Double(maxGist - minGist)
        let quantized = Int(ceil(raw / Double(gistStep))) * gistStep
        return max(minGist, min(maxGist, quantized))
    }

    func callAsFunction(_ encoderHiddenStates: MLXArray, numGistTokens: Int) -> MLXArray {
        let b = encoderHiddenStates.dim(0)
        var latents = broadcast(
            latentQueries[0 ..< numGistTokens].expandedDimensions(axis: 0),
            to: [b, numGistTokens, latentQueries.dim(1)]
        )
        for layer in layers {
            latents = layer(latents, encoderHiddenStates: encoderHiddenStates)
        }
        return normOut(latents)
    }
}

// MARK: - Fibo2TransformerBlock

final class Fibo2TransformerBlock {
    let attention: Fibo2Attention
    let feedForward: Fibo2FeedForward
    let attentionNorm1: Fibo2RMSNorm
    let attentionNorm2: Fibo2RMSNorm
    let ffnNorm1: Fibo2RMSNorm
    let ffnNorm2: Fibo2RMSNorm
    let adaLNModulation: Fibo2Linear

    let crossAttnNorm1: Fibo2RMSNorm?
    let crossAttention: Fibo2Attention?
    let crossAttnNorm2: Fibo2RMSNorm?
    let crossAttnGate: MLXArray?  // [1], bf16

    init(store: WeightStore, prefix: String, config: Fibo2TransformerConfig, hasCrossAttention: Bool) throws {
        let dim = config.dim
        let eps = config.normEps
        self.attention = try Fibo2Attention(store: store, prefix: "\(prefix).attention", dim: dim, nHeads: config.nHeads, eps: eps)
        self.feedForward = try Fibo2FeedForward(store: store, prefix: "\(prefix).feed_forward", dim: dim, hiddenDim: config.ffnHiddenDim)
        self.attentionNorm1 = Fibo2RMSNorm(weight: try store.take("\(prefix).attention_norm1.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.attentionNorm2 = Fibo2RMSNorm(weight: try store.take("\(prefix).attention_norm2.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.ffnNorm1 = Fibo2RMSNorm(weight: try store.take("\(prefix).ffn_norm1.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.ffnNorm2 = Fibo2RMSNorm(weight: try store.take("\(prefix).ffn_norm2.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.adaLNModulation = try Fibo2Linear(store: store, prefix: "\(prefix).adaLN_modulation.0", inFeatures: config.timeEmbDim, outFeatures: 4 * dim, bias: true)

        if hasCrossAttention {
            self.crossAttnNorm1 = Fibo2RMSNorm(weight: try store.take("\(prefix).cross_attn_norm1.weight", shape: [dim]).asType(.bfloat16), eps: eps)
            self.crossAttention = try Fibo2Attention(store: store, prefix: "\(prefix).cross_attention", dim: dim, nHeads: config.nHeads, kvDim: config.capFeatDim, eps: eps)
            self.crossAttnNorm2 = Fibo2RMSNorm(weight: try store.take("\(prefix).cross_attn_norm2.weight", shape: [dim]).asType(.bfloat16), eps: eps)
            self.crossAttnGate = try store.take("\(prefix).cross_attn_gate", shape: [1]).asType(.bfloat16)
        } else {
            self.crossAttnNorm1 = nil
            self.crossAttention = nil
            self.crossAttnNorm2 = nil
            self.crossAttnGate = nil
        }
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Fibo2TransformerConfig, hasCrossAttention: Bool) throws {
        let dim = config.dim
        let eps = config.normEps
        self.attention = try Fibo2Attention(quantizedStore: quantizedStore, prefix: "\(prefix).attention", dim: dim, nHeads: config.nHeads, eps: eps)
        self.feedForward = try Fibo2FeedForward(quantizedStore: quantizedStore, prefix: "\(prefix).feed_forward", dim: dim, hiddenDim: config.ffnHiddenDim)
        self.attentionNorm1 = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).attention_norm1.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.attentionNorm2 = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).attention_norm2.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.ffnNorm1 = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).ffn_norm1.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.ffnNorm2 = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).ffn_norm2.weight", shape: [dim]).asType(.bfloat16), eps: eps)
        self.adaLNModulation = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).adaLN_modulation.0", inFeatures: config.timeEmbDim, outFeatures: 4 * dim, bias: true)

        if hasCrossAttention {
            self.crossAttnNorm1 = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).cross_attn_norm1.weight", shape: [dim]).asType(.bfloat16), eps: eps)
            self.crossAttention = try Fibo2Attention(quantizedStore: quantizedStore, prefix: "\(prefix).cross_attention", dim: dim, nHeads: config.nHeads, kvDim: config.capFeatDim, eps: eps)
            self.crossAttnNorm2 = Fibo2RMSNorm(weight: try quantizedStore.takeDense("\(prefix).cross_attn_norm2.weight", shape: [dim]).asType(.bfloat16), eps: eps)
            self.crossAttnGate = try quantizedStore.takeDense("\(prefix).cross_attn_gate", shape: [1]).asType(.bfloat16)
        } else {
            self.crossAttnNorm1 = nil
            self.crossAttention = nil
            self.crossAttnNorm2 = nil
            self.crossAttnGate = nil
        }
    }

    func callAsFunction(
        _ x: MLXArray,
        freqsCis: MLXArray,
        tNoisy: MLXArray,
        tClean: MLXArray? = nil,
        noiseMask: MLXArray? = nil,
        encoderHiddenStates: MLXArray? = nil
    ) -> MLXArray {
        var mod = adaLNModulation(tNoisy).expandedDimensions(axis: 1)  // [B, 1, 4*D]
        if let noiseMask, let tClean {
            let modClean = adaLNModulation(tClean).expandedDimensions(axis: 1)
            mod = which(noiseMask.expandedDimensions(axis: 2), mod, modClean)
        }
        let parts = split(mod, parts: 4, axis: 2)
        let scaleMSA = Float(1.0) + parts[0]
        let gateMSA = tanh(parts[1])
        let scaleMLP = Float(1.0) + parts[2]
        let gateMLP = tanh(parts[3])

        let attnOut = attention(attentionNorm1(x) * scaleMSA, freqsCis: freqsCis)
        var h = x + gateMSA * attentionNorm2(attnOut)

        if let crossAttention, let crossAttnNorm1, let crossAttnNorm2, let crossAttnGate {
            let crossOut = crossAttention(crossAttnNorm1(h), encoderHiddenStates: encoderHiddenStates)
            h = h + tanh(crossAttnGate) * crossAttnNorm2(crossOut)
        }

        let ffnOut = feedForward(ffnNorm1(h) * scaleMLP)
        return h + gateMLP * ffnNorm2(ffnOut)
    }
}

// MARK: - FinalLayer (Z-Image)

final class Fibo2FinalLayer {
    let linear: Fibo2Linear
    let adaLNModulation: Fibo2Linear

    init(store: WeightStore, prefix: String, hiddenSize: Int, outChannels: Int, timeEmbDim: Int) throws {
        self.linear = try Fibo2Linear(store: store, prefix: "\(prefix).linear", inFeatures: hiddenSize, outFeatures: outChannels, bias: true)
        self.adaLNModulation = try Fibo2Linear(store: store, prefix: "\(prefix).adaLN_modulation.1", inFeatures: timeEmbDim, outFeatures: hiddenSize, bias: true)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, hiddenSize: Int, outChannels: Int, timeEmbDim: Int) throws {
        self.linear = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).linear", inFeatures: hiddenSize, outFeatures: outChannels, bias: true)
        self.adaLNModulation = try Fibo2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).adaLN_modulation.1", inFeatures: timeEmbDim, outFeatures: hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray, c: MLXArray) -> MLXArray {
        let scale = (Float(1.0) + adaLNModulation(silu(c))).expandedDimensions(axis: 1)
        let normed = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: 1e-6) * scale
        return linear(normed)
    }
}
