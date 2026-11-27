import Foundation
import MLX
import MLXNN

// MARK: - Config

/// Configuration matching `mflux/models/ideogram4/model/ideogram4_transformer/config.py`.
public struct Ideogram4Config: Sendable, Equatable {
    public let embDim: Int
    public let numLayers: Int
    public let numHeads: Int
    public let intermediateSize: Int
    public let adalnDim: Int
    public let inChannels: Int
    public let llmFeaturesDim: Int
    public let ropeTheta: Int
    public let mropeSection: [Int]
    public let normEps: Float

    public init(
        embDim: Int = 4608,
        numLayers: Int = 34,
        numHeads: Int = 18,
        intermediateSize: Int = 12288,
        adalnDim: Int = 512,
        inChannels: Int = 128,
        llmFeaturesDim: Int = 4096 * 13,
        ropeTheta: Int = 5_000_000,
        mropeSection: [Int] = [24, 20, 20],
        normEps: Float = 1e-5
    ) {
        self.embDim = embDim
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.intermediateSize = intermediateSize
        self.adalnDim = adalnDim
        self.inChannels = inChannels
        self.llmFeaturesDim = llmFeaturesDim
        self.ropeTheta = ropeTheta
        self.mropeSection = mropeSection
        self.normEps = normEps
    }

    public static let `default` = Ideogram4Config()
}

// MARK: - Linear wrapper (FP8 for original checkpoints, QuantizedLinear for converted checkpoints)

final class Ideogram4Linear {
    private enum Storage {
        case fp8(Fp8Linear)
        case quantized(QuantizedLinear)
    }

    private let storage: Storage

    init(
        store: WeightStore,
        prefix: String,
        inFeatures: Int,
        outFeatures: Int,
        bias hasBias: Bool,
        computeDType: DType = .bfloat16
    ) throws {
        self.storage = .fp8(
            try Fp8Linear(
                store: store,
                prefix: prefix,
                inFeatures: inFeatures,
                outFeatures: outFeatures,
                bias: hasBias,
                computeDType: computeDType
            )
        )
    }

    init(
        quantizedStore: QuantizedWeightStore,
        prefix: String,
        inFeatures: Int,
        outFeatures: Int,
        bias hasBias: Bool
    ) throws {
        self.storage = .quantized(
            try quantizedStore.takeLinear(
                prefix,
                inFeatures: inFeatures,
                outFeatures: outFeatures,
                hasBias: hasBias
            )
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .fp8(let fp8):
            return fp8(x)
        case .quantized(let q):
            return q(x)
        }
    }
}

// MARK: - Norms & Modulation (matching modulation.py)

final class Ideogram4RMSNorm {
    let weight: MLXArray  // [dim], bf16
    let eps: Float

    init(store: WeightStore, key: String, dim: Int, eps: Float = 1e-6) throws {
        self.weight = try store.take(key, shape: [dim]).asType(.bfloat16)
        self.eps = eps
    }

    init(quantizedStore: QuantizedWeightStore, key: String, dim: Int, eps: Float = 1e-6) throws {
        self.weight = try quantizedStore.takeDense(key, shape: [dim]).asType(.bfloat16)
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inputDType = x.dtype
        let x32 = x.asType(.float32)
        let variance = mean(square(x32), axis: -1, keepDims: true)
        let normed = x32 * rsqrt(variance + eps)
        return (weight.asType(.float32) * normed).asType(inputDType)
    }
}

final class Ideogram4LayerNormNoAffine {
    let eps: Float

    init(eps: Float = 1e-6) {
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inputDType = x.dtype
        let x32 = x.asType(.float32)
        let m = mean(x32, axis: -1, keepDims: true)
        let diff = x32 - m
        let variance = mean(square(diff), axis: -1, keepDims: true)
        return (diff * rsqrt(variance + eps)).asType(inputDType)
    }
}

final class Ideogram4EmbedScalar {
    let dim: Int
    let rangeMin: Float
    let rangeMax: Float
    let mlpIn: Ideogram4Linear
    let mlpOut: Ideogram4Linear
    let sinusoidalFreq: MLXArray  // [dim/2], float32

    init(store: WeightStore, prefix: String, dim: Int, rangeMin: Float = 0.0, rangeMax: Float = 1.0) throws {
        self.dim = dim
        self.rangeMin = rangeMin
        self.rangeMax = rangeMax
        self.mlpIn = try Ideogram4Linear(store: store, prefix: "\(prefix).mlp_in", inFeatures: dim, outFeatures: dim, bias: true)
        self.mlpOut = try Ideogram4Linear(store: store, prefix: "\(prefix).mlp_out", inFeatures: dim, outFeatures: dim, bias: true)

        let half = dim / 2
        let freqStep = Float(Foundation.log(1e4) / Double(half - 1))
        self.sinusoidalFreq = exp(MLXArray(Int32(0) ..< Int32(half)).asType(.float32) * (-freqStep))
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, dim: Int, rangeMin: Float = 0.0, rangeMax: Float = 1.0) throws {
        self.dim = dim
        self.rangeMin = rangeMin
        self.rangeMax = rangeMax
        self.mlpIn = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).mlp_in", inFeatures: dim, outFeatures: dim, bias: true)
        self.mlpOut = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).mlp_out", inFeatures: dim, outFeatures: dim, bias: true)

        let half = dim / 2
        let freqStep = Float(Foundation.log(1e4) / Double(half - 1))
        self.sinusoidalFreq = exp(MLXArray(Int32(0) ..< Int32(half)).asType(.float32) * (-freqStep))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let scaled = Float(1e4) * (x32 - rangeMin) / (rangeMax - rangeMin)
        var emb = scaled.expandedDimensions(axis: -1) * sinusoidalFreq
        emb = concatenated([sin(emb), cos(emb)], axis: -1)
        if dim % 2 != 0 {
            var widths = Array(repeating: IntOrPair(0), count: emb.ndim)
            widths[emb.ndim - 1] = IntOrPair((0, 1))
            emb = padded(emb, widths: widths)
        }
        emb = emb.asType(.bfloat16)
        emb = silu(mlpIn(emb))
        return mlpOut(emb)
    }
}

final class Ideogram4FinalLayer {
    let normFinal: Ideogram4LayerNormNoAffine
    let linear: Ideogram4Linear
    let adalnModulation: Ideogram4Linear

    init(store: WeightStore, prefix: String, hiddenSize: Int, outChannels: Int, adalnDim: Int) throws {
        self.normFinal = Ideogram4LayerNormNoAffine(eps: 1e-6)
        self.linear = try Ideogram4Linear(store: store, prefix: "\(prefix).linear", inFeatures: hiddenSize, outFeatures: outChannels, bias: true)
        self.adalnModulation = try Ideogram4Linear(store: store, prefix: "\(prefix).adaln_modulation", inFeatures: adalnDim, outFeatures: hiddenSize, bias: true)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, hiddenSize: Int, outChannels: Int, adalnDim: Int) throws {
        self.normFinal = Ideogram4LayerNormNoAffine(eps: 1e-6)
        self.linear = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).linear", inFeatures: hiddenSize, outFeatures: outChannels, bias: true)
        self.adalnModulation = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).adaln_modulation", inFeatures: adalnDim, outFeatures: hiddenSize, bias: true)
    }

    func callAsFunction(_ x: MLXArray, c: MLXArray) -> MLXArray {
        let scale = Float(1.0) + adalnModulation(silu(c))
        return linear(normFinal(x) * scale)
    }
}

// MARK: - MRoPE (matching rope_embedder.py)

final class Ideogram4MRoPE {
    let headDim: Int
    let invFreq: MLXArray       // [headDim / 2], float32
    let axisSelector: MLXArray  // [headDim / 2], int32

    init(headDim: Int, base: Int, mropeSection: [Int]) {
        self.headDim = headDim
        let half = headDim / 2
        self.invFreq = ropeInverseFrequencies(base: Double(base), dim: headDim)

        var selector = [Int32](repeating: 0, count: half)
        for (axis, offset) in [(1, 1), (2, 2)] {
            let length = mropeSection[axis] * 3
            var idx = offset
            while idx < length {
                selector[idx] = Int32(axis)
                idx += 3
            }
        }
        self.axisSelector = MLXArray(selector)
    }

    func callAsFunction(_ positionIds: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        let batch = positionIds.dim(0)
        let seqLen = positionIds.dim(1)
        let pos = positionIds.asType(.float32)
        let inv = invFreq.reshaped(1, 1, -1)

        var freqs: [MLXArray] = []
        freqs.reserveCapacity(3)
        for axis in 0 ..< 3 {
            let axisPos = pos[0..., 0..., axis].expandedDimensions(axis: -1)
            freqs.append(axisPos * inv)
        }
        let freqStack = stacked(freqs, axis: -2)  // [B, L, 3, D/2]
        let selector = broadcast(
            axisSelector.reshaped(1, 1, 1, -1),
            to: [batch, seqLen, 1, axisSelector.dim(0)]
        )
        let freqsT = takeAlong(freqStack, selector, axis: -2).squeezed(axis: -2)  // [B, L, D/2]
        let emb = concatenated([freqsT, freqsT], axis: -1)  // [B, L, D]
        return (cos(emb), sin(emb))
    }

    static func applyRotaryPosEmb(
        q: MLXArray,
        k: MLXArray,
        cos: MLXArray,
        sin: MLXArray
    ) -> (MLXArray, MLXArray) {
        let cosExp = cos.expandedDimensions(axis: 1)
        let sinExp = sin.expandedDimensions(axis: 1)
        let qEmbed = (q * cosExp) + (rotateHalf(q) * sinExp)
        let kEmbed = (k * cosExp) + (rotateHalf(k) * sinExp)
        return (qEmbed, kEmbed)
    }

    static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(x.ndim - 1) / 2
        let x1 = x[.ellipsis, 0 ..< half]
        let x2 = x[.ellipsis, half...]
        return concatenated([-x2, x1], axis: -1)
    }
}

// MARK: - Attention, MLP, Block (matching attention.py, feed_forward.py, transformer_block.py)

final class Ideogram4Attention {
    let hiddenSize: Int
    let numHeads: Int
    let headDim: Int
    let scaling: Float
    let qkv: Ideogram4Linear
    let normQ: Ideogram4RMSNorm
    let normK: Ideogram4RMSNorm
    let o: Ideogram4Linear

    init(store: WeightStore, prefix: String, hiddenSize: Int, numHeads: Int, eps: Float = 1e-5) throws {
        precondition(hiddenSize % numHeads == 0, "hiddenSize must be divisible by numHeads")
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.headDim = hiddenSize / numHeads
        self.scaling = 1.0 / Float(self.headDim).squareRoot()
        self.qkv = try Ideogram4Linear(store: store, prefix: "\(prefix).qkv", inFeatures: hiddenSize, outFeatures: hiddenSize * 3, bias: false)
        self.normQ = try Ideogram4RMSNorm(store: store, key: "\(prefix).norm_q.weight", dim: self.headDim, eps: eps)
        self.normK = try Ideogram4RMSNorm(store: store, key: "\(prefix).norm_k.weight", dim: self.headDim, eps: eps)
        self.o = try Ideogram4Linear(store: store, prefix: "\(prefix).o", inFeatures: hiddenSize, outFeatures: hiddenSize, bias: false)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, hiddenSize: Int, numHeads: Int, eps: Float = 1e-5) throws {
        precondition(hiddenSize % numHeads == 0, "hiddenSize must be divisible by numHeads")
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.headDim = hiddenSize / numHeads
        self.scaling = 1.0 / Float(self.headDim).squareRoot()
        self.qkv = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).qkv", inFeatures: hiddenSize, outFeatures: hiddenSize * 3, bias: false)
        self.normQ = try Ideogram4RMSNorm(quantizedStore: quantizedStore, key: "\(prefix).norm_q.weight", dim: self.headDim, eps: eps)
        self.normK = try Ideogram4RMSNorm(quantizedStore: quantizedStore, key: "\(prefix).norm_k.weight", dim: self.headDim, eps: eps)
        self.o = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).o", inFeatures: hiddenSize, outFeatures: hiddenSize, bias: false)
    }

    func callAsFunction(
        _ x: MLXArray,
        segmentMask: MLXArray,
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)

        let qkvOut = qkv(x).reshaped(batch, seqLen, 3, numHeads, headDim)
        var q = normQ(qkvOut[0..., 0..., 0, 0..., 0...]).transposed(0, 2, 1, 3)
        var k = normK(qkvOut[0..., 0..., 1, 0..., 0...]).transposed(0, 2, 1, 3)
        let v = qkvOut[0..., 0..., 2, 0..., 0...].transposed(0, 2, 1, 3)

        (q, k) = Ideogram4MRoPE.applyRotaryPosEmb(q: q, k: k, cos: cos, sin: sin)

        let attnOut = MLXFast.scaledDotProductAttention(
            queries: q.asType(.float32),
            keys: k.asType(.float32),
            values: v.asType(.float32),
            scale: scaling,
            mask: .array(segmentMask)
        )
        let merged = attnOut.asType(x.dtype)
            .transposed(0, 2, 1, 3)
            .reshaped(batch, seqLen, hiddenSize)
        return o(merged)
    }
}

final class Ideogram4MLP {
    let w1: Ideogram4Linear
    let w2: Ideogram4Linear
    let w3: Ideogram4Linear

    init(store: WeightStore, prefix: String, dim: Int, hiddenDim: Int) throws {
        self.w1 = try Ideogram4Linear(store: store, prefix: "\(prefix).w1", inFeatures: dim, outFeatures: hiddenDim, bias: false)
        self.w2 = try Ideogram4Linear(store: store, prefix: "\(prefix).w2", inFeatures: hiddenDim, outFeatures: dim, bias: false)
        self.w3 = try Ideogram4Linear(store: store, prefix: "\(prefix).w3", inFeatures: dim, outFeatures: hiddenDim, bias: false)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, dim: Int, hiddenDim: Int) throws {
        self.w1 = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).w1", inFeatures: dim, outFeatures: hiddenDim, bias: false)
        self.w2 = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).w2", inFeatures: hiddenDim, outFeatures: dim, bias: false)
        self.w3 = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).w3", inFeatures: dim, outFeatures: hiddenDim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(silu(w1(x)) * w3(x))
    }
}

final class Ideogram4TransformerBlock {
    let attention: Ideogram4Attention
    let feedForward: Ideogram4MLP
    let attentionNorm1: Ideogram4RMSNorm
    let ffnNorm1: Ideogram4RMSNorm
    let attentionNorm2: Ideogram4RMSNorm
    let ffnNorm2: Ideogram4RMSNorm
    let adalnModulation: Ideogram4Linear

    init(
        store: WeightStore,
        prefix: String,
        hiddenSize: Int,
        intermediateSize: Int,
        numHeads: Int,
        normEps: Float,
        adalnDim: Int
    ) throws {
        self.attention = try Ideogram4Attention(store: store, prefix: "\(prefix).attention", hiddenSize: hiddenSize, numHeads: numHeads, eps: 1e-5)
        self.feedForward = try Ideogram4MLP(store: store, prefix: "\(prefix).feed_forward", dim: hiddenSize, hiddenDim: intermediateSize)
        self.attentionNorm1 = try Ideogram4RMSNorm(store: store, key: "\(prefix).attention_norm1.weight", dim: hiddenSize, eps: normEps)
        self.ffnNorm1 = try Ideogram4RMSNorm(store: store, key: "\(prefix).ffn_norm1.weight", dim: hiddenSize, eps: normEps)
        self.attentionNorm2 = try Ideogram4RMSNorm(store: store, key: "\(prefix).attention_norm2.weight", dim: hiddenSize, eps: normEps)
        self.ffnNorm2 = try Ideogram4RMSNorm(store: store, key: "\(prefix).ffn_norm2.weight", dim: hiddenSize, eps: normEps)
        self.adalnModulation = try Ideogram4Linear(store: store, prefix: "\(prefix).adaln_modulation", inFeatures: adalnDim, outFeatures: 4 * hiddenSize, bias: true)
    }

    init(
        quantizedStore: QuantizedWeightStore,
        prefix: String,
        hiddenSize: Int,
        intermediateSize: Int,
        numHeads: Int,
        normEps: Float,
        adalnDim: Int
    ) throws {
        self.attention = try Ideogram4Attention(quantizedStore: quantizedStore, prefix: "\(prefix).attention", hiddenSize: hiddenSize, numHeads: numHeads, eps: 1e-5)
        self.feedForward = try Ideogram4MLP(quantizedStore: quantizedStore, prefix: "\(prefix).feed_forward", dim: hiddenSize, hiddenDim: intermediateSize)
        self.attentionNorm1 = try Ideogram4RMSNorm(quantizedStore: quantizedStore, key: "\(prefix).attention_norm1.weight", dim: hiddenSize, eps: normEps)
        self.ffnNorm1 = try Ideogram4RMSNorm(quantizedStore: quantizedStore, key: "\(prefix).ffn_norm1.weight", dim: hiddenSize, eps: normEps)
        self.attentionNorm2 = try Ideogram4RMSNorm(quantizedStore: quantizedStore, key: "\(prefix).attention_norm2.weight", dim: hiddenSize, eps: normEps)
        self.ffnNorm2 = try Ideogram4RMSNorm(quantizedStore: quantizedStore, key: "\(prefix).ffn_norm2.weight", dim: hiddenSize, eps: normEps)
        self.adalnModulation = try Ideogram4Linear(quantizedStore: quantizedStore, prefix: "\(prefix).adaln_modulation", inFeatures: adalnDim, outFeatures: 4 * hiddenSize, bias: true)
    }

    func callAsFunction(
        _ x: MLXArray,
        segmentMask: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        adalnInput: MLXArray
    ) -> MLXArray {
        let mod = adalnModulation(adalnInput)
        let parts = split(mod, parts: 4, axis: -1)
        let scaleMSA = Float(1.0) + parts[0]
        let gateMSA = tanh(parts[1])
        let scaleMLP = Float(1.0) + parts[2]
        let gateMLP = tanh(parts[3])

        let attnOut = attention(
            attentionNorm1(x) * scaleMSA,
            segmentMask: segmentMask,
            cos: cos,
            sin: sin
        )
        let h = x + gateMSA * attentionNorm2(attnOut)
        let ffnOut = feedForward(ffnNorm1(h) * scaleMLP)
        return h + gateMLP * ffnNorm2(ffnOut)
    }
}
