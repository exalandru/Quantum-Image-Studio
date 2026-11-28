import Foundation
import MLX
import MLXNN

// MARK: - Building blocks (direct port of mflux qwen3_vl + qwen3_text_rotary_embedding)

/// Matches `Qwen3VLRMSNorm` in `mflux/models/common_models/qwen3_vl/qwen3_vl_rms_norm.py`.
/// Computes variance and scaling in float32, then casts back to the input dtype.
final class Qwen3RMSNorm {
    let weight: MLXArray
    let eps: Float
    let roundBeforeWeight: Bool

    init(weight: MLXArray, eps: Float = 1e-6, roundBeforeWeight: Bool = false) {
        self.weight = weight
        self.eps = eps
        self.roundBeforeWeight = roundBeforeWeight
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let inputDType = hiddenStates.dtype
        let x = hiddenStates.asType(.float32)
        let variance = mean(square(x), axis: -1, keepDims: true)
        let normed = x * rsqrt(variance + eps)
        if roundBeforeWeight {
            return normed.asType(inputDType) * weight
        }
        let result = weight.asType(.float32) * normed
        return result.asType(inputDType)
    }
}

/// Matches `Qwen3TextRotaryEmbedding` in `mflux/models/flux2/model/flux2_text_encoder/qwen3_text_rotary_embedding.py`
/// and `_TextRotaryEmbedding` (3D multimodal mRoPE) in `src/server/qds/qwen21/conditioner.py`.
final class Qwen3TextRotaryEmbedding {
    let dim: Int
    let base: Float
    let scalingFactor: Float
    let outputFloat32: Bool
    let mropeSection: [Int]
    let invFreq: MLXArray

    init(
        dim: Int,
        base: Float = 5_000_000.0,
        scalingFactor: Float = 1.0,
        outputFloat32: Bool = false,
        mropeSection: [Int] = [24, 20, 20]
    ) {
        self.dim = dim
        self.base = base
        self.scalingFactor = scalingFactor
        self.outputFloat32 = outputFloat32
        self.mropeSection = mropeSection
        self.invFreq = ropeInverseFrequencies(base: Double(base), dim: dim)
    }

    func callAsFunction(_ x: MLXArray, positionIds: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        let emb: MLXArray
        if positionIds.ndim == 3 {
            // 3D multimodal mRoPE: positionIds has shape [3, B, L]
            let pos = positionIds.asType(.float32)  // [3, B, L]
            let freqs = pos.expandedDimensions(axis: -1) * invFreq.expandedDimensions(axes: [0, 1, 2])  // [3, B, L, dim/2]
            var mixed = freqs[0]  // [B, L, dim/2]
            let freqCount = invFreq.dim(0)
            let freqIdx = MLXArray(Int32(0) ..< Int32(freqCount))
            for axis in 1 ... 2 {
                let sectionEnd = Int32(mropeSection[axis] * 3)
                let axisMask = ((freqIdx % Int32(3)) .== Int32(axis)) .&& (freqIdx .< sectionEnd)
                mixed = which(axisMask.expandedDimensions(axes: [0, 1]), freqs[axis], mixed)
            }
            emb = concatenated([mixed, mixed], axis: -1)  // [B, L, dim]
        } else {
            let pos2D = positionIds.ndim == 1 ? positionIds.expandedDimensions(axis: 0) : positionIds
            let invFreq3D = invFreq.expandedDimensions(axes: [0, 1])  // [1, 1, dim/2]
            let pos3D = pos2D.asType(.float32).expandedDimensions(axis: -1)  // [B, L, 1]
            let freqs = pos3D * invFreq3D  // [B, L, dim/2]
            emb = concatenated([freqs, freqs], axis: -1)  // [B, L, dim]
        }
        let cosVal = scalingFactor == 1.0 ? cos(emb) : cos(emb) * scalingFactor
        let sinVal = scalingFactor == 1.0 ? sin(emb) : sin(emb) * scalingFactor
        if outputFloat32 {
            return (cosVal, sinVal)
        }
        return (cosVal.asType(x.dtype), sinVal.asType(x.dtype))
    }
}

/// Bias-free linear projection supporting dense bf16, FP8, and MLX affine quantized storage.
final class Qwen3Linear {
    private enum Storage {
        case dense(MLXArray)    // [outFeatures, inFeatures], bf16
        case fp8(Fp8Linear)
        case quantized(QuantizedLinear)
    }

    private let storage: Storage

    init(weight: MLXArray) {
        self.storage = .dense(weight)
    }

    init(quantized: QuantizedLinear) {
        self.storage = .quantized(quantized)
    }

    init(store: WeightStore, prefix: String, inFeatures: Int, outFeatures: Int, useFP8: Bool) throws {
        if useFP8 {
            self.storage = .fp8(
                try Fp8Linear(
                    store: store,
                    prefix: prefix,
                    inFeatures: inFeatures,
                    outFeatures: outFeatures,
                    bias: false
                )
            )
        } else {
            let weight = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures]).asType(.bfloat16)
            self.storage = .dense(weight)
        }
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        self.storage = .quantized(
            try quantizedStore.takeLinear(prefix, inFeatures: inFeatures, outFeatures: outFeatures, hasBias: false)
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight):
            return matmul(x, weight.transposed())
        case .fp8(let fp8):
            return fp8(x)
        case .quantized(let q):
            return q(x)
        }
    }
}

/// Matches `Qwen3VLAttention` in `mflux/models/common_models/qwen3_vl/qwen3_vl_attention.py`.
final class Qwen3Attention {
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let numKeyValueGroups: Int
    let scaling: Float

    let qProj: Qwen3Linear
    let kProj: Qwen3Linear
    let vProj: Qwen3Linear
    let oProj: Qwen3Linear
    let qNorm: Qwen3RMSNorm
    let kNorm: Qwen3RMSNorm

    init(store: WeightStore, prefix: String, config: Qwen3TextConfig) throws {
        self.numAttentionHeads = config.numAttentionHeads
        self.numKeyValueHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.numKeyValueGroups = config.numAttentionHeads / config.numKeyValueHeads
        self.scaling = 1.0 / Float(config.headDim).squareRoot()

        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim

        self.qProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).q_proj",
            inFeatures: config.hiddenSize, outFeatures: qDim, useFP8: config.useFP8Linear
        )
        self.kProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).k_proj",
            inFeatures: config.hiddenSize, outFeatures: kvDim, useFP8: config.useFP8Linear
        )
        self.vProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).v_proj",
            inFeatures: config.hiddenSize, outFeatures: kvDim, useFP8: config.useFP8Linear
        )
        self.oProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).o_proj",
            inFeatures: qDim, outFeatures: config.hiddenSize, useFP8: config.useFP8Linear
        )
        self.qNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).q_norm.weight", shape: [config.headDim]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
        self.kNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).k_norm.weight", shape: [config.headDim]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3TextConfig) throws {
        self.numAttentionHeads = config.numAttentionHeads
        self.numKeyValueHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.numKeyValueGroups = config.numAttentionHeads / config.numKeyValueHeads
        self.scaling = 1.0 / Float(config.headDim).squareRoot()

        let qDim = config.numAttentionHeads * config.headDim
        let kvDim = config.numKeyValueHeads * config.headDim

        self.qProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).q_proj",
            inFeatures: config.hiddenSize, outFeatures: qDim
        )
        self.kProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).k_proj",
            inFeatures: config.hiddenSize, outFeatures: kvDim
        )
        self.vProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).v_proj",
            inFeatures: config.hiddenSize, outFeatures: kvDim
        )
        self.oProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).o_proj",
            inFeatures: qDim, outFeatures: config.hiddenSize
        )
        self.qNorm = Qwen3RMSNorm(
            weight: try quantizedStore.takeDense("\(prefix).q_norm.weight", shape: [config.headDim]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
        self.kNorm = Qwen3RMSNorm(
            weight: try quantizedStore.takeDense("\(prefix).k_norm.weight", shape: [config.headDim]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        attentionMask: MLXArray?,
        positionEmbeddings: (cos: MLXArray, sin: MLXArray)
    ) -> MLXArray {
        let bsz = hiddenStates.dim(0)
        let qLen = hiddenStates.dim(1)

        var queryStates = qProj(hiddenStates).reshaped(bsz, qLen, numAttentionHeads, headDim)
        var keyStates = kProj(hiddenStates).reshaped(bsz, qLen, numKeyValueHeads, headDim)
        var valueStates = vProj(hiddenStates).reshaped(bsz, qLen, numKeyValueHeads, headDim)

        queryStates = qNorm(queryStates)
        keyStates = kNorm(keyStates)

        queryStates = queryStates.transposed(0, 2, 1, 3)
        keyStates = keyStates.transposed(0, 2, 1, 3)
        valueStates = valueStates.transposed(0, 2, 1, 3)

        (queryStates, keyStates) = Self.applyRotaryPosEmb(
            q: queryStates,
            k: keyStates,
            cos: positionEmbeddings.cos,
            sin: positionEmbeddings.sin
        )

        if numKeyValueHeads != numAttentionHeads {
            keyStates = Self.repeatKV(keyStates, repeats: numKeyValueGroups)
            valueStates = Self.repeatKV(valueStates, repeats: numKeyValueGroups)
        }

        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode
        if let attentionMask {
            let kvLen = keyStates.dim(2)
            maskMode = .array(attentionMask[0..., 0..., 0..., 0 ..< kvLen])
        } else {
            maskMode = .none
        }

        let attnOutputF32 = MLXFast.scaledDotProductAttention(
            queries: queryStates.asType(.float32),
            keys: keyStates.asType(.float32),
            values: valueStates.asType(.float32),
            scale: scaling,
            mask: maskMode
        )

        let attnOutput = attnOutputF32
            .asType(queryStates.dtype)
            .transposed(0, 2, 1, 3)
            .reshaped(bsz, qLen, numAttentionHeads * headDim)

        return oProj(attnOutput)
    }

    private static func repeatKV(_ x: MLXArray, repeats: Int) -> MLXArray {
        let b = x.dim(0)
        let kvHeads = x.dim(1)
        let seqLen = x.dim(2)
        let headDim = x.dim(3)
        let expanded = x.expandedDimensions(axis: 2)
        let tiled = broadcast(expanded, to: [b, kvHeads, repeats, seqLen, headDim])
        return tiled.reshaped(b, kvHeads * repeats, seqLen, headDim)
    }

    private static func applyRotaryPosEmb(
        q: MLXArray,
        k: MLXArray,
        cos: MLXArray,
        sin: MLXArray
    ) -> (MLXArray, MLXArray) {
        let cosExpanded = cos.expandedDimensions(axis: 1)
        let sinExpanded = sin.expandedDimensions(axis: 1)
        let qEmbed = (q * cosExpanded) + (rotateHalf(q) * sinExpanded)
        let kEmbed = (k * cosExpanded) + (rotateHalf(k) * sinExpanded)
        return (qEmbed, kEmbed)
    }

    private static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        let x1 = x[.ellipsis, 0 ..< half]
        let x2 = x[.ellipsis, half...]
        return concatenated([-x2, x1], axis: -1)
    }
}

/// Matches `Qwen3VLMLP` in `mflux/models/common_models/qwen3_vl/qwen3_vl_mlp.py`.
final class Qwen3MLP {
    let gateProj: Qwen3Linear
    let upProj: Qwen3Linear
    let downProj: Qwen3Linear

    init(store: WeightStore, prefix: String, config: Qwen3TextConfig) throws {
        self.gateProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).gate_proj",
            inFeatures: config.hiddenSize, outFeatures: config.intermediateSize, useFP8: config.useFP8Linear
        )
        self.upProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).up_proj",
            inFeatures: config.hiddenSize, outFeatures: config.intermediateSize, useFP8: config.useFP8Linear
        )
        self.downProj = try Qwen3Linear(
            store: store, prefix: "\(prefix).down_proj",
            inFeatures: config.intermediateSize, outFeatures: config.hiddenSize, useFP8: config.useFP8Linear
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3TextConfig) throws {
        self.gateProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).gate_proj",
            inFeatures: config.hiddenSize, outFeatures: config.intermediateSize
        )
        self.upProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).up_proj",
            inFeatures: config.hiddenSize, outFeatures: config.intermediateSize
        )
        self.downProj = try Qwen3Linear(
            quantizedStore: quantizedStore, prefix: "\(prefix).down_proj",
            inFeatures: config.intermediateSize, outFeatures: config.hiddenSize
        )
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let gateOutput = silu(gateProj(hiddenStates))
        let upOutput = upProj(hiddenStates)
        return downProj(gateOutput * upOutput)
    }
}

/// Matches `Qwen3VLDecoderLayer` in `mflux/models/common_models/qwen3_vl/qwen3_vl_decoder_layer.py`.
final class Qwen3DecoderLayer {
    let inputLayerNorm: Qwen3RMSNorm
    let selfAttn: Qwen3Attention
    let postAttentionLayerNorm: Qwen3RMSNorm
    let mlp: Qwen3MLP

    init(store: WeightStore, prefix: String, config: Qwen3TextConfig) throws {
        self.inputLayerNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).input_layernorm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
        self.selfAttn = try Qwen3Attention(store: store, prefix: "\(prefix).self_attn", config: config)
        self.postAttentionLayerNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).post_attention_layernorm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
        self.mlp = try Qwen3MLP(store: store, prefix: "\(prefix).mlp", config: config)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3TextConfig) throws {
        self.inputLayerNorm = Qwen3RMSNorm(
            weight: try quantizedStore.takeDense("\(prefix).input_layernorm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
        self.selfAttn = try Qwen3Attention(quantizedStore: quantizedStore, prefix: "\(prefix).self_attn", config: config)
        self.postAttentionLayerNorm = Qwen3RMSNorm(
            weight: try quantizedStore.takeDense("\(prefix).post_attention_layernorm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.rmsNormEps,
            roundBeforeWeight: config.roundNormBeforeWeight
        )
        self.mlp = try Qwen3MLP(quantizedStore: quantizedStore, prefix: "\(prefix).mlp", config: config)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        attentionMask: MLXArray?,
        positionEmbeddings: (cos: MLXArray, sin: MLXArray)
    ) -> MLXArray {
        var residual = hiddenStates
        var h = inputLayerNorm(hiddenStates)
        let attnOutput = selfAttn(h, attentionMask: attentionMask, positionEmbeddings: positionEmbeddings)
        h = residual + attnOutput

        residual = h
        h = postAttentionLayerNorm(h)
        h = mlp(h)
        return residual + h
    }
}
