import Foundation
import MLX
import MLXNN

// MARK: - Building blocks (direct port of mflux qwen3_vl + qwen3_text_rotary_embedding)

/// Matches `Qwen3VLRMSNorm` in `mflux/models/common_models/qwen3_vl/qwen3_vl_rms_norm.py`.
/// Computes variance and scaling in float32, then casts back to the input dtype.
final class Qwen3RMSNorm {
    let weight: MLXArray
    let eps: Float

    init(weight: MLXArray, eps: Float = 1e-6) {
        self.weight = weight
        self.eps = eps
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let inputDType = hiddenStates.dtype
        let x = hiddenStates.asType(.float32)
        let variance = mean(square(x), axis: -1, keepDims: true)
        let normed = x * rsqrt(variance + eps)
        let result = weight.asType(.float32) * normed
        return result.asType(inputDType)
    }
}

/// Matches `Qwen3TextRotaryEmbedding` in `mflux/models/flux2/model/flux2_text_encoder/qwen3_text_rotary_embedding.py`.
final class Qwen3TextRotaryEmbedding {
    let dim: Int
    let base: Float
    let scalingFactor: Float
    let invFreq: MLXArray

    init(dim: Int, base: Float = 5_000_000.0, scalingFactor: Float = 1.0) {
        self.dim = dim
        self.base = base
        self.scalingFactor = scalingFactor
        let exponent = MLXArray(stride(from: 0, to: dim, by: 2).map { Float($0) / Float(dim) })
        self.invFreq = Float(1.0) / pow(MLXArray(base, dtype: .float32), exponent)
    }

    func callAsFunction(_ x: MLXArray, positionIds: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        let pos2D = positionIds.ndim == 1 ? positionIds.expandedDimensions(axis: 0) : positionIds
        let invFreq3D = invFreq.expandedDimensions(axes: [0, 1])  // [1, 1, dim/2]
        let pos3D = pos2D.asType(.float32).expandedDimensions(axis: -1)  // [B, L, 1]
        let freqs = pos3D * invFreq3D  // [B, L, dim/2]
        let emb = concatenated([freqs, freqs], axis: -1)  // [B, L, dim]
        let cosVal = cos(emb) * scalingFactor
        let sinVal = sin(emb) * scalingFactor
        return (cosVal.asType(x.dtype), sinVal.asType(x.dtype))
    }
}

/// Bias-free linear projection matching `mlx.nn.Linear(in, out, bias=False)`.
final class Qwen3Linear {
    let weight: MLXArray  // [outFeatures, inFeatures]

    init(weight: MLXArray) {
        self.weight = weight
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        matmul(x, weight.transposed())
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

        self.qProj = Qwen3Linear(
            weight: try store.take("\(prefix).q_proj.weight", shape: [qDim, config.hiddenSize]).asType(.bfloat16)
        )
        self.kProj = Qwen3Linear(
            weight: try store.take("\(prefix).k_proj.weight", shape: [kvDim, config.hiddenSize]).asType(.bfloat16)
        )
        self.vProj = Qwen3Linear(
            weight: try store.take("\(prefix).v_proj.weight", shape: [kvDim, config.hiddenSize]).asType(.bfloat16)
        )
        self.oProj = Qwen3Linear(
            weight: try store.take("\(prefix).o_proj.weight", shape: [config.hiddenSize, qDim]).asType(.bfloat16)
        )
        self.qNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).q_norm.weight", shape: [config.headDim]).asType(.bfloat16),
            eps: config.rmsNormEps
        )
        self.kNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).k_norm.weight", shape: [config.headDim]).asType(.bfloat16),
            eps: config.rmsNormEps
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
        self.gateProj = Qwen3Linear(
            weight: try store.take("\(prefix).gate_proj.weight", shape: [config.intermediateSize, config.hiddenSize]).asType(.bfloat16)
        )
        self.upProj = Qwen3Linear(
            weight: try store.take("\(prefix).up_proj.weight", shape: [config.intermediateSize, config.hiddenSize]).asType(.bfloat16)
        )
        self.downProj = Qwen3Linear(
            weight: try store.take("\(prefix).down_proj.weight", shape: [config.hiddenSize, config.intermediateSize]).asType(.bfloat16)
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
            eps: config.rmsNormEps
        )
        self.selfAttn = try Qwen3Attention(store: store, prefix: "\(prefix).self_attn", config: config)
        self.postAttentionLayerNorm = Qwen3RMSNorm(
            weight: try store.take("\(prefix).post_attention_layernorm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.rmsNormEps
        )
        self.mlp = try Qwen3MLP(store: store, prefix: "\(prefix).mlp", config: config)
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
