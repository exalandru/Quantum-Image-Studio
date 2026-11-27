import Foundation
import MLX
import MLXNN

// MARK: - Linear (dense bf16/fp32 or MLX affine 8-bit group 64)

/// Linear layer supporting dense (bf16/fp32) and MLX affine quantized (8-bit, group 64) storage.
final class H3Linear {
    private enum Storage {
        case dense(weight: MLXArray, bias: MLXArray?)
        case quantized(
            wq: MLXArray,
            scales: MLXArray,
            qBiases: MLXArray?,
            linearBias: MLXArray?,
            groupSize: Int,
            bits: Int
        )
    }

    private let storage: Storage
    let dtype: DType

    init(weight: MLXArray, bias: MLXArray? = nil) {
        self.storage = .dense(weight: weight, bias: bias)
        self.dtype = weight.dtype
    }

    init(
        wq: MLXArray,
        scales: MLXArray,
        qBiases: MLXArray?,
        linearBias: MLXArray? = nil,
        groupSize: Int = 64,
        bits: Int = 8,
        dtype: DType = .bfloat16
    ) {
        self.storage = .quantized(
            wq: wq,
            scales: scales,
            qBiases: qBiases,
            linearBias: linearBias,
            groupSize: groupSize,
            bits: bits
        )
        self.dtype = dtype
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight, let bias):
            let out = matmul(x, weight.transposed())
            if let bias {
                return out + bias
            }
            return out
        case .quantized(let wq, let scales, let qBiases, let linearBias, let groupSize, let bits):
            let out = quantizedMM(
                x,
                wq,
                scales: scales,
                biases: qBiases,
                transpose: true,
                groupSize: groupSize,
                bits: bits,
                mode: .affine
            )
            if let linearBias {
                return out + linearBias
            }
            return out
        }
    }
}

// MARK: - RMSNorm

/// Matches PyTorch `nn.RMSNorm(dim, eps=eps)` via `MLXFast.rmsNorm`.
final class H3RMSNorm {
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

// MARK: - 3-axis Rotary Position Embedding

/// Matches `MiniMaxH3ImageRotaryPosEmbed` and `_apply_rotary_emb` in `transformer_minimax_h3_image.py`.
final class H3ImageRotaryPosEmbed {
    let ropeFreqDim: Int
    let invFreq: MLXArray  // [ropeFreqDim], float32

    init(ropeFreqDim: Int = 16, ropeTheta: Float = 10_000.0) {
        self.ropeFreqDim = ropeFreqDim
        let exponents = (0 ..< ropeFreqDim).map { Float(2 * $0) / Float(2 * ropeFreqDim) }
        let inv = exponents.map { Float(1.0) / powf(ropeTheta, $0) }
        self.invFreq = MLXArray(inv)
    }

    /// `positionIds`: `[seqLen, 3]` -> `(cos, sin)` each `[seqLen, 2 * 3 * ropeFreqDim]`, float32.
    func callAsFunction(_ positionIds: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        let pos = positionIds.asType(.float32)  // [L, 3]
        let freqs = pos.expandedDimensions(axis: -1) * invFreq.reshaped(1, 1, ropeFreqDim)  // [L, 3, F]
        let ft = freqs[0..., 0, 0...]
        let fh = freqs[0..., 1, 0...]
        let fw = freqs[0..., 2, 0...]
        let cat3 = concatenated([ft, fh, fw], axis: -1)  // [L, 3*F]
        let doubled = concatenated([cat3, cat3], axis: -1)  // [L, 6*F]
        return (cos(doubled), sin(doubled))
    }

    /// Rotates the leading `rotaryDim` channels of `x` (`[B, L, H, D]`) and passes the rest through.
    static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let rotaryDim = cos.dim(-1)
        let xRot = x[.ellipsis, 0 ..< rotaryDim]
        let xPass = x[.ellipsis, rotaryDim...]

        let cosCast = cos.asType(x.dtype).expandedDimensions(axes: [0, 2])  // [1, L, 1, rotaryDim]
        let sinCast = sin.asType(x.dtype).expandedDimensions(axes: [0, 2])  // [1, L, 1, rotaryDim]

        let half = rotaryDim / 2
        let x1 = xRot[.ellipsis, 0 ..< half]
        let x2 = xRot[.ellipsis, half...]
        let rotated = concatenated([-x2, x1], axis: -1)
        let applied = xRot * cosCast + rotated * sinCast
        return concatenated([applied, xPass], axis: -1)
    }
}

// MARK: - Timesteps + TimestepEmbedding (float32)

/// Matches `diffusers.models.embeddings.Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)`
/// followed by `TimestepEmbedding(in_channels=256, time_embed_dim=5376, out_dim=2688)`.
final class H3TimestepEmbedder {
    let freqDim: Int
    let freqs: MLXArray  // [freqDim / 2], float32
    let linear1: H3Linear  // F32
    let linear2: H3Linear  // F32

    init(freqDim: Int, linear1: H3Linear, linear2: H3Linear) {
        self.freqDim = freqDim
        let halfDim = freqDim / 2
        let logMax = log(Double(10_000.0))
        let f = (0 ..< halfDim).map { i in
            Float(exp(-logMax * Double(i) / Double(halfDim)))
        }
        self.freqs = MLXArray(f)
        self.linear1 = linear1
        self.linear2 = linear2
    }

    /// `timesteps`: `[numTimesteps]` float32 -> `[numTimesteps, timeEmbedDim]` float32.
    func callAsFunction(_ timesteps: MLXArray) -> MLXArray {
        let t = timesteps.asType(.float32).reshaped(-1, 1)  // [N, 1]
        let args = t * freqs.reshaped(1, freqDim / 2)  // [N, halfDim]
        // flip_sin_to_cos = True => [cos, sin]
        let emb = concatenated([cos(args), sin(args)], axis: -1)
        let h = silu(linear1(emb))
        return linear2(h)
    }
}

// MARK: - AdaLN Modulation & Final Norm

/// Matches `MiniMaxH3ImageAdaLayerNormModulation`.
final class H3AdaLNModulation {
    let hiddenSize: Int
    let linear: H3Linear

    init(hiddenSize: Int, linear: H3Linear) {
        self.hiddenSize = hiddenSize
        self.linear = linear
    }

    /// `temb`: `[numTimesteps, timeEmbedDim]` float32 -> 6 tensors of `[numTimesteps * 3, hiddenSize]`.
    func callAsFunction(_ temb: MLXArray) -> (
        shiftMSA: MLXArray, scaleMSA: MLXArray, gateMSA: MLXArray,
        shiftMLP: MLXArray, scaleMLP: MLXArray, gateMLP: MLXArray
    ) {
        // Activate in float32 (temb's precision), then cast to the projection's dtype (bf16).
        let act = silu(temb).asType(linear.dtype)
        let projected = linear(act).reshaped(-1, 6 * hiddenSize)
        let parts = split(projected, parts: 6, axis: -1)
        return (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5])
    }
}

/// Matches `MiniMaxH3ImageAdaLayerNormOut`.
final class H3AdaLNOut {
    let norm: H3RMSNorm
    let linear: H3Linear

    init(norm: H3RMSNorm, linear: H3Linear) {
        self.norm = norm
        self.linear = linear
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        temb: MLXArray,
        timestepIndices: MLXArray
    ) -> MLXArray {
        let act = silu(temb).asType(linear.dtype)
        let projected = linear(act)
        let parts = split(projected, parts: 2, axis: -1)
        let shift = parts[0]
        let scale = parts[1]
        let normed = norm(hiddenStates)
        let one = MLXArray(Float(1.0), dtype: normed.dtype)
        return normed * (one + scale[timestepIndices]) + shift[timestepIndices]
    }
}

// MARK: - Attention & SwiGLU FeedForward

/// Matches `MiniMaxH3ImageAttention` + `MiniMaxH3ImageAttnProcessor`.
final class H3ImageAttention {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    let toQ: H3Linear
    let toK: H3Linear
    let toV: H3Linear
    let normQ: H3RMSNorm
    let normK: H3RMSNorm
    let toOut: H3Linear

    init(
        numHeads: Int,
        headDim: Int,
        toQ: H3Linear,
        toK: H3Linear,
        toV: H3Linear,
        normQ: H3RMSNorm,
        normK: H3RMSNorm,
        toOut: H3Linear
    ) {
        self.numHeads = numHeads
        self.headDim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        self.toQ = toQ
        self.toK = toK
        self.toV = toV
        self.normQ = normQ
        self.normK = normK
        self.toOut = toOut
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        rotaryEmb: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let b = hiddenStates.dim(0)
        let l = hiddenStates.dim(1)

        var q = normQ(toQ(hiddenStates).reshaped(b, l, numHeads, headDim))
        var k = normK(toK(hiddenStates).reshaped(b, l, numHeads, headDim))
        let v = toV(hiddenStates).reshaped(b, l, numHeads, headDim)

        if let rotaryEmb {
            q = H3ImageRotaryPosEmbed.apply(q, cos: rotaryEmb.cos, sin: rotaryEmb.sin)
            k = H3ImageRotaryPosEmbed.apply(k, cos: rotaryEmb.cos, sin: rotaryEmb.sin)
        }

        // SDPA expects [B, H, L, D]
        let qT = q.transposed(0, 2, 1, 3)
        let kT = k.transposed(0, 2, 1, 3)
        let vT = v.transposed(0, 2, 1, 3)

        let attn = MLXFast.scaledDotProductAttention(
            queries: qT,
            keys: kT,
            values: vT,
            scale: scale,
            mask: .none
        )

        let merged = attn.transposed(0, 2, 1, 3).reshaped(b, l, numHeads * headDim)
        return toOut(merged)
    }
}

/// Matches diffusers `FeedForward(hidden_size, inner_dim=ffn_dim, activation_fn="swiglu", bias=False)`:
/// `x1, gate = net.0.proj(x).chunk(2, dim=-1); return net.2(x1 * silu(gate))`.
final class H3SwiGLUFeedForward {
    let fc1: H3Linear  // [2 * ffnDim, hiddenSize]
    let fc2: H3Linear  // [hiddenSize, ffnDim]

    init(fc1: H3Linear, fc2: H3Linear) {
        self.fc1 = fc1
        self.fc2 = fc2
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let proj = fc1(x)
        let half = proj.dim(-1) / 2
        let x1 = proj[.ellipsis, 0 ..< half]
        let gate = proj[.ellipsis, half...]
        return fc2(x1 * silu(gate))
    }
}

// MARK: - Token Refiner & Transformer Blocks

/// Matches `MiniMaxH3ImageTokenRefinerBlock` (pre-norm self-attention + SwiGLU, no AdaLN, no RoPE).
final class H3TokenRefinerBlock {
    let norm1: H3RMSNorm
    let attn: H3ImageAttention
    let norm2: H3RMSNorm
    let ff: H3SwiGLUFeedForward

    init(norm1: H3RMSNorm, attn: H3ImageAttention, norm2: H3RMSNorm, ff: H3SwiGLUFeedForward) {
        self.norm1 = norm1
        self.attn = attn
        self.norm2 = norm2
        self.ff = ff
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = hiddenStates + attn(norm1(hiddenStates))
        h = h + ff(norm2(h))
        return h
    }
}

/// Matches `MiniMaxH3ImageTokenRefiner`.
final class H3TokenRefiner {
    let blocks: [H3TokenRefinerBlock]
    let finalNorm: H3RMSNorm

    init(blocks: [H3TokenRefinerBlock], finalNorm: H3RMSNorm) {
        self.blocks = blocks
        self.finalNorm = finalNorm
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        var h = hiddenStates
        for block in blocks {
            h = block(h)
        }
        return finalNorm(h)
    }
}

/// Matches `MiniMaxH3ImageTransformerBlock`.
final class H3TransformerBlock {
    let norm1: H3RMSNorm
    let attn: H3ImageAttention
    let norm2: H3RMSNorm
    let ff: H3SwiGLUFeedForward
    let adalnProj: H3AdaLNModulation

    init(
        norm1: H3RMSNorm,
        attn: H3ImageAttention,
        norm2: H3RMSNorm,
        ff: H3SwiGLUFeedForward,
        adalnProj: H3AdaLNModulation
    ) {
        self.norm1 = norm1
        self.attn = attn
        self.norm2 = norm2
        self.ff = ff
        self.adalnProj = adalnProj
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        temb: MLXArray,
        adalnIndices: MLXArray,
        rotaryEmb: (cos: MLXArray, sin: MLXArray)
    ) -> MLXArray {
        let (shiftMSA, scaleMSA, gateMSA, shiftMLP, scaleMLP, gateMLP) = adalnProj(temb)

        var h = hiddenStates
        let one = MLXArray(Float(1.0), dtype: h.dtype)
        let norm1Out = norm1(h)
        let mod1 = norm1Out * (one + scaleMSA[adalnIndices]) + shiftMSA[adalnIndices]
        let attnOut = attn(mod1, rotaryEmb: rotaryEmb)
        h = h + gateMSA[adalnIndices] * attnOut

        let norm2Out = norm2(h)
        let mod2 = norm2Out * (one + scaleMLP[adalnIndices]) + shiftMLP[adalnIndices]
        let ffOut = ff(mod2)
        h = h + gateMLP[adalnIndices] * ffOut
        return h
    }
}
