import Foundation
import MLX
import MLXNN

// MARK: - 4-Axis Host Float64 RoPE

/// 4-axis Rotary Position Embedding matching `mflux/models/flux3/model/flux3_transformer/flux3_pos_embed.py`.
///
/// Angles are computed on the host in `Double` (`1 / theta^(2k/dim)`) and `cos`/`sin` are rounded
/// once to `Float32`, matching `Core/RoPE.swift` and `tools/goldens/exact_rope.py`.
final class Flux3PosEmbed {
    let theta: Double
    let axesDim: [Int]
    private let omegas: [[Double]]

    init(theta: Double = 10_000.0, axesDim: [Int] = [32, 32, 32, 32]) {
        self.theta = theta
        self.axesDim = axesDim
        self.omegas = axesDim.map { dim in
            precondition(dim > 0 && dim % 2 == 0, "RoPE axis dim must be positive and even, got \(dim)")
            return stride(from: 0, to: dim, by: 2).map { k in
                1.0 / Foundation.pow(theta, Double(k) / Double(dim))
            }
        }
    }

    /// `ids`: `[L, 4]` -> `(cos, sin)` each `[L, sum(axesDim)/2]` in `float32`.
    func callAsFunction(_ ids: MLXArray) -> (cos: MLXArray, sin: MLXArray) {
        let idsF32 = ids.asType(.float32)
        eval(idsF32)
        let seqLen = idsF32.dim(0)
        let numAxes = idsF32.dim(1)
        precondition(numAxes == axesDim.count, "expected \(axesDim.count) RoPE axes, got \(numAxes)")

        let raw = idsF32.asArray(Float.self)
        let halfDim = axesDim.reduce(0, +) / 2
        var cosVals = [Float](repeating: 0, count: seqLen * halfDim)
        var sinVals = [Float](repeating: 0, count: seqLen * halfDim)

        for token in 0 ..< seqLen {
            var outIdx = token * halfDim
            let rowBase = token * numAxes
            for axis in 0 ..< numAxes {
                let p = Double(raw[rowBase + axis])
                for omega in omegas[axis] {
                    let angle = p * omega
                    cosVals[outIdx] = Float(Foundation.cos(angle))
                    sinVals[outIdx] = Float(Foundation.sin(angle))
                    outIdx += 1
                }
            }
        }

        return (
            MLXArray(cosVals).reshaped(seqLen, halfDim),
            MLXArray(sinVals).reshaped(seqLen, halfDim)
        )
    }

    /// Rotates adjacent `(x0, x1)` pairs of `x` (`[B, H, L, D]`, `float32`) using `(cos, sin)` (`[L, D/2]`).
    static func applyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let h = x.dim(1)
        let l = x.dim(2)
        let d = x.dim(3)
        let pairs = x.reshaped(b, h, l, d / 2, 2)
        let x0 = pairs[.ellipsis, 0]
        let x1 = pairs[.ellipsis, 1]
        let out = stacked([cos * x0 - sin * x1, sin * x0 + cos * x1], axis: -1)
        return out.reshaped(b, h, l, d)
    }
}

// MARK: - Timestep Embedder

/// Sinusoidal timestep embedding + 2-layer SiLU MLP matching `Flux3TimestepEmbedder`.
final class Flux3TimestepEmbedder {
    let inChannels: Int
    let linear1: QuantizedLinear
    let linear2: QuantizedLinear

    init(inChannels: Int = 256, linear1: QuantizedLinear, linear2: QuantizedLinear) {
        self.inChannels = inChannels
        self.linear1 = linear1
        self.linear2 = linear2
    }

    func callAsFunction(_ timestep: MLXArray) -> MLXArray {
        let emb = Self.timestepEmbedding(timestep, dim: inChannels)
        return linear2(silu(linear1(emb)))
    }

    static func timestepEmbedding(_ timestep: MLXArray, dim: Int, maxPeriod: Double = 10_000.0) -> MLXArray {
        // Reference carries timesteps in bfloat16 before sinusoidal embedding.
        let t = timestep.asType(.bfloat16) * Float(1000.0)
        let half = dim / 2
        let logMaxPeriod = Float(Foundation.log(maxPeriod))
        let freqs = exp(-logMaxPeriod * MLXArray(Int32(0) ..< Int32(half)).asType(.float32) / Float(half))
        let args = t.asType(.float32).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
        return concatenated([cos(args), sin(args)], axis: -1).asType(t.dtype)
    }
}

// MARK: - Modulation

/// AdaLN modulation producing `(shift, scale, gate)` each `[B, 1, dim]`, matching `Flux3Modulation`.
final class Flux3Modulation {
    let linear: QuantizedLinear

    init(linear: QuantizedLinear) {
        self.linear = linear
    }

    func callAsFunction(_ vec: MLXArray) -> (shift: MLXArray, scale: MLXArray, gate: MLXArray) {
        let mod = linear(silu(vec)).expandedDimensions(axis: 1)
        let parts = split(mod, parts: 3, axis: -1)
        return (parts[0], parts[1], parts[2])
    }
}

// MARK: - Attention & FeedForward & Block

/// Multi-head self-attention with fp32 QK-RMSNorm and 4-axis RoPE, matching `Flux3Attention`.
final class Flux3Attention {
    let heads: Int
    let dimHead: Int
    let scale: Float
    let toQ: QuantizedLinear
    let toK: QuantizedLinear
    let toV: QuantizedLinear
    let normQWeight: MLXArray
    let normKWeight: MLXArray
    let eps: Float
    let toOut: QuantizedLinear

    init(
        heads: Int,
        dimHead: Int,
        eps: Float = 1e-6,
        toQ: QuantizedLinear,
        toK: QuantizedLinear,
        toV: QuantizedLinear,
        normQWeight: MLXArray,
        normKWeight: MLXArray,
        toOut: QuantizedLinear
    ) {
        self.heads = heads
        self.dimHead = dimHead
        self.scale = 1.0 / Float(dimHead).squareRoot()
        self.eps = eps
        self.toQ = toQ
        self.toK = toK
        self.toV = toV
        self.normQWeight = normQWeight
        self.normKWeight = normKWeight
        self.toOut = toOut
    }

    func callAsFunction(_ x: MLXArray, rotaryEmb: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let q = toQ(x).reshaped(batch, length, heads, dimHead).transposed(0, 2, 1, 3)
        let k = toK(x).reshaped(batch, length, heads, dimHead).transposed(0, 2, 1, 3)
        let v = toV(x).reshaped(batch, length, heads, dimHead).transposed(0, 2, 1, 3)

        let qRot = Self.normRope(q, weight: normQWeight, eps: eps, cos: rotaryEmb.cos, sin: rotaryEmb.sin)
        let kRot = Self.normRope(k, weight: normKWeight, eps: eps, cos: rotaryEmb.cos, sin: rotaryEmb.sin)

        let attended = MLXFast.scaledDotProductAttention(
            queries: qRot,
            keys: kRot,
            values: v,
            scale: scale,
            mask: .none
        )
        let merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, heads * dimHead)
        return toOut(merged)
    }

    private static func normRope(
        _ x: MLXArray,
        weight: MLXArray,
        eps: Float,
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let x32 = MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps)
        return Flux3PosEmbed.applyRope(x32, cos: cos, sin: sin).asType(x.dtype)
    }
}

/// SwiGLU feed-forward matching `Flux3FeedForward`.
final class Flux3FeedForward {
    let linearIn: QuantizedLinear
    let linearOut: QuantizedLinear

    init(linearIn: QuantizedLinear, linearOut: QuantizedLinear) {
        self.linearIn = linearIn
        self.linearOut = linearOut
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = split(linearIn(x), parts: 2, axis: -1)
        return linearOut(silu(parts[0]) * parts[1])
    }
}

/// Parallel attention + SwiGLU block matching `Flux3Block`.
final class Flux3Block {
    let eps: Float
    let attn: Flux3Attention
    let ff: Flux3FeedForward

    init(eps: Float = 1e-6, attn: Flux3Attention, ff: Flux3FeedForward) {
        self.eps = eps
        self.attn = attn
        self.ff = ff
    }

    func callAsFunction(
        _ x: MLXArray,
        rotaryEmb: (cos: MLXArray, sin: MLXArray),
        mod: (shift: MLXArray, scale: MLXArray, gate: MLXArray)
    ) -> MLXArray {
        let normed = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps)
        let xMod = (Float(1.0) + mod.scale) * normed + mod.shift
        return x + mod.gate * (attn(xMod, rotaryEmb: rotaryEmb) + ff(xMod))
    }
}

// MARK: - Final AdaLayerNormContinuous

/// Matches `mflux/models/flux/model/flux_transformer/ada_layer_norm_continuous.py` (`bias=False`).
final class Flux3AdaLayerNormContinuous {
    let linear: QuantizedLinear
    let eps: Float

    init(linear: QuantizedLinear, eps: Float = 1e-6) {
        self.linear = linear
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray, conditioning: MLXArray) -> MLXArray {
        let emb = linear(silu(conditioning).asType(.bfloat16))
        let parts = split(emb, parts: 2, axis: -1)
        let scale = parts[0].expandedDimensions(axis: 1)
        let shift = parts[1].expandedDimensions(axis: 1)
        let normed = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps)
        return normed * (Float(1.0) + scale) + shift
    }
}
