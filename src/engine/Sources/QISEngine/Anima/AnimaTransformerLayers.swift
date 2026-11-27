import Foundation
import MLX
import MLXNN

/// Sinusoidal timestep features matching `Timesteps(flip_sin_to_cos=True, shift=0.0)` in
/// `src/server/qds/anima/transformer.py`.
func cosmosTimestepEmbedding(_ timesteps: MLXArray, dim: Int, maxPeriod: Double = 10_000.0) -> MLXArray {
    let half = dim / 2
    let exponent = MLXArray(-Float(Foundation.log(maxPeriod)))
        * MLXArray(Int32(0) ..< Int32(half)).asType(.float32)
        / Float(half)
    let freqs = timesteps.asType(.float32).expandedDimensions(axis: 1) * exp(exponent).expandedDimensions(axis: 0)
    return concatenated([cos(freqs), sin(freqs)], axis: -1)
}

/// Half-split RoPE rotation pairing element `i` with `i + D/2`, matching Cosmos / `qds/anima/transformer.py`.
func cosmosApplyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let xReal = x[.ellipsis, 0 ..< half]
    let xImag = x[.ellipsis, half...]
    let xRotated = concatenated([-xImag, xReal], axis: -1)
    return x * cos + xRotated * sin
}

private func cosmosLayerNorm(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
    MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps)
}

// MARK: - Patch Embedding

final class CosmosPatchEmbed {
    let patchSize: (t: Int, h: Int, w: Int)
    let proj: QuantizedLinear

    init(
        store: QuantizedWeightStore,
        prefix: String,
        inChannels: Int,
        outChannels: Int,
        patchSize: (t: Int, h: Int, w: Int)
    ) throws {
        self.patchSize = patchSize
        let patchIn = inChannels * patchSize.t * patchSize.h * patchSize.w
        self.proj = try store.takeLinear("\(prefix).proj", inFeatures: patchIn, outFeatures: outChannels)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let b = hiddenStates.dim(0)
        let c = hiddenStates.dim(1)
        let t = hiddenStates.dim(2)
        let h = hiddenStates.dim(3)
        let w = hiddenStates.dim(4)
        let (pt, ph, pw) = patchSize
        var x = hiddenStates.reshaped(b, c, t / pt, pt, h / ph, ph, w / pw, pw)
        x = x.transposed(0, 2, 4, 6, 1, 3, 5, 7)
        x = x.reshaped(b, t / pt, h / ph, w / pw, c * pt * ph * pw)
        return proj(x)
    }
}

// MARK: - Timestep Embedding

final class CosmosTimestepEmbedding {
    let linear1: QuantizedLinear
    let linear2: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        self.linear1 = try store.takeLinear("\(prefix).linear_1", inFeatures: inFeatures, outFeatures: outFeatures)
        self.linear2 = try store.takeLinear("\(prefix).linear_2", inFeatures: outFeatures, outFeatures: 3 * outFeatures)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(silu(linear1(x)))
    }
}

final class CosmosEmbedding {
    let embeddingDim: Int
    let tEmbedder: CosmosTimestepEmbedding
    let normWeight: MLXArray

    init(store: QuantizedWeightStore, prefix: String, embeddingDim: Int, conditionDim: Int) throws {
        self.embeddingDim = embeddingDim
        self.tEmbedder = try CosmosTimestepEmbedding(
            store: store,
            prefix: "\(prefix).t_embedder",
            inFeatures: embeddingDim,
            outFeatures: conditionDim
        )
        self.normWeight = try store.takeDense("\(prefix).norm.weight", shape: [embeddingDim]).asType(.bfloat16)
    }

    func callAsFunction(_ timestep: MLXArray, dtype: DType) -> (temb: MLXArray, embeddedTimestep: MLXArray) {
        let proj = cosmosTimestepEmbedding(timestep, dim: embeddingDim).asType(dtype)
        let temb = tEmbedder(proj)
        let embedded = MLXFast.rmsNorm(proj, weight: normWeight, eps: 1e-6)
        return (temb, embedded)
    }
}

// MARK: - AdaLayerNorm

final class CosmosAdaLayerNormZero {
    let inFeatures: Int
    let linear1: QuantizedLinear
    let linear2: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, inFeatures: Int, hiddenFeatures: Int) throws {
        self.inFeatures = inFeatures
        self.linear1 = try store.takeLinear("\(prefix).linear_1", inFeatures: inFeatures, outFeatures: hiddenFeatures)
        self.linear2 = try store.takeLinear("\(prefix).linear_2", inFeatures: hiddenFeatures, outFeatures: 3 * inFeatures)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        embeddedTimestep: MLXArray,
        temb: MLXArray?
    ) -> (normed: MLXArray, gate: MLXArray) {
        var emb = linear2(linear1(silu(embeddedTimestep)))
        if let temb {
            emb = emb + temb
        }
        let parts = emb.split(parts: 3, axis: -1)
        var shift = parts[0]
        var scale = parts[1]
        var gate = parts[2]
        if emb.ndim == 2 {
            shift = shift.expandedDimensions(axis: 1)
            scale = scale.expandedDimensions(axis: 1)
            gate = gate.expandedDimensions(axis: 1)
        }
        let normed = cosmosLayerNorm(hiddenStates) * (Float(1.0) + scale) + shift
        return (normed, gate)
    }
}

final class CosmosAdaLayerNorm {
    let inFeatures: Int
    let linear1: QuantizedLinear
    let linear2: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, inFeatures: Int, hiddenFeatures: Int) throws {
        self.inFeatures = inFeatures
        self.linear1 = try store.takeLinear("\(prefix).linear_1", inFeatures: inFeatures, outFeatures: hiddenFeatures)
        self.linear2 = try store.takeLinear("\(prefix).linear_2", inFeatures: hiddenFeatures, outFeatures: 2 * inFeatures)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        embeddedTimestep: MLXArray,
        temb: MLXArray?
    ) -> MLXArray {
        var emb = linear2(linear1(silu(embeddedTimestep)))
        if let temb {
            emb = emb + temb[.ellipsis, 0 ..< (2 * inFeatures)]
        }
        let parts = emb.split(parts: 2, axis: -1)
        var shift = parts[0]
        var scale = parts[1]
        if emb.ndim == 2 {
            shift = shift.expandedDimensions(axis: 1)
            scale = scale.expandedDimensions(axis: 1)
        }
        return cosmosLayerNorm(hiddenStates) * (Float(1.0) + scale) + shift
    }
}

// MARK: - Attention & FeedForward

final class CosmosAttention {
    let heads: Int
    let dimHead: Int
    let scale: Float

    let toQ: QuantizedLinear
    let toK: QuantizedLinear
    let toV: QuantizedLinear
    let normQWeight: MLXArray
    let normKWeight: MLXArray
    let toOut: QuantizedLinear

    init(
        store: QuantizedWeightStore,
        prefix: String,
        queryDim: Int,
        crossAttentionDim: Int?,
        heads: Int,
        dimHead: Int
    ) throws {
        self.heads = heads
        self.dimHead = dimHead
        self.scale = 1.0 / Float(dimHead).squareRoot()
        let inner = heads * dimHead
        let kvDim = crossAttentionDim ?? queryDim

        self.toQ = try store.takeLinear("\(prefix).to_q", inFeatures: queryDim, outFeatures: inner)
        self.toK = try store.takeLinear("\(prefix).to_k", inFeatures: kvDim, outFeatures: inner)
        self.toV = try store.takeLinear("\(prefix).to_v", inFeatures: kvDim, outFeatures: inner)
        self.normQWeight = try store.takeDense("\(prefix).norm_q.weight", shape: [dimHead]).asType(.bfloat16)
        self.normKWeight = try store.takeDense("\(prefix).norm_k.weight", shape: [dimHead]).asType(.bfloat16)
        self.toOut = try store.takeLinear("\(prefix).to_out.0", inFeatures: inner, outFeatures: queryDim)
    }

    private func splitHeads(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        return x.reshaped(b, s, heads, dimHead).transposed(0, 2, 1, 3)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray? = nil,
        rotaryEmb: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let context = encoderHiddenStates ?? hiddenStates
        var q = MLXFast.rmsNorm(splitHeads(toQ(hiddenStates)), weight: normQWeight, eps: 1e-6)
        var k = MLXFast.rmsNorm(splitHeads(toK(context)), weight: normKWeight, eps: 1e-6)
        let v = splitHeads(toV(context))

        if let rotaryEmb {
            q = cosmosApplyRope(q, cos: rotaryEmb.cos, sin: rotaryEmb.sin)
            k = cosmosApplyRope(k, cos: rotaryEmb.cos, sin: rotaryEmb.sin)
        }

        let out = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: .none
        )
        let b = out.dim(0)
        let s = out.dim(2)
        let merged = out.transposed(0, 2, 1, 3).reshaped(b, s, heads * dimHead)
        return toOut(merged)
    }
}

final class CosmosFeedForward {
    let projIn: QuantizedLinear
    let projOut: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, dim: Int, mult: Float) throws {
        let inner = Int(Float(dim) * mult)
        self.projIn = try store.takeLinear("\(prefix).net.0.proj", inFeatures: dim, outFeatures: inner)
        self.projOut = try store.takeLinear("\(prefix).net.2", inFeatures: inner, outFeatures: dim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        projOut(gelu(projIn(x)))
    }
}

final class CosmosTransformerBlock {
    let norm1: CosmosAdaLayerNormZero
    let attn1: CosmosAttention
    let norm2: CosmosAdaLayerNormZero
    let attn2: CosmosAttention
    let norm3: CosmosAdaLayerNormZero
    let ff: CosmosFeedForward

    init(
        store: QuantizedWeightStore,
        prefix: String,
        numAttentionHeads: Int,
        attentionHeadDim: Int,
        crossAttentionDim: Int,
        mlpRatio: Float,
        adalnLoraDim: Int
    ) throws {
        let hiddenSize = numAttentionHeads * attentionHeadDim
        self.norm1 = try CosmosAdaLayerNormZero(
            store: store, prefix: "\(prefix).norm1", inFeatures: hiddenSize, hiddenFeatures: adalnLoraDim
        )
        self.attn1 = try CosmosAttention(
            store: store, prefix: "\(prefix).attn1", queryDim: hiddenSize, crossAttentionDim: nil,
            heads: numAttentionHeads, dimHead: attentionHeadDim
        )
        self.norm2 = try CosmosAdaLayerNormZero(
            store: store, prefix: "\(prefix).norm2", inFeatures: hiddenSize, hiddenFeatures: adalnLoraDim
        )
        self.attn2 = try CosmosAttention(
            store: store, prefix: "\(prefix).attn2", queryDim: hiddenSize, crossAttentionDim: crossAttentionDim,
            heads: numAttentionHeads, dimHead: attentionHeadDim
        )
        self.norm3 = try CosmosAdaLayerNormZero(
            store: store, prefix: "\(prefix).norm3", inFeatures: hiddenSize, hiddenFeatures: adalnLoraDim
        )
        self.ff = try CosmosFeedForward(
            store: store, prefix: "\(prefix).ff", dim: hiddenSize, mult: mlpRatio
        )
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray,
        embeddedTimestep: MLXArray,
        temb: MLXArray?,
        rotaryEmb: (cos: MLXArray, sin: MLXArray)?
    ) -> MLXArray {
        var h = hiddenStates
        let (n1, g1) = norm1(h, embeddedTimestep: embeddedTimestep, temb: temb)
        h = h + g1 * attn1(n1, rotaryEmb: rotaryEmb)

        let (n2, g2) = norm2(h, embeddedTimestep: embeddedTimestep, temb: temb)
        h = h + g2 * attn2(n2, encoderHiddenStates: encoderHiddenStates)

        let (n3, g3) = norm3(h, embeddedTimestep: embeddedTimestep, temb: temb)
        return h + g3 * ff(n3)
    }
}

// MARK: - 3D RoPE

/// Per-axis Cosmos 3D RoPE with host-float64 inverse frequencies (`Core/RoPE.swift`),
/// matching `tools/goldens/exact_rope.py`'s `anima_cosmos_rope_call_exact`.
struct CosmosRotaryPosEmbed {
    let maxSize: (t: Int, h: Int, w: Int)
    let patchSize: (t: Int, h: Int, w: Int)
    let dimT: Int
    let dimH: Int
    let dimW: Int
    let tNtk: Double
    let hNtk: Double
    let wNtk: Double

    init(
        headDim: Int,
        maxSize: (t: Int, h: Int, w: Int),
        patchSize: (t: Int, h: Int, w: Int),
        ropeScale: (t: Double, h: Double, w: Double)
    ) {
        self.maxSize = (maxSize.t / patchSize.t, maxSize.h / patchSize.h, maxSize.w / patchSize.w)
        self.patchSize = patchSize
        self.dimH = (headDim / 6) * 2
        self.dimW = (headDim / 6) * 2
        self.dimT = headDim - dimH - dimW
        self.tNtk = Foundation.pow(ropeScale.t, Double(dimT) / Double(dimT - 2))
        self.hNtk = Foundation.pow(ropeScale.h, Double(dimH) / Double(dimH - 2))
        self.wNtk = Foundation.pow(ropeScale.w, Double(dimW) / Double(dimW - 2))
    }

    func callAsFunction(numFrames: Int, height: Int, width: Int) -> (cos: MLXArray, sin: MLXArray) {
        let peT = numFrames / patchSize.t
        let peH = height / patchSize.h
        let peW = width / patchSize.w

        let maxSeq = max(maxSize.t, max(maxSize.h, maxSize.w))
        let seq = MLXArray(Int32(0) ..< Int32(maxSeq)).asType(.float32)

        func axis(dim: Int, theta: Double, extent: Int) -> MLXArray {
            let invFreq = ropeInverseFrequencies(base: theta, dim: dim)
            return seq[0 ..< extent].expandedDimensions(axis: 1) * invFreq.expandedDimensions(axis: 0)
        }

        let embT = broadcast(
            axis(dim: dimT, theta: 10_000.0 * tNtk, extent: peT).reshaped(peT, 1, 1, dimT / 2),
            to: [peT, peH, peW, dimT / 2]
        )
        let embH = broadcast(
            axis(dim: dimH, theta: 10_000.0 * hNtk, extent: peH).reshaped(1, peH, 1, dimH / 2),
            to: [peT, peH, peW, dimH / 2]
        )
        let embW = broadcast(
            axis(dim: dimW, theta: 10_000.0 * wNtk, extent: peW).reshaped(1, 1, peW, dimW / 2),
            to: [peT, peH, peW, dimW / 2]
        )

        let freqs = concatenated([embT, embH, embW, embT, embH, embW], axis: -1)
            .reshaped(peT * peH * peW, dimT + dimH + dimW)
        return (cos(freqs), sin(freqs))
    }
}
