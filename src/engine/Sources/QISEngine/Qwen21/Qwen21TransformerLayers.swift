import Foundation
import MLX
import MLXNN

// MARK: - Linear (dense bf16 or MLX affine 8-bit group 64)

/// Bias-free linear layer supporting dense bf16 and MLX affine 8-bit (group 64) quantized storage.
final class Qwen21Linear {
    private enum Storage {
        case dense(MLXArray)
        case quantized(wq: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int)
    }

    private let storage: Storage

    init(weight: MLXArray) {
        self.storage = .dense(weight)
    }

    init(wq: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int = 64, bits: Int = 8) {
        self.storage = .quantized(wq: wq, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight):
            return matmul(x, weight.transposed())
        case .quantized(let wq, let scales, let biases, let groupSize, let bits):
            let xIn = x.dtype == scales.dtype ? x : x.asType(scales.dtype)
            return quantizedMM(
                xIn,
                wq,
                scales: scales,
                biases: biases,
                transpose: true,
                groupSize: groupSize,
                bits: bits,
                mode: .affine
            )
        }
    }
}

// MARK: - Norms & Projections

/// Zero-centered RMSNorm: effective scale is `weight + 1.0`.
/// Matches `Qwen21ZeroCenterRMSNorm` in `src/server/qds/qwen21/transformer.py`.
final class Qwen21ZeroCenterRMSNorm {
    let weight: MLXArray
    let eps: Float

    init(weight: MLXArray, eps: Float = 1e-6) {
        self.weight = weight
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDType = x.dtype
        let xF = x.asType(.float32)
        let rrms = rsqrt(mean(square(xF), axis: -1, keepDims: true) + eps)
        let scale = weight.asType(.float32) + Float(1.0)
        return (xF * rrms * scale).asType(inDType)
    }
}

/// Standard RMSNorm matching `mlx.nn.RMSNorm`.
final class Qwen21RMSNorm {
    let weight: MLXArray
    let eps: Float

    init(weight: MLXArray, eps: Float = 1e-6) {
        self.weight = weight
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

/// Projects text encoder context into transformer hidden size.
final class Qwen21TextProjection {
    let textNorm: Qwen21ZeroCenterRMSNorm
    let inLayer: Qwen21Linear
    let outLayer: Qwen21Linear

    init(textNorm: Qwen21ZeroCenterRMSNorm, inLayer: Qwen21Linear, outLayer: Qwen21Linear) {
        self.textNorm = textNorm
        self.inLayer = inLayer
        self.outLayer = outLayer
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = textNorm(x)
        h = inLayer(h)
        h = geluApproximate(h)
        return outLayer(h)
    }
}

/// Sinusoidal timestep projection followed by 2-layer SiLU MLP.
final class Qwen21TimestepProjEmbeddings {
    static let timeProjDim = 256

    let linear1: Qwen21Linear
    let linear2: Qwen21Linear

    init(linear1: Qwen21Linear, linear2: Qwen21Linear) {
        self.linear1 = linear1
        self.linear2 = linear2
    }

    static func timestepFeatures(
        _ timesteps: MLXArray,
        dim: Int = timeProjDim,
        maxPeriod: Double = 10_000.0,
        timeFactor: Float = 1000.0
    ) -> MLXArray {
        let half = dim / 2
        let logMaxPeriod = Float(Foundation.log(maxPeriod))
        let exponent = (-logMaxPeriod) * MLXArray(Int32(0) ..< Int32(half)).asType(.float32) / Float(half)
        let freqs = (timeFactor * timesteps.asType(.float32)).expandedDimensions(axis: -1)
            * exp(exponent).expandedDimensions(axis: 0)
        return concatenated([cos(freqs), sin(freqs)], axis: -1)
    }

    func callAsFunction(_ timestep: MLXArray, dtype: DType) -> MLXArray {
        let features = Self.timestepFeatures(timestep).asType(dtype)
        return linear2(silu(linear1(features)))
    }
}

/// SwiGLU feed-forward network with no biases.
final class Qwen21SwiGLUFeedForward {
    let proj: Qwen21Linear
    let out: Qwen21Linear
    let gateLayer: Qwen21Linear

    init(proj: Qwen21Linear, out: Qwen21Linear, gateLayer: Qwen21Linear) {
        self.proj = proj
        self.out = out
        self.gateLayer = gateLayer
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        out(silu(gateLayer(x)) * proj(x))
    }
}

/// Selects real-timestep modulation row for target tokens and `t = 0` row for condition tokens.
func selectQwen21ModulationRows(_ params: MLXArray, targetTokenMask: MLXArray?) -> MLXArray {
    guard let targetTokenMask else {
        return params.expandedDimensions(axis: 1)
    }
    let count = params.dim(0)
    let real = params[0 ..< (count - 1), 0...].expandedDimensions(axis: 1)
    let zero = params[(count - 1) ..< count, 0...].expandedDimensions(axis: 0)
    let mask = targetTokenMask.reshaped(1, -1, 1)
    return which(mask, real, zero)
}

/// Final adaptive norm with scale-only modulation.
final class Qwen21AdaLayerNormContinuous {
    let linear: Qwen21Linear
    let eps: Float

    init(linear: Qwen21Linear, eps: Float = 1e-6) {
        self.linear = linear
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray, temb: MLXArray, targetTokenMask: MLXArray? = nil) -> MLXArray {
        var scale = linear(silu(temb)).asType(x.dtype)
        scale = selectQwen21ModulationRows(scale, targetTokenMask: targetTokenMask)
        let normed = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps)
        return normed * (MLXArray(1.0, dtype: scale.dtype) + scale)
    }
}

// MARK: - 3-Axis RoPE

/// 3-axis (frame, height, width) rotary embeddings table generator, matching `Qwen21Rope`.
final class Qwen21Rope {
    private static let posCount = 8192
    private static let negCount = 1024
    private static let totalCount = posCount + negCount

    let theta: Double
    let axesDim: [Int]
    let cosTables: [MLXArray]
    let sinTables: [MLXArray]

    init(theta: Double = 10_000.0, axesDim: [Int] = [16, 56, 56]) {
        self.theta = theta
        self.axesDim = axesDim

        // [0, 1, ..., 8191, -1024, -1023, ..., -1]
        var allIndices: [Float] = []
        allIndices.reserveCapacity(Self.totalCount)
        for i in 0 ..< Self.posCount {
            allIndices.append(Float(i))
        }
        for i in 0 ..< Self.negCount {
            allIndices.append(Float(i - Self.negCount))
        }
        let indicesArr = MLXArray(allIndices)

        var cosList: [MLXArray] = []
        var sinList: [MLXArray] = []
        cosList.reserveCapacity(axesDim.count)
        sinList.reserveCapacity(axesDim.count)
        for dim in axesDim {
            let scale = ropeInverseFrequencies(base: theta, dim: dim)
            let angles = indicesArr.expandedDimensions(axis: -1) * scale.expandedDimensions(axis: 0)
            cosList.append(cos(angles))
            sinList.append(sin(angles))
        }
        self.cosTables = cosList
        self.sinTables = sinList
    }

    /// Computes `(cos, sin)` of shape `[seqLen, sum(axesDim)/2]` in float32.
    func callAsFunction(
        imgShapes: [(t: Int, h: Int, w: Int)],
        imagePadMask: [Bool]
    ) -> (cos: MLXArray, sin: MLXArray) {
        let totalLen = imagePadMask.count
        var frameIndex: [Int] = []
        frameIndex.reserveCapacity(totalLen)
        var imageHeightIndex: [Int] = []
        var imageWidthIndex: [Int] = []

        var cursor = 0
        var position = 0

        for (_, height, width) in imgShapes {
            var blockStart = cursor
            while blockStart < totalLen && !imagePadMask[blockStart] {
                blockStart += 1
            }
            let textLen = blockStart - cursor
            for k in 0 ..< textLen {
                frameIndex.append(position + k)
            }
            position += textLen

            let area = height * width
            cursor = blockStart + area
            for _ in 0 ..< area {
                frameIndex.append(position)
            }
            position += max(height, width)

            let hStart = -(height - height / 2)
            let hEnd = height / 2
            let wStart = -(width - width / 2)
            let wEnd = width / 2
            for h in hStart ..< hEnd {
                for _ in 0 ..< width {
                    imageHeightIndex.append(h)
                }
            }
            for _ in 0 ..< height {
                for w in wStart ..< wEnd {
                    imageWidthIndex.append(w)
                }
            }
        }

        if cursor < totalLen {
            for k in 0 ..< (totalLen - cursor) {
                frameIndex.append(position + k)
            }
        }

        var heightIndex = frameIndex
        var widthIndex = frameIndex
        var imgCursor = 0
        for i in 0 ..< totalLen where imagePadMask[i] {
            heightIndex[i] = imageHeightIndex[imgCursor]
            widthIndex[i] = imageWidthIndex[imgCursor]
            imgCursor += 1
        }

        func mapIndex(_ v: Int) -> Int32 {
            Int32(v < 0 ? (Self.totalCount + v) : v)
        }

        let fIdx = MLXArray(frameIndex.map(mapIndex))
        let hIdx = MLXArray(heightIndex.map(mapIndex))
        let wIdx = MLXArray(widthIndex.map(mapIndex))

        let cosOut = concatenated([cosTables[0][fIdx], cosTables[1][hIdx], cosTables[2][wIdx]], axis: -1)
        let sinOut = concatenated([sinTables[0][fIdx], sinTables[1][hIdx], sinTables[2][wIdx]], axis: -1)
        return (cosOut, sinOut)
    }

    /// Applies interleaved 2D rotary embedding matching `apply_rotary_emb` in `transformer.py`.
    static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let origShape = x.shape
        let inDType = x.dtype
        let pairsShape = Array(origShape.dropLast()) + [origShape.last! / 2, 2]
        let xPairs = x.reshaped(pairsShape)
        let x0 = xPairs[.ellipsis, 0]
        let x1 = xPairs[.ellipsis, 1]
        let cosExp = cos.expandedDimensions(axes: [0, 2])
        let sinExp = sin.expandedDimensions(axes: [0, 2])
        let out0 = x0 * cosExp - x1 * sinExp
        let out1 = x0 * sinExp + x1 * cosExp
        return stacked([out0, out1], axis: -1).reshaped(origShape).asType(inDType)
    }
}

// MARK: - KV Cache & Attention & Block

public enum Qwen21KVCacheMode: Sendable {
    case extract
    case cached
}

/// Per-layer KV cache for condition tokens in `Qwen21Transformer`.
public final class Qwen21KVCache {
    var layers: [(k: MLXArray, v: MLXArray)?]

    public init(numLayers: Int) {
        self.layers = Array(repeating: nil, count: numLayers)
    }
}

final class Qwen21Attention {
    let heads: Int
    let dimHead: Int
    let innerDim: Int
    let scale: Float

    let toQ: Qwen21Linear
    let toK: Qwen21Linear
    let toV: Qwen21Linear
    let toOut: Qwen21Linear
    let normQ: Qwen21RMSNorm
    let normK: Qwen21RMSNorm

    init(
        heads: Int,
        dimHead: Int,
        toQ: Qwen21Linear,
        toK: Qwen21Linear,
        toV: Qwen21Linear,
        toOut: Qwen21Linear,
        normQ: Qwen21RMSNorm,
        normK: Qwen21RMSNorm
    ) {
        self.heads = heads
        self.dimHead = dimHead
        self.innerDim = heads * dimHead
        self.scale = 1.0 / Float(dimHead).squareRoot()
        self.toQ = toQ
        self.toK = toK
        self.toV = toV
        self.toOut = toOut
        self.normQ = normQ
        self.normK = normK
    }

    func callAsFunction(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        mask: MLXArray?,
        kvCache: Qwen21KVCache?,
        layerIndex: Int,
        kvCacheMode: Qwen21KVCacheMode?,
        prefixLen: Int
    ) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)

        var q = normQ(toQ(x).reshaped(b, s, heads, dimHead))
        var k = normK(toK(x).reshaped(b, s, heads, dimHead))
        var v = toV(x).reshaped(b, s, heads, dimHead)

        q = Qwen21Rope.apply(q, cos: cos, sin: sin)
        k = Qwen21Rope.apply(k, cos: cos, sin: sin)

        if let kvCache, let kvCacheMode {
            switch kvCacheMode {
            case .extract:
                let kPrefix = k[0..., 0 ..< prefixLen, 0..., 0...]
                let vPrefix = v[0..., 0 ..< prefixLen, 0..., 0...]
                kvCache.layers[layerIndex] = (k: kPrefix, v: vPrefix)
            case .cached:
                if let cached = kvCache.layers[layerIndex] {
                    k = concatenated([cached.k, k], axis: 1)
                    v = concatenated([cached.v, v], axis: 1)
                }
            }
        }

        let qT = q.transposed(0, 2, 1, 3)
        let kT = k.transposed(0, 2, 1, 3)
        let vT = v.transposed(0, 2, 1, 3)

        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = mask.map { .array($0) } ?? .none
        let attn = MLXFast.scaledDotProductAttention(
            queries: qT,
            keys: kT,
            values: vT,
            scale: scale,
            mask: maskMode
        )
        let attnFlat = attn.transposed(0, 2, 1, 3).reshaped(b, s, innerDim)
        return toOut(attnFlat)
    }
}

final class Qwen21TransformerBlock {
    let eps: Float
    let attn: Qwen21Attention
    let imgMLP: Qwen21SwiGLUFeedForward

    init(eps: Float, attn: Qwen21Attention, imgMLP: Qwen21SwiGLUFeedForward) {
        self.eps = eps
        self.attn = attn
        self.imgMLP = imgMLP
    }

    func callAsFunction(
        _ x: MLXArray,
        modulation: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        targetTokenMask: MLXArray?,
        mask: MLXArray?,
        kvCache: Qwen21KVCache?,
        layerIndex: Int,
        kvCacheMode: Qwen21KVCacheMode?,
        prefixLen: Int
    ) -> MLXArray {
        let mods = split(modulation, parts: 2, axis: -1)
        let m1 = split(mods[0], parts: 2, axis: -1)
        let m2 = split(mods[1], parts: 2, axis: -1)

        let scale1 = selectQwen21ModulationRows(m1[0], targetTokenMask: targetTokenMask)
        let gate1 = selectQwen21ModulationRows(m1[1], targetTokenMask: targetTokenMask)
        let scale2 = selectQwen21ModulationRows(m2[0], targetTokenMask: targetTokenMask)
        let gate2 = selectQwen21ModulationRows(m2[1], targetTokenMask: targetTokenMask)

        let norm1 = MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps)
        let xMod1 = norm1 * (MLXArray(1.0, dtype: scale1.dtype) + scale1)
        let attnOut = attn(
            xMod1,
            cos: cos,
            sin: sin,
            mask: mask,
            kvCache: kvCache,
            layerIndex: layerIndex,
            kvCacheMode: kvCacheMode,
            prefixLen: prefixLen
        )
        var h = x + tanh(gate1) * attnOut

        let norm2 = MLXFast.layerNorm(h, weight: nil, bias: nil, eps: eps)
        let xMod2 = norm2 * (MLXArray(1.0, dtype: scale2.dtype) + scale2)
        let mlpOut = imgMLP(xMod2)
        h = h + tanh(gate2) * mlpOut
        return h
    }
}
