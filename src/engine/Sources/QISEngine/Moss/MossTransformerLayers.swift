import Foundation
import MLX
import MLXNN

// MARK: - RMSNorm

final class MossRMSNorm {
    let weight: MLXArray
    let eps: Float

    init(store: QuantizedWeightStore, key: String, dims: Int, eps: Float = 1e-6) throws {
        self.weight = try store.takeDense(key, shape: [dims])
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

// MARK: - Four-axis RoPE

/// Four-axis rotary embedding over `(r, f, h, w)` coordinates matching `MOSSImageRoPE`.
///
/// Frequency bands are evaluated on the host in `Double` via `ropeInverseFrequencies(base:dim:)`
/// so they match `tools/goldens/exact_rope.py` bit-for-bit.
public final class MossRoPE {
    private let headDim: Int
    private let bands: MLXArray  // [headDim / 8], float32

    public init(headDim: Int, base: Double = MossConstants.ropeBase) {
        precondition(headDim % 8 == 0, "MOSS-Image headDim must be divisible by 8, got \(headDim)")
        self.headDim = headDim
        self.bands = ropeInverseFrequencies(base: base, dim: headDim / 4)
    }

    public func callAsFunction(height: Int, width: Int, textLength: Int, dtype: DType) -> MLXArray {
        let hRange = MLXArray(Int32(0) ..< Int32(height)).asType(.float32)
        let wRange = MLXArray(Int32(0) ..< Int32(width)).asType(.float32)
        let h = repeated(hRange, count: width) - Float(height - 1) / 2.0
        let w = tiled(wRange, repetitions: [height]) - Float(width - 1) / 2.0

        let imgZeros = MLXArray.zeros(h.shape, dtype: .float32)
        let imgFrame = MLXArray.full(h.shape, values: MLXArray(Float(textLength)))
        let image = stacked([imgZeros, imgFrame, h, w], axis: -1)  // [H*W, 4]

        let textIndex = MLXArray(Int32(0) ..< Int32(textLength)).asType(.float32)
        let textZeros = MLXArray.zeros(textIndex.shape, dtype: .float32)
        let text = stacked([textZeros, textIndex, textZeros, textZeros], axis: -1)  // [S, 4]

        let coords = concatenated([image, text], axis: 0)  // [L, 4]
        let phase = coords.expandedDimensions(axis: -1) * bands  // [L, 4, headDim/8]
        let rope = concatenated([sin(phase), cos(phase)], axis: -2)  // [L, 8, headDim/8]
        return rope.reshaped(1, coords.dim(0), headDim).asType(dtype)
    }

    public static func rotate(_ x: MLXArray, rope: MLXArray) -> MLXArray {
        // x: [B, L, heads, headDim], rope: [1, L, headDim] as [sin | cos]
        let ropeParts = split(rope, parts: 2, axis: -1)
        let sinFull = concatenated([ropeParts[0], ropeParts[0]], axis: -1).expandedDimensions(axis: 2)
        let cosFull = concatenated([ropeParts[1], ropeParts[1]], axis: -1).expandedDimensions(axis: 2)
        let xParts = split(x, parts: 2, axis: -1)
        let rotated = concatenated([-xParts[1], xParts[0]], axis: -1)
        return x * cosFull + rotated * sinFull
    }
}

// MARK: - Attention & SiTU activation

private enum MossAttention {
    static func attend(q: MLXArray, k: MLXArray, v: MLXArray, rope: MLXArray, heads: Int) -> MLXArray {
        let batch = v.dim(0)
        let seqLen = v.dim(1)
        let headDim = q.dim(-1)
        let qRot = MossRoPE.rotate(q, rope: rope).transposed(0, 2, 1, 3)
        let kRot = MossRoPE.rotate(k, rope: rope).transposed(0, 2, 1, 3)
        let vHeads = v.reshaped(batch, seqLen, heads, headDim).transposed(0, 2, 1, 3)
        let scale = Float(Foundation.pow(Double(headDim), -0.5))
        let out = MLXFast.scaledDotProductAttention(
            queries: qRot.asType(vHeads.dtype),
            keys: kRot.asType(vHeads.dtype),
            values: vHeads,
            scale: scale,
            mask: .none
        )
        return out.transposed(0, 2, 1, 3).reshaped(batch, seqLen, heads * headDim)
    }

    static func situ(hidden: MLXArray, gate: MLXArray) -> MLXArray {
        (Float(4.0) * tanh(gate / Float(4.0)) * sigmoid(gate))
            * (Float(25.0) * tanh(hidden / Float(25.0)))
    }
}

// MARK: - Single-Stream DiT Block

final class MossBlock {
    let heads: Int
    let headDim: Int
    let norm1: MossRMSNorm
    let norm2: MossRMSNorm
    let qNorm: MossRMSNorm
    let kNorm: MossRMSNorm
    let projQ: QuantizedLinear
    let projK: QuantizedLinear
    let projV: QuantizedLinear
    let projO: QuantizedLinear
    let projFfnUpGate: QuantizedLinear
    let projFfnDown: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, dim: Int, ffnDim: Int, heads: Int) throws {
        self.heads = heads
        self.headDim = dim / heads
        self.norm1 = try MossRMSNorm(store: store, key: "\(prefix).norm1.weight", dims: dim)
        self.norm2 = try MossRMSNorm(store: store, key: "\(prefix).norm2.weight", dims: dim)
        self.qNorm = try MossRMSNorm(store: store, key: "\(prefix).q_norm.weight", dims: headDim)
        self.kNorm = try MossRMSNorm(store: store, key: "\(prefix).k_norm.weight", dims: headDim)
        self.projQ = try store.takeLinear("\(prefix).proj.q", inFeatures: dim, outFeatures: dim)
        self.projK = try store.takeLinear("\(prefix).proj.k", inFeatures: dim, outFeatures: dim)
        self.projV = try store.takeLinear("\(prefix).proj.v", inFeatures: dim, outFeatures: dim)
        self.projO = try store.takeLinear("\(prefix).proj.o", inFeatures: dim, outFeatures: dim)
        self.projFfnUpGate = try store.takeLinear("\(prefix).proj.ffn_up_gate", inFeatures: dim, outFeatures: 2 * ffnDim)
        self.projFfnDown = try store.takeLinear("\(prefix).proj.ffn_down", inFeatures: ffnDim, outFeatures: dim)
    }

    func callAsFunction(_ x: MLXArray, rope: MLXArray, modulation: MLXArray) -> MLXArray {
        let shiftA = modulation[0..., 0 ..< 1, 0...]
        let scaleA = modulation[0..., 1 ..< 2, 0...]
        let gateA = modulation[0..., 2 ..< 3, 0...]
        let shiftF = modulation[0..., 3 ..< 4, 0...]
        let scaleF = modulation[0..., 4 ..< 5, 0...]
        let gateF = modulation[0..., 5 ..< 6, 0...]

        let batch = x.dim(0)
        let seqLen = x.dim(1)

        var y = norm1(x) * (Float(1.0) + scaleA) + shiftA
        let q = qNorm(projQ(y).reshaped(batch, seqLen, heads, headDim))
        let k = kNorm(projK(y).reshaped(batch, seqLen, heads, headDim))
        let attn = MossAttention.attend(q: q, k: k, v: projV(y), rope: rope, heads: heads)
        let h = x + projO(attn) * gateA

        y = norm2(h) * (Float(1.0) + scaleF) + shiftF
        let ffnParts = split(projFfnUpGate(y), parts: 2, axis: -1)
        return h + projFfnDown(MossAttention.situ(hidden: ffnParts[0], gate: ffnParts[1])) * gateF
    }
}

// MARK: - Text Refiner Block & Text Projection

final class MossTextBlock {
    let heads: Int
    let headDim: Int
    let norm1: MossRMSNorm
    let norm2: MossRMSNorm
    let qNorm: MossRMSNorm
    let kNorm: MossRMSNorm
    let qkv: QuantizedLinear
    let proj: QuantizedLinear
    let ffnGate: QuantizedLinear
    let ffnUp: QuantizedLinear
    let ffnDown: QuantizedLinear

    init(store: QuantizedWeightStore, prefix: String, dim: Int, ffnDim: Int, heads: Int) throws {
        self.heads = heads
        self.headDim = dim / heads
        self.norm1 = try MossRMSNorm(store: store, key: "\(prefix).norm1.weight", dims: dim)
        self.norm2 = try MossRMSNorm(store: store, key: "\(prefix).norm2.weight", dims: dim)
        self.qNorm = try MossRMSNorm(store: store, key: "\(prefix).q_norm.weight", dims: headDim)
        self.kNorm = try MossRMSNorm(store: store, key: "\(prefix).k_norm.weight", dims: headDim)
        self.qkv = try store.takeLinear("\(prefix).qkv", inFeatures: dim, outFeatures: 3 * dim, hasBias: true)
        self.proj = try store.takeLinear("\(prefix).proj", inFeatures: dim, outFeatures: dim, hasBias: true)
        self.ffnGate = try store.takeLinear("\(prefix).ffn_gate", inFeatures: dim, outFeatures: ffnDim, hasBias: true)
        self.ffnUp = try store.takeLinear("\(prefix).ffn_up", inFeatures: dim, outFeatures: ffnDim, hasBias: true)
        self.ffnDown = try store.takeLinear("\(prefix).ffn_down", inFeatures: ffnDim, outFeatures: dim, hasBias: true)
    }

    func callAsFunction(_ x: MLXArray, rope: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let qkvParts = split(qkv(norm1(x)), parts: 3, axis: -1)
        let q = qNorm(qkvParts[0].reshaped(batch, seqLen, heads, headDim))
        let k = kNorm(qkvParts[1].reshaped(batch, seqLen, heads, headDim))
        let h = x + proj(MossAttention.attend(q: q, k: k, v: qkvParts[2], rope: rope, heads: heads))
        let y = norm2(h)
        return h + ffnDown(MossAttention.situ(hidden: ffnUp(y), gate: ffnGate(y)))
    }
}

final class MossTextProjection {
    let proj: QuantizedLinear
    let blocks: [MossTextBlock]

    init(
        store: QuantizedWeightStore,
        prefix: String,
        textDim: Int,
        dim: Int,
        ffnDim: Int,
        heads: Int,
        numBlocks: Int = MossConstants.numTextBlocks
    ) throws {
        self.proj = try store.takeLinear("\(prefix).proj", inFeatures: textDim, outFeatures: dim, hasBias: true)
        var list: [MossTextBlock] = []
        list.reserveCapacity(numBlocks)
        for i in 0 ..< numBlocks {
            list.append(try MossTextBlock(store: store, prefix: "\(prefix).blocks.\(i)", dim: dim, ffnDim: ffnDim, heads: heads))
        }
        self.blocks = list
    }

    func callAsFunction(_ x: MLXArray, rope: MLXArray) -> MLXArray {
        var h = proj(x)
        for block in blocks {
            h = block(h, rope: rope)
        }
        return h
    }
}
