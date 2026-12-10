import Foundation
import MLX
import MLXNN

// MARK: - Building blocks (direct port of mflux/models/krea2/model/krea2_transformer/*.py)

/// Linear projection supporting dense bf16 (`addMM`/`matmul`) and MLX affine quantized storage.
final class Krea2Linear {
    private enum Storage {
        case dense(weight: MLXArray, bias: MLXArray?)
        case quantized(QuantizedLinear)
    }

    private let storage: Storage

    /// `(out, in)` of the weight, when known (dense: from the tensor; quantized store: from the load arguments).
    let dims: (out: Int, in: Int)?

    /// Runtime LoRA adapters (`y = base(x) + Σ scale · (x·Aᵀ)·Bᵀ`). Empty = the code path is exactly the plain base call.
    private(set) var adapters: [Krea2LoRABinding] = []

    init(weight: MLXArray, bias: MLXArray? = nil) {
        self.storage = .dense(weight: weight, bias: bias)
        self.dims = weight.ndim == 2 ? (weight.dim(0), weight.dim(1)) : nil
    }

    init(quantized: QuantizedLinear) {
        self.storage = .quantized(quantized)
        self.dims = nil
    }

    init(
        quantizedStore: QuantizedWeightStore,
        prefix: String,
        inFeatures: Int,
        outFeatures: Int,
        hasBias: Bool = false
    ) throws {
        self.storage = .quantized(
            try quantizedStore.takeLinear(
                prefix,
                inFeatures: inFeatures,
                outFeatures: outFeatures,
                hasBias: hasBias
            )
        )
        self.dims = (outFeatures, inFeatures)
    }

    /// Replaces the adapters of this Linear. Factors are never merged into the base weight (it may be q8/q6/q4).
    func setAdapters(_ bindings: [Krea2LoRABinding]) {
        adapters = bindings
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let base = baseForward(x)
        if adapters.isEmpty { return base }
        var y = base
        for adapter in adapters {
            y = y + adapter.delta(x, like: base.dtype)
        }
        return y
    }

    private func baseForward(_ x: MLXArray) -> MLXArray {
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

/// Matches `Krea2RMSNorm` in `common.py`:
/// `weight = (scale.astype(f32) + 1.0).astype(f32)`, `mx.fast.rms_norm(x.astype(f32), weight, eps).astype(dtype)`.
final class Krea2RMSNorm {
    let scale: MLXArray
    let eps: Float

    init(scale: MLXArray, eps: Float = 1e-5) {
        self.scale = scale
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let dtype = x.dtype
        let weight = (scale.asType(.float32) + Float(1.0)).asType(.float32)
        return MLXFast.rmsNorm(x.asType(.float32), weight: weight, eps: eps).asType(dtype)
    }
}

/// Matches `Krea2QKNorm` in `common.py`.
final class Krea2QKNorm {
    let qnorm: Krea2RMSNorm
    let knorm: Krea2RMSNorm

    init(qScale: MLXArray, kScale: MLXArray, eps: Float = 1e-5) {
        self.qnorm = Krea2RMSNorm(scale: qScale, eps: eps)
        self.knorm = Krea2RMSNorm(scale: kScale, eps: eps)
    }

    func callAsFunction(_ q: MLXArray, _ k: MLXArray) -> (MLXArray, MLXArray) {
        (qnorm(q), knorm(k))
    }
}

/// Matches `Krea2RopeEmbedder` in `rope_embedder.py` (3-axis 2x2 rotation matrices).
final class Krea2RopeEmbedder {
    let headDim: Int
    let theta: Float
    let axesDim: [Int]

    init(headDim: Int = 128, theta: Float = 1000, axesDim: [Int] = [32, 48, 48]) {
        precondition(axesDim.reduce(0, +) == headDim, "axes \(axesDim) sum != headDim \(headDim)")
        self.headDim = headDim
        self.theta = theta
        self.axesDim = axesDim
    }

    func callAsFunction(_ ids: MLXArray) -> MLXArray {
        // ids: (B, N, 3) -> freqs_cis: (B, 1, N, head_dim // 2, 2, 2)
        let parts = (0 ..< 3).map { axis in
            Self.rope(ids[.ellipsis, axis], dim: axesDim[axis], theta: theta)
        }
        let emb = concatenated(parts, axis: -3)
        return emb.expandedDimensions(axis: 1)
    }

    static func rope(_ pos: MLXArray, dim: Int, theta: Float) -> MLXArray {
        let omega = ropeInverseFrequencies(base: Double(theta), dim: dim)
        let out = pos.expandedDimensions(axis: -1).asType(.float32) * omega.expandedDimensions(axis: 0)
        let c = cos(out)
        let s = sin(out)
        let stackedArr = stacked([c, -s, s, c], axis: -1)
        return stackedArr.reshaped(pos.shape + [dim / 2, 2, 2])
    }

    static func applyRope(xq: MLXArray, xk: MLXArray, freqsCis: MLXArray) -> (MLXArray, MLXArray) {
        let qPrefix = Array(xq.shape.dropLast())
        let kPrefix = Array(xk.shape.dropLast())
        let xqPair = xq.asType(.float32).reshaped(qPrefix + [-1, 1, 2])
        let xkPair = xk.asType(.float32).reshaped(kPrefix + [-1, 1, 2])
        let f0 = freqsCis[.ellipsis, 0]
        let f1 = freqsCis[.ellipsis, 1]
        let xqOut = f0 * xqPair[.ellipsis, 0] + f1 * xqPair[.ellipsis, 1]
        let xkOut = f0 * xkPair[.ellipsis, 0] + f1 * xkPair[.ellipsis, 1]
        return (xqOut.reshaped(xq.shape), xkOut.reshaped(xk.shape))
    }
}

/// Matches `Krea2TimestepMLP` in `timestep_embedder.py`.
final class Krea2TimestepMLP {
    let linearIn: Krea2Linear
    let linearOut: Krea2Linear

    init(store: WeightStore, tdim: Int, features: Int) throws {
        self.linearIn = Krea2Linear(
            weight: try store.take("tmlp.0.weight", shape: [features, tdim]).asType(.bfloat16),
            bias: try store.take("tmlp.0.bias", shape: [features]).asType(.bfloat16)
        )
        self.linearOut = Krea2Linear(
            weight: try store.take("tmlp.2.weight", shape: [features, features]).asType(.bfloat16),
            bias: try store.take("tmlp.2.bias", shape: [features]).asType(.bfloat16)
        )
    }

    init(quantizedStore: QuantizedWeightStore, tdim: Int, features: Int) throws {
        self.linearIn = try Krea2Linear(quantizedStore: quantizedStore, prefix: "tmlp.0", inFeatures: tdim, outFeatures: features, hasBias: true)
        self.linearOut = try Krea2Linear(quantizedStore: quantizedStore, prefix: "tmlp.2", inFeatures: features, outFeatures: features, hasBias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linearOut(geluApproximate(linearIn(x)))
    }

    static func timestepEmbedding(
        _ t: MLXArray,
        dim: Int,
        maxPeriod: Int = 10000,
        timeFactor: Float = 1000.0
    ) -> MLXArray {
        let tScaled = timeFactor * t
        let half = dim / 2
        let arangeHalf = MLXArray(Array(0 ..< half).map { Float($0) })
        let freqs = exp(Float(-log(Double(maxPeriod))) * arangeHalf / Float(half))
        let args = tScaled.expandedDimensions(axis: 1).asType(.float32) * freqs.expandedDimensions(axis: 0)
        var emb = concatenated([cos(args), sin(args)], axis: -1)
        if dim % 2 != 0 {
            emb = concatenated([emb, MLXArray.zeros([emb.dim(0), 1], dtype: emb.dtype)], axis: -1)
        }
        return emb
    }
}

/// Matches `Krea2TimestepProj` in `timestep_embedder.py`.
final class Krea2TimestepProj {
    let linear: Krea2Linear

    init(store: WeightStore, features: Int) throws {
        self.linear = Krea2Linear(
            weight: try store.take("tproj.1.weight", shape: [features * 6, features]).asType(.bfloat16),
            bias: try store.take("tproj.1.bias", shape: [features * 6]).asType(.bfloat16)
        )
    }

    init(quantizedStore: QuantizedWeightStore, features: Int) throws {
        self.linear = try Krea2Linear(quantizedStore: quantizedStore, prefix: "tproj.1", inFeatures: features, outFeatures: features * 6, hasBias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear(geluApproximate(x))
    }
}

/// Matches `DoubleSharedModulation` in `modulation.py`.
final class DoubleSharedModulation {
    let lin: MLXArray

    init(lin: MLXArray) {
        self.lin = lin
    }

    func callAsFunction(_ vec: MLXArray) -> [MLXArray] {
        let out = vec + lin.asType(vec.dtype)
        return split(out, parts: 6, axis: -1)
    }
}

/// Matches `SimpleModulation` in `modulation.py`.
final class SimpleModulation {
    let lin: MLXArray  // [2, dim]

    init(lin: MLXArray) {
        self.lin = lin
    }

    func callAsFunction(_ vec: MLXArray) -> (MLXArray, MLXArray) {
        let out = vec + lin.asType(vec.dtype).expandedDimensions(axis: 0)
        let parts = split(out, parts: 2, axis: 1)
        return (parts[0], parts[1])
    }
}

/// Matches `Krea2SwiGLU` in `feed_forward.py`.
final class Krea2SwiGLU {
    let gate: Krea2Linear
    let up: Krea2Linear
    let down: Krea2Linear

    static func mlpDim(features: Int, multiplier: Int, multiple: Int = 128) -> Int {
        let raw = Int(2.0 * Double(features) / 3.0) * multiplier
        return multiple * ((raw + multiple - 1) / multiple)
    }

    init(store: WeightStore, prefix: String, features: Int, multiplier: Int, multiple: Int = 128) throws {
        let dim = Self.mlpDim(features: features, multiplier: multiplier, multiple: multiple)
        self.gate = Krea2Linear(
            weight: try store.take("\(prefix).gate.weight", shape: [dim, features]).asType(.bfloat16)
        )
        self.up = Krea2Linear(
            weight: try store.take("\(prefix).up.weight", shape: [dim, features]).asType(.bfloat16)
        )
        self.down = Krea2Linear(
            weight: try store.take("\(prefix).down.weight", shape: [features, dim]).asType(.bfloat16)
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, features: Int, multiplier: Int, multiple: Int = 128) throws {
        let dim = Self.mlpDim(features: features, multiplier: multiplier, multiple: multiple)
        self.gate = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).gate", inFeatures: features, outFeatures: dim)
        self.up = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).up", inFeatures: features, outFeatures: dim)
        self.down = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).down", inFeatures: dim, outFeatures: features)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(silu(gate(x)) * up(x))
    }
}

/// Matches `Krea2Attention` in `attention.py` (GQA + QK RMSNorm + 3-axis RoPE + output sigmoid gate).
final class Krea2Attention {
    let heads: Int
    let kvheads: Int
    let headDim: Int
    let scale: Float

    let wq: Krea2Linear
    let wk: Krea2Linear
    let wv: Krea2Linear
    let gate: Krea2Linear
    let qknorm: Krea2QKNorm
    let wo: Krea2Linear

    init(store: WeightStore, prefix: String, dim: Int, heads: Int, kvheads: Int? = nil) throws {
        let resolvedKVHeads = kvheads ?? heads
        let headDim = dim / heads
        self.heads = heads
        self.kvheads = resolvedKVHeads
        self.headDim = headDim
        self.scale = pow(Float(headDim), -0.5)

        self.wq = Krea2Linear(
            weight: try store.take("\(prefix).wq.weight", shape: [headDim * heads, dim]).asType(.bfloat16)
        )
        self.wk = Krea2Linear(
            weight: try store.take("\(prefix).wk.weight", shape: [headDim * resolvedKVHeads, dim]).asType(.bfloat16)
        )
        self.wv = Krea2Linear(
            weight: try store.take("\(prefix).wv.weight", shape: [headDim * resolvedKVHeads, dim]).asType(.bfloat16)
        )
        self.gate = Krea2Linear(
            weight: try store.take("\(prefix).gate.weight", shape: [dim, dim]).asType(.bfloat16)
        )
        self.qknorm = Krea2QKNorm(
            qScale: try store.take("\(prefix).qknorm.qnorm.scale", shape: [headDim]).asType(.bfloat16),
            kScale: try store.take("\(prefix).qknorm.knorm.scale", shape: [headDim]).asType(.bfloat16)
        )
        self.wo = Krea2Linear(
            weight: try store.take("\(prefix).wo.weight", shape: [dim, dim]).asType(.bfloat16)
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, dim: Int, heads: Int, kvheads: Int? = nil) throws {
        let resolvedKVHeads = kvheads ?? heads
        let headDim = dim / heads
        self.heads = heads
        self.kvheads = resolvedKVHeads
        self.headDim = headDim
        self.scale = pow(Float(headDim), -0.5)

        self.wq = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).wq", inFeatures: dim, outFeatures: headDim * heads)
        self.wk = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).wk", inFeatures: dim, outFeatures: headDim * resolvedKVHeads)
        self.wv = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).wv", inFeatures: dim, outFeatures: headDim * resolvedKVHeads)
        self.gate = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).gate", inFeatures: dim, outFeatures: dim)
        self.qknorm = Krea2QKNorm(
            qScale: try quantizedStore.takeDense("\(prefix).qknorm.qnorm.scale", shape: [headDim]).asType(.bfloat16),
            kScale: try quantizedStore.takeDense("\(prefix).qknorm.knorm.scale", shape: [headDim]).asType(.bfloat16)
        )
        self.wo = try Krea2Linear(quantizedStore: quantizedStore, prefix: "\(prefix).wo", inFeatures: dim, outFeatures: dim)
    }

    func callAsFunction(_ x: MLXArray, freqs: MLXArray? = nil, mask: MLXArray? = nil) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)
        var q = wq(x).reshaped(b, l, heads, headDim).transposed(0, 2, 1, 3)
        var k = wk(x).reshaped(b, l, kvheads, headDim).transposed(0, 2, 1, 3)
        var v = wv(x).reshaped(b, l, kvheads, headDim).transposed(0, 2, 1, 3)
        let g = gate(x)

        (q, k) = qknorm(q, k)
        if let freqs {
            (q, k) = Krea2RopeEmbedder.applyRope(xq: q, xk: k, freqsCis: freqs)
        }

        if kvheads != heads {
            let rep = heads / kvheads
            k = repeated(k, count: rep, axis: 1)
            v = repeated(v, count: rep, axis: 1)
        }

        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = mask.map { .array($0) } ?? .none
        let attnOut = MLXFast.scaledDotProductAttention(
            queries: q.asType(v.dtype),
            keys: k.asType(v.dtype),
            values: v,
            scale: scale,
            mask: maskMode
        )
        let merged = attnOut.transposed(0, 2, 1, 3).reshaped(b, l, -1)
        return wo(merged * sigmoid(g))
    }
}

/// Matches `TextFusionBlock` in `text_fusion.py`.
final class TextFusionBlock {
    let prenorm: Krea2RMSNorm
    let postnorm: Krea2RMSNorm
    let attn: Krea2Attention
    let mlp: Krea2SwiGLU

    init(store: WeightStore, prefix: String, features: Int, heads: Int, multiplier: Int, kvheads: Int? = nil) throws {
        self.prenorm = Krea2RMSNorm(
            scale: try store.take("\(prefix).prenorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.postnorm = Krea2RMSNorm(
            scale: try store.take("\(prefix).postnorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.attn = try Krea2Attention(
            store: store,
            prefix: "\(prefix).attn",
            dim: features,
            heads: heads,
            kvheads: kvheads
        )
        self.mlp = try Krea2SwiGLU(
            store: store,
            prefix: "\(prefix).mlp",
            features: features,
            multiplier: multiplier
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, features: Int, heads: Int, multiplier: Int, kvheads: Int? = nil) throws {
        self.prenorm = Krea2RMSNorm(
            scale: try quantizedStore.takeDense("\(prefix).prenorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.postnorm = Krea2RMSNorm(
            scale: try quantizedStore.takeDense("\(prefix).postnorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.attn = try Krea2Attention(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).attn",
            dim: features,
            heads: heads,
            kvheads: kvheads
        )
        self.mlp = try Krea2SwiGLU(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).mlp",
            features: features,
            multiplier: multiplier
        )
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        var h = x + attn(prenorm(x), freqs: nil, mask: mask)
        h = h + mlp(postnorm(h))
        return h
    }
}

/// Matches `TextFusionTransformer` in `text_fusion.py`.
final class TextFusionTransformer {
    let layerwiseBlocks: [TextFusionBlock]
    let projector: Krea2Linear
    let refinerBlocks: [TextFusionBlock]

    init(
        store: WeightStore,
        prefix: String,
        numTxtLayers: Int,
        txtDim: Int,
        heads: Int,
        multiplier: Int,
        kvheads: Int? = nil
    ) throws {
        var layerwise: [TextFusionBlock] = []
        layerwise.reserveCapacity(2)
        for i in 0 ..< 2 {
            try layerwise.append(
                TextFusionBlock(
                    store: store,
                    prefix: "\(prefix).layerwise_blocks.\(i)",
                    features: txtDim,
                    heads: heads,
                    multiplier: multiplier,
                    kvheads: kvheads
                )
            )
        }
        self.layerwiseBlocks = layerwise
        self.projector = Krea2Linear(
            weight: try store.take("\(prefix).projector.weight", shape: [1, numTxtLayers]).asType(.bfloat16)
        )
        var refiner: [TextFusionBlock] = []
        refiner.reserveCapacity(2)
        for i in 0 ..< 2 {
            try refiner.append(
                TextFusionBlock(
                    store: store,
                    prefix: "\(prefix).refiner_blocks.\(i)",
                    features: txtDim,
                    heads: heads,
                    multiplier: multiplier,
                    kvheads: kvheads
                )
            )
        }
        self.refinerBlocks = refiner
    }

    init(
        quantizedStore: QuantizedWeightStore,
        prefix: String,
        numTxtLayers: Int,
        txtDim: Int,
        heads: Int,
        multiplier: Int,
        kvheads: Int? = nil
    ) throws {
        var layerwise: [TextFusionBlock] = []
        layerwise.reserveCapacity(2)
        for i in 0 ..< 2 {
            try layerwise.append(
                TextFusionBlock(
                    quantizedStore: quantizedStore,
                    prefix: "\(prefix).layerwise_blocks.\(i)",
                    features: txtDim,
                    heads: heads,
                    multiplier: multiplier,
                    kvheads: kvheads
                )
            )
        }
        self.layerwiseBlocks = layerwise
        self.projector = try Krea2Linear(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).projector",
            inFeatures: numTxtLayers,
            outFeatures: 1
        )
        var refiner: [TextFusionBlock] = []
        refiner.reserveCapacity(2)
        for i in 0 ..< 2 {
            try refiner.append(
                TextFusionBlock(
                    quantizedStore: quantizedStore,
                    prefix: "\(prefix).refiner_blocks.\(i)",
                    features: txtDim,
                    heads: heads,
                    multiplier: multiplier,
                    kvheads: kvheads
                )
            )
        }
        self.refinerBlocks = refiner
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        let n = x.dim(2)
        let d = x.dim(3)
        var h = x.reshaped(b * s, n, d)
        for block in layerwiseBlocks {
            h = block(h, mask: nil)
        }
        h = h.reshaped(b, s, n, d).transposed(0, 1, 3, 2)
        h = projector(h).squeezed(axis: -1)
        for block in refinerBlocks {
            h = block(h, mask: mask)
        }
        return h
    }
}

/// Matches `Krea2TextMLP` in `text_mlp.py`.
final class Krea2TextMLP {
    let norm: Krea2RMSNorm
    let linearIn: Krea2Linear
    let linearOut: Krea2Linear

    init(store: WeightStore, txtDim: Int, features: Int) throws {
        self.norm = Krea2RMSNorm(
            scale: try store.take("txtmlp.0.scale", shape: [txtDim]).asType(.bfloat16)
        )
        self.linearIn = Krea2Linear(
            weight: try store.take("txtmlp.1.weight", shape: [features, txtDim]).asType(.bfloat16),
            bias: try store.take("txtmlp.1.bias", shape: [features]).asType(.bfloat16)
        )
        self.linearOut = Krea2Linear(
            weight: try store.take("txtmlp.3.weight", shape: [features, features]).asType(.bfloat16),
            bias: try store.take("txtmlp.3.bias", shape: [features]).asType(.bfloat16)
        )
    }

    init(quantizedStore: QuantizedWeightStore, txtDim: Int, features: Int) throws {
        self.norm = Krea2RMSNorm(
            scale: try quantizedStore.takeDense("txtmlp.0.scale", shape: [txtDim]).asType(.bfloat16)
        )
        self.linearIn = try Krea2Linear(quantizedStore: quantizedStore, prefix: "txtmlp.1", inFeatures: txtDim, outFeatures: features, hasBias: true)
        self.linearOut = try Krea2Linear(quantizedStore: quantizedStore, prefix: "txtmlp.3", inFeatures: features, outFeatures: features, hasBias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linearOut(geluApproximate(linearIn(norm(x))))
    }
}

/// Matches `SingleStreamBlock` in `transformer_block.py`.
final class SingleStreamBlock {
    let mod: DoubleSharedModulation
    let prenorm: Krea2RMSNorm
    let postnorm: Krea2RMSNorm
    let attn: Krea2Attention
    let mlp: Krea2SwiGLU

    init(store: WeightStore, prefix: String, features: Int, heads: Int, multiplier: Int, kvheads: Int? = nil) throws {
        self.mod = DoubleSharedModulation(
            lin: try store.take("\(prefix).mod.lin", shape: [6 * features]).asType(.bfloat16)
        )
        self.prenorm = Krea2RMSNorm(
            scale: try store.take("\(prefix).prenorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.postnorm = Krea2RMSNorm(
            scale: try store.take("\(prefix).postnorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.attn = try Krea2Attention(
            store: store,
            prefix: "\(prefix).attn",
            dim: features,
            heads: heads,
            kvheads: kvheads
        )
        self.mlp = try Krea2SwiGLU(
            store: store,
            prefix: "\(prefix).mlp",
            features: features,
            multiplier: multiplier
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, features: Int, heads: Int, multiplier: Int, kvheads: Int? = nil) throws {
        self.mod = DoubleSharedModulation(
            lin: try quantizedStore.takeDense("\(prefix).mod.lin", shape: [6 * features]).asType(.bfloat16)
        )
        self.prenorm = Krea2RMSNorm(
            scale: try quantizedStore.takeDense("\(prefix).prenorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.postnorm = Krea2RMSNorm(
            scale: try quantizedStore.takeDense("\(prefix).postnorm.scale", shape: [features]).asType(.bfloat16)
        )
        self.attn = try Krea2Attention(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).attn",
            dim: features,
            heads: heads,
            kvheads: kvheads
        )
        self.mlp = try Krea2SwiGLU(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).mlp",
            features: features,
            multiplier: multiplier
        )
    }

    func callAsFunction(_ x: MLXArray, vec: MLXArray, freqs: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        let parts = mod(vec)
        let prescale = parts[0]
        let preshift = parts[1]
        let pregate = parts[2]
        let postscale = parts[3]
        let postshift = parts[4]
        let postgate = parts[5]
        let h1 = x + pregate * attn((1 + prescale) * prenorm(x) + preshift, freqs: freqs, mask: mask)
        let h2 = h1 + postgate * mlp((1 + postscale) * postnorm(h1) + postshift)
        return h2
    }
}

/// Matches `LastLayer` in `final_layer.py`.
final class Krea2LastLayer {
    let norm: Krea2RMSNorm
    let linear: Krea2Linear
    let modulation: SimpleModulation

    init(store: WeightStore, features: Int, patch: Int, channels: Int) throws {
        self.norm = Krea2RMSNorm(
            scale: try store.take("last.norm.scale", shape: [features]).asType(.bfloat16)
        )
        self.linear = Krea2Linear(
            weight: try store.take("last.linear.weight", shape: [patch * patch * channels, features]).asType(.bfloat16),
            bias: try store.take("last.linear.bias", shape: [patch * patch * channels]).asType(.bfloat16)
        )
        self.modulation = SimpleModulation(
            lin: try store.take("last.modulation.lin", shape: [2, features]).asType(.bfloat16)
        )
    }

    init(quantizedStore: QuantizedWeightStore, features: Int, patch: Int, channels: Int) throws {
        self.norm = Krea2RMSNorm(
            scale: try quantizedStore.takeDense("last.norm.scale", shape: [features]).asType(.bfloat16)
        )
        self.linear = try Krea2Linear(
            quantizedStore: quantizedStore,
            prefix: "last.linear",
            inFeatures: features,
            outFeatures: patch * patch * channels,
            hasBias: true
        )
        self.modulation = SimpleModulation(
            lin: try quantizedStore.takeDense("last.modulation.lin", shape: [2, features]).asType(.bfloat16)
        )
    }

    func callAsFunction(_ x: MLXArray, tvec: MLXArray) -> MLXArray {
        let (scale, shift) = modulation(tvec)
        let h = (1 + scale) * norm(x) + shift
        return linear(h)
    }
}
