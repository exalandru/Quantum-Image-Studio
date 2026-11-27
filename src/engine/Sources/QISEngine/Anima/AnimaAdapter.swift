import Foundation
import MLX
import MLXNN

/// Exact host-float64 RoPE tables `[S, headDim]` for `AnimaTextAdapter`, matching
/// `tools/goldens/exact_rope.py`'s `anima_cond_rope_tables_exact`.
private func adapterRopeTables(
    seqLen: Int,
    headDim: Int,
    theta: Double = 10_000.0,
    dtype: DType
) -> (cos: MLXArray, sin: MLXArray) {
    let invFreq = ropeInverseFrequencies(base: theta, dim: headDim)  // [headDim / 2], f32
    let positions = MLXArray(Int32(0) ..< Int32(seqLen)).asType(.float32)  // [S]
    let freqs = positions.expandedDimensions(axis: 1) * invFreq.expandedDimensions(axis: 0)  // [S, D/2]
    let emb = concatenated([freqs, freqs], axis: -1)  // [S, D]
    return (cos(emb).asType(dtype), sin(emb).asType(dtype))
}

/// Half-split RoPE rotation pairing element `i` with `i + D/2`, matching `qds/anima/conditioner.py`.
private func applyHalfSplitRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let x1 = x[.ellipsis, 0 ..< half]
    let x2 = x[.ellipsis, half...]
    let rotated = concatenated([-x2, x1], axis: -1)
    return x * cos + rotated * sin
}

private func adapterAttentionMask(_ mask: MLXArray?, dtype: DType) -> MLXArray? {
    guard let mask else { return nil }
    var keep = mask.asType(.bool)
    if keep.ndim == 2 {
        keep = keep.expandedDimensions(axes: [1, 2])
    }
    return which(keep, MLXArray(Float(0.0), dtype: dtype), MLXArray(-Float.infinity, dtype: dtype))
}

private final class AnimaAdapterAttention {
    let numHeads: Int
    let headDim: Int
    let scale: Float

    let qProj: MLXArray
    let qNormWeight: MLXArray
    let kProj: MLXArray
    let kNormWeight: MLXArray
    let vProj: MLXArray
    let oProj: MLXArray

    init(
        store: WeightStore,
        prefix: String,
        queryDim: Int,
        contextDim: Int,
        numHeads: Int,
        headDim: Int
    ) throws {
        self.numHeads = numHeads
        self.headDim = headDim
        self.scale = 1.0 / Float(headDim).squareRoot()
        let inner = numHeads * headDim

        self.qProj = try store.take("\(prefix).q_proj.weight", shape: [inner, queryDim]).asType(.bfloat16)
        self.qNormWeight = try store.take("\(prefix).q_norm.weight", shape: [headDim]).asType(.bfloat16)
        self.kProj = try store.take("\(prefix).k_proj.weight", shape: [inner, contextDim]).asType(.bfloat16)
        self.kNormWeight = try store.take("\(prefix).k_norm.weight", shape: [headDim]).asType(.bfloat16)
        self.vProj = try store.take("\(prefix).v_proj.weight", shape: [inner, contextDim]).asType(.bfloat16)
        self.oProj = try store.take("\(prefix).o_proj.weight", shape: [queryDim, inner]).asType(.bfloat16)
    }

    private func splitHeads(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        return x.reshaped(b, s, numHeads, headDim).transposed(0, 2, 1, 3)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray? = nil,
        rope: (cos: MLXArray, sin: MLXArray)? = nil,
        encoderRope: (cos: MLXArray, sin: MLXArray)? = nil,
        mask: MLXArray? = nil
    ) -> MLXArray {
        let context = encoderHiddenStates ?? hiddenStates
        var q = MLXFast.rmsNorm(splitHeads(matmul(hiddenStates, qProj.transposed())), weight: qNormWeight, eps: 1e-6)
        var k = MLXFast.rmsNorm(splitHeads(matmul(context, kProj.transposed())), weight: kNormWeight, eps: 1e-6)
        let v = splitHeads(matmul(context, vProj.transposed()))

        if let rope {
            q = applyHalfSplitRope(
                q,
                cos: rope.cos.expandedDimensions(axes: [0, 1]),
                sin: rope.sin.expandedDimensions(axes: [0, 1])
            )
            let ek = encoderRope ?? rope
            k = applyHalfSplitRope(
                k,
                cos: ek.cos.expandedDimensions(axes: [0, 1]),
                sin: ek.sin.expandedDimensions(axes: [0, 1])
            )
        }

        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = mask.map { .array($0) } ?? .none
        let attn = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: scale,
            mask: maskMode
        )
        let b = attn.dim(0)
        let s = attn.dim(2)
        let merged = attn.transposed(0, 2, 1, 3).reshaped(b, s, numHeads * headDim)
        return matmul(merged, oProj.transposed())
    }
}

private final class AnimaAdapterBlock {
    let normSelfAttn: MLXArray
    let selfAttn: AnimaAdapterAttention
    let normCrossAttn: MLXArray
    let crossAttn: AnimaAdapterAttention
    let normMLP: MLXArray
    let mlp0Weight: MLXArray
    let mlp0Bias: MLXArray
    let mlp2Weight: MLXArray
    let mlp2Bias: MLXArray

    init(
        store: WeightStore,
        prefix: String,
        sourceDim: Int,
        modelDim: Int,
        numHeads: Int,
        mlpRatio: Float
    ) throws {
        let headDim = modelDim / numHeads
        let inner = Int(Float(modelDim) * mlpRatio)

        self.normSelfAttn = try store.take("\(prefix).norm_self_attn.weight", shape: [modelDim]).asType(.bfloat16)
        self.selfAttn = try AnimaAdapterAttention(
            store: store,
            prefix: "\(prefix).self_attn",
            queryDim: modelDim,
            contextDim: modelDim,
            numHeads: numHeads,
            headDim: headDim
        )
        self.normCrossAttn = try store.take("\(prefix).norm_cross_attn.weight", shape: [modelDim]).asType(.bfloat16)
        self.crossAttn = try AnimaAdapterAttention(
            store: store,
            prefix: "\(prefix).cross_attn",
            queryDim: modelDim,
            contextDim: sourceDim,
            numHeads: numHeads,
            headDim: headDim
        )
        self.normMLP = try store.take("\(prefix).norm_mlp.weight", shape: [modelDim]).asType(.bfloat16)
        self.mlp0Weight = try store.take("\(prefix).mlp.0.weight", shape: [inner, modelDim]).asType(.bfloat16)
        self.mlp0Bias = try store.take("\(prefix).mlp.0.bias", shape: [inner]).asType(.bfloat16)
        self.mlp2Weight = try store.take("\(prefix).mlp.2.weight", shape: [modelDim, inner]).asType(.bfloat16)
        self.mlp2Bias = try store.take("\(prefix).mlp.2.bias", shape: [modelDim]).asType(.bfloat16)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        encoderHiddenStates: MLXArray,
        rope: (cos: MLXArray, sin: MLXArray),
        sourceRope: (cos: MLXArray, sin: MLXArray),
        targetMask: MLXArray?,
        sourceMask: MLXArray?
    ) -> MLXArray {
        var h = hiddenStates
        h = h + selfAttn(
            MLXFast.rmsNorm(h, weight: normSelfAttn, eps: 1e-6),
            rope: rope,
            encoderRope: rope,
            mask: targetMask
        )
        h = h + crossAttn(
            MLXFast.rmsNorm(h, weight: normCrossAttn, eps: 1e-6),
            encoderHiddenStates: encoderHiddenStates,
            rope: rope,
            encoderRope: sourceRope,
            mask: sourceMask
        )
        let normed = MLXFast.rmsNorm(h, weight: normMLP, eps: 1e-6)
        let mlpHidden = gelu(addMM(mlp0Bias, normed, mlp0Weight.transposed()))
        return h + addMM(mlp2Bias, mlpHidden, mlp2Weight.transposed())
    }
}

/// Anima's 6-layer text adapter (`llm_adapter` in the checkpoint, `AnimaTextConditioner` in QDS/diffusers).
/// Cross-attends from learned T5 token embeddings to Qwen3-0.6B hidden states and zero-pads to 512 tokens.
public final class AnimaTextAdapter {
    public let config: AnimaAdapterConfig
    public let loadedTensorCount: Int

    private let embedWeight: MLXArray
    private let blocks: [AnimaAdapterBlock]
    private let outProjWeight: MLXArray
    private let outProjBias: MLXArray
    private let normWeight: MLXArray

    /// Loads from a `WeightStore` whose keys have no prefix (e.g. converted `text_conditioner/`).
    public init(store: WeightStore, config: AnimaAdapterConfig = .default) throws {
        self.config = config
        self.embedWeight = try store.take("embed.weight", shape: [config.targetVocabSize, config.targetDim]).asType(.bfloat16)

        var loadedBlocks: [AnimaAdapterBlock] = []
        loadedBlocks.reserveCapacity(config.numLayers)
        for i in 0 ..< config.numLayers {
            loadedBlocks.append(
                try AnimaAdapterBlock(
                    store: store,
                    prefix: "blocks.\(i)",
                    sourceDim: config.sourceDim,
                    modelDim: config.modelDim,
                    numHeads: config.numAttentionHeads,
                    mlpRatio: config.mlpRatio
                )
            )
        }
        self.blocks = loadedBlocks
        self.outProjWeight = try store.take("out_proj.weight", shape: [config.targetDim, config.modelDim]).asType(.bfloat16)
        self.outProjBias = try store.take("out_proj.bias", shape: [config.targetDim]).asType(.bfloat16)
        self.normWeight = try store.take("norm.weight", shape: [config.targetDim]).asType(.bfloat16)
        try store.finish()
        self.loadedTensorCount = store.consumedCount
    }

    /// Loads from a combined ComfyUI Anima DiT checkpoint (`model.diffusion_model.llm_adapter.*`),
    /// extracting only the 118 adapter tensors.
    public convenience init(checkpointSafetensors url: URL, config: AnimaAdapterConfig = .default) throws {
        let allTensors = try loadArrays(url: url)
        var filtered: [String: MLXArray] = [:]
        for (key, value) in allTensors {
            if let mapped = Self.conditionerKey(key) {
                filtered[mapped] = value
            }
        }
        let store = WeightStore(tensors: filtered)
        try self.init(store: store, config: config)
    }

    /// Loads from a standalone `text_conditioner` safetensors file (unprefixed keys, e.g. converted layout).
    public convenience init(safetensors url: URL, config: AnimaAdapterConfig = .default) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
    }

    /// Strips `model.diffusion_model.llm_adapter.` or returns `nil` for non-adapter keys.
    public static func conditionerKey(_ key: String) -> String? {
        guard key.hasPrefix(AnimaConstants.adapterPrefix) else { return nil }
        return String(key.dropFirst(AnimaConstants.adapterPrefix.count))
    }

    public func callAsFunction(
        sourceHiddenStates: MLXArray,
        targetInputIds: MLXArray,
        targetAttentionMask: MLXArray? = nil,
        sourceAttentionMask: MLXArray? = nil,
        tap: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        var h = embedWeight[targetInputIds].asType(sourceHiddenStates.dtype)
        tap?("adapter_embed", h)

        let dtype = h.dtype
        let rope = adapterRopeTables(seqLen: h.dim(1), headDim: config.headDim, dtype: dtype)
        let sourceRope = adapterRopeTables(seqLen: sourceHiddenStates.dim(1), headDim: config.headDim, dtype: dtype)

        let targetMask = adapterAttentionMask(targetAttentionMask, dtype: dtype)
        let sourceMask = adapterAttentionMask(sourceAttentionMask, dtype: dtype)

        for (idx, block) in blocks.enumerated() {
            h = block(
                h,
                encoderHiddenStates: sourceHiddenStates,
                rope: rope,
                sourceRope: sourceRope,
                targetMask: targetMask,
                sourceMask: sourceMask
            )
            tap?("adapter_block_\(idx)", h)
        }

        h = MLXFast.rmsNorm(addMM(outProjBias, h, outProjWeight.transposed()), weight: normWeight, eps: 1e-6)

        if let targetAttentionMask {
            h = h * targetAttentionMask.asType(h.dtype).expandedDimensions(axis: -1)
        }

        let pad = config.minSequenceLength - h.dim(1)
        if pad > 0 {
            h = padded(h, widths: [IntOrPair(0), IntOrPair((0, pad)), IntOrPair(0)])
        }
        return h
    }
}
