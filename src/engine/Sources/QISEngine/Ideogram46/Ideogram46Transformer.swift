import Foundation
import MLX
import MLXNN

/// Ideogram 4.6 dev flow-matching transformer with reference-image conditioning (prequantized layout only).
///
/// Logical weight layout (what the engine reads; produced by `QISModelConverter` family `ideogram46`):
/// `input_proj`, `ref_latent_proj`, `llm_cond_norm`, `llm_cond_proj`, `t_embedding.mlp_in/out`, `adaln_proj`,
/// `embed_image_indicator`, `reference_latent_indicator`, `layers.N.{attention.qkv, attention.norm_q, attention.norm_k,
/// attention.o, attention_norm1/2, ffn_norm1/2, feed_forward.w1/w2/w3, adaln_modulation}`, `final_layer.{linear, adaln_modulation}`.
/// The upstream checkpoint stores `attention.to_q/to_k/to_v` and `attention.to_out.0`; the converter fuses them (rows [q; k; v])
/// and renames the output projection, exactly as the reference does in memory (`_fuse_diffusers_attention_keys`).
///
/// Sequence layout (batch 1): `[text tokens][reference tokens][output image tokens]`. The reference runs every projection over the
/// full packed length with masks; here each projection runs only over its own slice and the slices are concatenated. The masked
/// positions of the reference contribute exact zeros, so the sums are identical.
// ref: modeling_ideogram4_6.py:268-406 (`Ideogram4_6Transformer`)
public final class Ideogram46Transformer {
    public let config: Ideogram46Config

    private let inputProj: IdeogramLinear
    private let refLatentProj: IdeogramLinear
    private let llmCondNorm: IdeogramRMSNorm
    private let llmCondProj: IdeogramLinear
    private let tEmbedding: IdeogramEmbedScalar
    private let adalnProj: IdeogramLinear
    private let embedImageIndicatorWeight: MLXArray  // [2, embDim], computeDType
    private let referenceLatentIndicatorWeight: MLXArray  // [2, embDim], computeDType
    /// The dtype every activation and dense weight of the forward pass has (bfloat16 in production).
    public let computeDType: DType
    private let rotaryEmb: IdeogramMRoPE
    private let layers: [IdeogramTransformerBlock]
    private let finalLayer: IdeogramFinalLayer

    public init(quantizedStore: QuantizedWeightStore, config: Ideogram46Config = .default) throws {
        self.config = config
        self.computeDType = quantizedStore.computeDType
        let headDim = config.headDim

        self.inputProj = try IdeogramLinear(  // ref: modeling:282
            quantizedStore: quantizedStore, prefix: "input_proj",
            inFeatures: config.inChannels, outFeatures: config.embDim, bias: true
        )
        self.refLatentProj = try IdeogramLinear(  // ref: modeling:283
            quantizedStore: quantizedStore, prefix: "ref_latent_proj",
            inFeatures: config.refInChannels, outFeatures: config.embDim, bias: true
        )
        self.llmCondNorm = try IdeogramRMSNorm(  // ref: modeling:284 (eps 1e-6)
            quantizedStore: quantizedStore, key: "llm_cond_norm.weight", dim: config.llmFeaturesDim, eps: 1e-6
        )
        self.llmCondProj = try IdeogramLinear(  // ref: modeling:285
            quantizedStore: quantizedStore, prefix: "llm_cond_proj",
            inFeatures: config.llmFeaturesDim, outFeatures: config.embDim, bias: true
        )
        self.tEmbedding = try IdeogramEmbedScalar(  // ref: modeling:286 (input_range (0, 1))
            quantizedStore: quantizedStore, prefix: "t_embedding", dim: config.embDim, rangeMin: 0.0, rangeMax: 1.0
        )
        self.adalnProj = try IdeogramLinear(  // ref: modeling:287
            quantizedStore: quantizedStore, prefix: "adaln_proj",
            inFeatures: config.embDim, outFeatures: config.adalnDim, bias: true
        )
        self.embedImageIndicatorWeight = try quantizedStore.takeDense(  // ref: modeling:289
            "embed_image_indicator.weight", shape: [2, config.embDim]
        ).asType(quantizedStore.computeDType)
        self.referenceLatentIndicatorWeight = try quantizedStore.takeDense(  // ref: modeling:290
            "reference_latent_indicator.weight", shape: [2, config.embDim]
        ).asType(quantizedStore.computeDType)
        self.rotaryEmb = IdeogramMRoPE(  // ref: modeling:292-296
            headDim: headDim,
            base: config.ropeTheta,
            mropeSection: config.mropeSection,
            inverseFrequencies: Self.float32InverseFrequencies(base: config.ropeTheta, dim: headDim)
        )

        var loaded: [IdeogramTransformerBlock] = []
        loaded.reserveCapacity(config.numLayers)
        for i in 0 ..< config.numLayers {
            loaded.append(
                try IdeogramTransformerBlock(
                    quantizedStore: quantizedStore,
                    prefix: "layers.\(i)",
                    hiddenSize: config.embDim,
                    intermediateSize: config.intermediateSize,
                    numHeads: config.numHeads,
                    normEps: config.normEps,
                    adalnDim: config.adalnDim
                )
            )
        }
        self.layers = loaded
        self.finalLayer = try IdeogramFinalLayer(  // ref: modeling:311-315
            quantizedStore: quantizedStore,
            prefix: "final_layer",
            hiddenSize: config.embDim,
            outChannels: config.inChannels,
            adalnDim: config.adalnDim
        )
    }

    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Ideogram46Config = .default,
        computeDType: DType? = nil
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in computeDType ?? .bfloat16 },
            computeDType: computeDType
        )
        try self.init(quantizedStore: store, config: config)
        try store.finish()
    }

    /// `1.0 / (base ** (torch.arange(0, dim, 2, dtype=float32) / dim))` evaluated in float32: the power is rounded to float32 and the
    /// reciprocal is a float32 division. Rounding the reciprocal once from double precision instead moves 34 of the 128 frequencies by one
    /// float32 ulp, which is up to 4e-3 rad at the image positions (65536 + n).
    // ref: modeling_ideogram4_6.py:75-77 (the table stays float32: pipeline_ideogram4_6.py:239-242)
    static func float32InverseFrequencies(base: Int, dim: Int) -> MLXArray {
        let values = stride(from: 0, to: dim, by: 2).map { k -> Float in
            let power = Float(Foundation.pow(Double(base), Double(Float(k) / Float(dim))))
            return Float(1.0) / power
        }
        return MLXArray(values)
    }

    /// Velocity prediction.
    ///
    /// - `llmFeatures`: `(B, Lt, llmFeaturesDim)` features of the text positions `0 ..< Lt`.
    /// - `x`: `(B, Ni, inChannels)` noise tokens of the last `Ni` positions.
    /// - `refLatents`: `(B, Nr, refInChannels)` reference tokens of positions `Lt ..< Lt + Nr` (`Nr` may be 0).
    /// - `t`: `(B,)` flow-matching time in [0, 1].
    /// - `positionIds`: `(B, L, 3)`, `segmentIds`: `(B, L)`, `indicator`: `(B, L)` with `L = Lt + Nr + Ni`.
    /// - `segmentMask`: when false, no attention mask is built (a single segment attends everywhere: the all-zero mask of the reference).
    /// Returns `(B, L, inChannels)` float32; only positions with `indicator == 2` are meaningful.
    public func callAsFunction(
        llmFeatures: MLXArray,
        x: MLXArray,
        refLatents: MLXArray?,
        t: MLXArray,
        positionIds: MLXArray,
        segmentIds: MLXArray,
        indicator: MLXArray,
        useSegmentMask: Bool = true
    ) -> MLXArray {
        forwardWithTrace(
            llmFeatures: llmFeatures, x: x, refLatents: refLatents, t: t,
            positionIds: positionIds, segmentIds: segmentIds, indicator: indicator,
            useSegmentMask: useSegmentMask, recordLayers: []
        ).output
    }

    public func forwardWithTrace(
        llmFeatures: MLXArray,
        x: MLXArray,
        refLatents: MLXArray?,
        t: MLXArray,
        positionIds: MLXArray,
        segmentIds: MLXArray,
        indicator: MLXArray,
        useSegmentMask: Bool = true,
        recordLayers: Set<Int>
    ) -> Ideogram46TransformerTrace {
        let prepared = prepare(
            llmFeatures: llmFeatures, x: x, refLatents: refLatents, t: t,
            positionIds: positionIds, segmentIds: segmentIds, indicator: indicator, useSegmentMask: useSegmentMask
        )
        var h = prepared.hidden
        var recorded: [Int: MLXArray] = [:]
        for idx in 0 ..< layers.count {  // ref: modeling:402-403
            h = applyBlock(idx, h, prepared)
            if recordLayers.contains(idx) {
                eval(h)
                recorded[idx] = h
            }
        }
        return Ideogram46TransformerTrace(layers: recorded, output: finish(h, prepared))
    }

    /// Everything the blocks share: the embedded sequence (the input of block 0), the attention mask, the rotary tables and the
    /// time-conditioning vector.
    struct Prepared {
        let hidden: MLXArray
        let segmentMask: MLXArray?
        let cos: MLXArray
        let sin: MLXArray
        let adalnInput: MLXArray
    }

    /// The embedding stage, `llm_cond_proj` / `ref_latent_proj` / `input_proj` and the indicator embeddings, up to the input of block 0.
    func prepare(
        llmFeatures: MLXArray,
        x: MLXArray,
        refLatents: MLXArray?,
        t: MLXArray,
        positionIds: MLXArray,
        segmentIds: MLXArray,
        indicator: MLXArray,
        useSegmentMask: Bool
    ) -> Prepared {
        precondition(x.dim(2) == config.inChannels, "x has \(x.dim(2)) channels, expected \(config.inChannels)")  // ref: modeling:350
        let batch = x.dim(0)
        let numText = llmFeatures.dim(1)
        let numImage = x.dim(1)
        let numRef = refLatents?.dim(1) ?? 0
        let seqLen = numText + numRef + numImage
        precondition(indicator.dim(1) == seqLen && positionIds.dim(1) == seqLen && segmentIds.dim(1) == seqLen,
                     "indicator/position/segment length must equal text + reference + image tokens (\(seqLen))")

        // ref: modeling:352-360 (everything runs in the parameter dtype)
        let dt = computeDType
        let xB = x.asType(dt)
        let tB = t.asType(dt)
        let llmB = llmFeatures.asType(dt)

        // ref: modeling:362-367
        let ind = indicator.asType(.int32)
        let llmTokenMask = (ind[0..., 0 ..< numText] .== Ideogram46Constants.llmTokenIndicator).asType(dt).expandedDimensions(axis: -1)
        let outputImageMaskAll = (ind .== Ideogram46Constants.outputImageIndicator).asType(dt).expandedDimensions(axis: -1)
        let outputImageMask = outputImageMaskAll[0..., (numText + numRef)...]
        // ref: modeling:369-374
        var parts: [MLXArray] = []
        parts.reserveCapacity(3)

        // ref: modeling:376-381
        var tCond = tEmbedding(tB)
        if tB.ndim == 1 {
            tCond = tCond.expandedDimensions(axis: 1)
        }
        let adalnInput = silu(adalnProj(tCond))

        // ref: modeling:383-384
        let llmN = llmCondNorm(llmB * llmTokenMask)
        parts.append(llmCondProj(llmN) * llmTokenMask)

        // ref: modeling:371,374 (ref latents masked by indicator 5, then ref_latent_proj, masked again)
        if let refLatents, numRef > 0 {
            let refMask = (ind[0..., numText ..< (numText + numRef)] .== Ideogram46Constants.inputImageLatentIndicator)
                .asType(dt).expandedDimensions(axis: -1)
            parts.append(refLatentProj(refLatents.asType(dt) * refMask) * refMask)
        }

        // ref: modeling:370,373
        parts.append(inputProj(xB * outputImageMask) * outputImageMask)

        // ref: modeling:386 (h = x + llm + ref; the slices are disjoint, the reference's other terms are exact zeros there)
        var h = parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)

        // ref: modeling:388-396
        h = h + embedImageIndicatorWeight[(ind .== Ideogram46Constants.outputImageIndicator).asType(.int32)]
        h = h + referenceLatentIndicatorWeight[(ind .== Ideogram46Constants.inputImageLatentIndicator).asType(.int32)]

        // ref: modeling:398-400
        let (cosRaw, sinRaw) = rotaryEmb(positionIds)
        let cosVal = cosRaw.asType(h.dtype)
        let sinVal = sinRaw.asType(h.dtype)

        // ref: attention in modeling:~205 (block-diagonal mask from segment ids; True = attend)
        let segmentMask: MLXArray?
        if useSegmentMask {
            let same = segmentIds.expandedDimensions(axis: 2) .== segmentIds.expandedDimensions(axis: 1)
            segmentMask = which(
                same.expandedDimensions(axis: 1),
                MLXArray.zeros([batch, 1, seqLen, seqLen], dtype: .float32),
                MLXArray.full([batch, 1, seqLen, seqLen], values: MLXArray(-Float.infinity, dtype: .float32))
            )
        } else {
            segmentMask = nil
        }
        return Prepared(hidden: h, segmentMask: segmentMask, cos: cosVal, sin: sinVal, adalnInput: adalnInput)
    }

    /// One transformer block.
    func applyBlock(_ index: Int, _ h: MLXArray, _ prepared: Prepared) -> MLXArray {
        layers[index](h, segmentMask: prepared.segmentMask, cos: prepared.cos, sin: prepared.sin, adalnInput: prepared.adalnInput)
    }

    /// The final layer, in float32.
    func finish(_ h: MLXArray, _ prepared: Prepared) -> MLXArray {
        finalLayer(h, c: prepared.adalnInput).asType(.float32)  // ref: modeling:405-406
    }
}

/// Per-block outputs captured for parity checks.
public struct Ideogram46TransformerTrace {
    public let layers: [Int: MLXArray]
    public let output: MLXArray
}
