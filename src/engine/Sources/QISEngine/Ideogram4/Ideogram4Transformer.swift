import Foundation
import MLX
import MLXNN

/// Trace captured during `Ideogram4Transformer.forwardWithTrace(...)` for parity verification.
public struct Ideogram4TransformerTrace {
    public let layers: [Int: MLXArray]
    public let output: MLXArray
}

/// Ideogram 4 FP8 transformer (used for both conditional and unconditional branches),
/// matching `mflux/models/ideogram4/model/ideogram4_transformer/transformer.py`.
public final class Ideogram4Transformer {
    public let config: Ideogram4Config

    private let inputProj: Ideogram4Linear
    private let llmCondNorm: Ideogram4RMSNorm
    private let llmCondProj: Ideogram4Linear
    private let tEmbedding: Ideogram4EmbedScalar
    private let adalnProj: Ideogram4Linear
    private let embedImageIndicatorWeight: MLXArray  // [2, embDim], bf16
    private let rotaryEmb: Ideogram4MRoPE
    private let layers: [Ideogram4TransformerBlock]
    private let finalLayer: Ideogram4FinalLayer

    public init(store: WeightStore, config: Ideogram4Config = .default) throws {
        self.config = config
        let headDim = config.embDim / config.numHeads

        self.inputProj = try Ideogram4Linear(
            store: store, prefix: "input_proj",
            inFeatures: config.inChannels, outFeatures: config.embDim, bias: true
        )
        self.llmCondNorm = try Ideogram4RMSNorm(
            store: store, key: "llm_cond_norm.weight", dim: config.llmFeaturesDim, eps: 1e-6
        )
        self.llmCondProj = try Ideogram4Linear(
            store: store, prefix: "llm_cond_proj",
            inFeatures: config.llmFeaturesDim, outFeatures: config.embDim, bias: true
        )
        self.tEmbedding = try Ideogram4EmbedScalar(
            store: store, prefix: "t_embedding", dim: config.embDim, rangeMin: 0.0, rangeMax: 1.0
        )
        self.adalnProj = try Ideogram4Linear(
            store: store, prefix: "adaln_proj",
            inFeatures: config.embDim, outFeatures: config.adalnDim, bias: true
        )
        self.embedImageIndicatorWeight = try store.take(
            "embed_image_indicator.weight", shape: [2, config.embDim]
        ).asType(.bfloat16)
        self.rotaryEmb = Ideogram4MRoPE(
            headDim: headDim,
            base: config.ropeTheta,
            mropeSection: config.mropeSection
        )

        var loadedLayers: [Ideogram4TransformerBlock] = []
        loadedLayers.reserveCapacity(config.numLayers)
        for i in 0 ..< config.numLayers {
            loadedLayers.append(
                try Ideogram4TransformerBlock(
                    store: store,
                    prefix: "layers.\(i)",
                    hiddenSize: config.embDim,
                    intermediateSize: config.intermediateSize,
                    numHeads: config.numHeads,
                    normEps: config.normEps,
                    adalnDim: config.adalnDim
                )
            )
        }
        self.layers = loadedLayers
        self.finalLayer = try Ideogram4FinalLayer(
            store: store,
            prefix: "final_layer",
            hiddenSize: config.embDim,
            outChannels: config.inChannels,
            adalnDim: config.adalnDim
        )
    }

    public convenience init(safetensors url: URL, config: Ideogram4Config = .default) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
        try store.finish()
    }

    public init(quantizedStore: QuantizedWeightStore, config: Ideogram4Config = .default) throws {
        self.config = config
        let headDim = config.embDim / config.numHeads

        self.inputProj = try Ideogram4Linear(
            quantizedStore: quantizedStore, prefix: "input_proj",
            inFeatures: config.inChannels, outFeatures: config.embDim, bias: true
        )
        self.llmCondNorm = try Ideogram4RMSNorm(
            quantizedStore: quantizedStore, key: "llm_cond_norm.weight", dim: config.llmFeaturesDim, eps: 1e-6
        )
        self.llmCondProj = try Ideogram4Linear(
            quantizedStore: quantizedStore, prefix: "llm_cond_proj",
            inFeatures: config.llmFeaturesDim, outFeatures: config.embDim, bias: true
        )
        self.tEmbedding = try Ideogram4EmbedScalar(
            quantizedStore: quantizedStore, prefix: "t_embedding", dim: config.embDim, rangeMin: 0.0, rangeMax: 1.0
        )
        self.adalnProj = try Ideogram4Linear(
            quantizedStore: quantizedStore, prefix: "adaln_proj",
            inFeatures: config.embDim, outFeatures: config.adalnDim, bias: true
        )
        self.embedImageIndicatorWeight = try quantizedStore.takeDense(
            "embed_image_indicator.weight", shape: [2, config.embDim]
        ).asType(.bfloat16)
        self.rotaryEmb = Ideogram4MRoPE(
            headDim: headDim,
            base: config.ropeTheta,
            mropeSection: config.mropeSection
        )

        var loadedLayers: [Ideogram4TransformerBlock] = []
        loadedLayers.reserveCapacity(config.numLayers)
        for i in 0 ..< config.numLayers {
            loadedLayers.append(
                try Ideogram4TransformerBlock(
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
        self.layers = loadedLayers
        self.finalLayer = try Ideogram4FinalLayer(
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
        config: Ideogram4Config = .default
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in .bfloat16 }
        )
        try self.init(quantizedStore: store, config: config)
        try store.finish()
    }

    public func callAsFunction(
        llmFeatures: MLXArray,
        x: MLXArray,
        t: MLXArray,
        positionIds: MLXArray,
        segmentIds: MLXArray,
        indicator: MLXArray
    ) -> MLXArray {
        forwardWithTrace(
            llmFeatures: llmFeatures,
            x: x,
            t: t,
            positionIds: positionIds,
            segmentIds: segmentIds,
            indicator: indicator,
            recordLayers: []
        ).output
    }

    public func forwardWithTrace(
        llmFeatures: MLXArray,
        x: MLXArray,
        t: MLXArray,
        positionIds: MLXArray,
        segmentIds: MLXArray,
        indicator: MLXArray,
        recordLayers: Set<Int>
    ) -> Ideogram4TransformerTrace {
        precondition(x.dim(2) == config.inChannels, "x has \(x.dim(2)) channels, expected \(config.inChannels)")

        let batch = x.dim(0)
        let seqLen = x.dim(1)

        var xBF16 = x.asType(.bfloat16)
        let tBF16 = t.asType(.bfloat16)
        var llmBF16 = llmFeatures.asType(.bfloat16)

        let llmTokenMask = (indicator .== 3).asType(xBF16.dtype).expandedDimensions(axis: -1)
        let outputImageMask = (indicator .== 2).asType(xBF16.dtype).expandedDimensions(axis: -1)

        llmBF16 = llmBF16 * llmTokenMask
        xBF16 = xBF16 * outputImageMask
        xBF16 = inputProj(xBF16) * outputImageMask

        var tCond = tEmbedding(tBF16)
        if tBF16.ndim == 1 {
            tCond = tCond.expandedDimensions(axis: 1)
        }
        let adalnInput = silu(adalnProj(tCond))

        llmBF16 = llmCondNorm(llmBF16)
        llmBF16 = llmCondProj(llmBF16) * llmTokenMask
        var h = xBF16 + llmBF16
        h = h + embedImageIndicatorWeight[(indicator .== 2).asType(.int32)]

        let (cosRaw, sinRaw) = rotaryEmb(positionIds)
        let cosVal = cosRaw.asType(h.dtype)
        let sinVal = sinRaw.asType(h.dtype)

        let sameSegment = segmentIds.expandedDimensions(axis: 2) .== segmentIds.expandedDimensions(axis: 1)
        let segmentMask = which(
            sameSegment.expandedDimensions(axis: 1),
            MLXArray.zeros([batch, 1, seqLen, seqLen], dtype: .float32),
            MLXArray.full([batch, 1, seqLen, seqLen], values: MLXArray(-Float.infinity, dtype: .float32))
        )

        var recorded: [Int: MLXArray] = [:]
        for (idx, layer) in layers.enumerated() {
            h = layer(
                h,
                segmentMask: segmentMask,
                cos: cosVal,
                sin: sinVal,
                adalnInput: adalnInput
            )
            if recordLayers.contains(idx) {
                eval(h)
                recorded[idx] = h
            }
        }
        let output = finalLayer(h, c: adalnInput).asType(.float32)
        return Ideogram4TransformerTrace(layers: recorded, output: output)
    }
}
