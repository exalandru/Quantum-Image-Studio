import Foundation
import MLX
import MLXNN

/// Configuration for the Qwen3-VL vision encoder (`model.visual.*`), matching
/// `text_encoder/config.json` (`vision_config`) and `src/server/qds/qwen21/conditioner.py`.
public struct Qwen3VLVisionConfig: Sendable, Equatable {
    public let patchSize: Int
    public let temporalPatchSize: Int
    public let inChannels: Int
    public let hiddenSize: Int
    public let numHeads: Int
    public let intermediateSize: Int
    public let depth: Int
    public let spatialMergeSize: Int
    public let numPositionEmbeddings: Int
    public let outHiddenSize: Int
    public let deepstackVisualIndexes: [Int]
    public let eps: Float
    public let preserveInputDType: Bool
    public let useReferenceActivations: Bool

    public var headDim: Int { hiddenSize / numHeads }
    public var numGridPerSide: Int { Int(Double(numPositionEmbeddings).squareRoot()) }
    public var spatialMergeUnit: Int { spatialMergeSize * spatialMergeSize }

    public init(
        patchSize: Int = 16,
        temporalPatchSize: Int = 2,
        inChannels: Int = 3,
        hiddenSize: Int = 1152,
        numHeads: Int = 16,
        intermediateSize: Int = 4304,
        depth: Int = 27,
        spatialMergeSize: Int = 2,
        numPositionEmbeddings: Int = 2304,
        outHiddenSize: Int = 4096,
        deepstackVisualIndexes: [Int] = [8, 16, 24],
        eps: Float = 1e-6,
        preserveInputDType: Bool = false,
        useReferenceActivations: Bool = false
    ) {
        self.patchSize = patchSize
        self.temporalPatchSize = temporalPatchSize
        self.inChannels = inChannels
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.intermediateSize = intermediateSize
        self.depth = depth
        self.spatialMergeSize = spatialMergeSize
        self.numPositionEmbeddings = numPositionEmbeddings
        self.outHiddenSize = outHiddenSize
        self.deepstackVisualIndexes = deepstackVisualIndexes
        self.eps = eps
        self.preserveInputDType = preserveInputDType
        self.useReferenceActivations = useReferenceActivations
    }

    public static let qwen21 = Qwen3VLVisionConfig()

    public static let fibo2 = Qwen3VLVisionConfig(
        patchSize: 16,
        temporalPatchSize: 2,
        inChannels: 3,
        hiddenSize: 1024,
        numHeads: 16,
        intermediateSize: 4096,
        depth: 24,
        spatialMergeSize: 2,
        numPositionEmbeddings: 2304,
        outHiddenSize: 2560,
        deepstackVisualIndexes: [5, 11, 17],
        eps: 1e-6,
        preserveInputDType: true,
        useReferenceActivations: true
    )
}

// MARK: - Vision Building Blocks

private func geluPytorchTanh(_ x: MLXArray) -> MLXArray {
    let c = Float(sqrt(2.0 / Double.pi))
    let half = Float(0.5)
    let one = Float(1.0)
    let coeff = Float(0.044715)
    return half * x * (one + tanh(c * (x + coeff * x * x * x)))
}

private func geluReferenceTanh(_ x: MLXArray) -> MLXArray {
    geluPytorchTanh(x.asType(.float32)).asType(x.dtype)
}

private func geluReferenceExact(_ x: MLXArray) -> MLXArray {
    gelu(x.asType(.float32)).asType(x.dtype)
}

private final class VisionLayerNorm {
    let weight: MLXArray
    let bias: MLXArray
    let eps: Float

    init(weight: MLXArray, bias: MLXArray, eps: Float = 1e-6) {
        self.weight = weight
        self.bias = bias
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
    }
}

private final class VisionLinear {
    private enum Storage {
        case dense(weight: MLXArray, bias: MLXArray)
        case quantized(QuantizedLinear)
    }

    private let storage: Storage

    init(store: WeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        let w = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures]).asType(.bfloat16)
        let b = try store.take("\(prefix).bias", shape: [outFeatures]).asType(.bfloat16)
        self.storage = .dense(weight: w, bias: b)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, inFeatures: Int, outFeatures: Int) throws {
        let q = try quantizedStore.takeLinear(prefix, inFeatures: inFeatures, outFeatures: outFeatures, hasBias: true)
        self.storage = .quantized(q)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch storage {
        case .dense(let weight, let bias):
            return addMM(bias, x, weight.transposed())
        case .quantized(let q):
            return q(x)
        }
    }
}

private final class Qwen3VLVisionPatchEmbed {
    let patchSize: Int
    let temporalPatchSize: Int
    let inChannels: Int
    let embedDim: Int
    let weight: MLXArray  // [embedDim, temporalPatchSize, patchSize, patchSize, inChannels], bf16
    let bias: MLXArray    // [embedDim], bf16

    init(store: WeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.patchSize = config.patchSize
        self.temporalPatchSize = config.temporalPatchSize
        self.inChannels = config.inChannels
        self.embedDim = config.hiddenSize
        // Checkpoint stores PyTorch Conv3d [out, in, kt, kh, kw]; MLX conv3d expects [out, kt, kh, kw, in].
        let rawWeight = try store.take(
            "\(prefix).proj.weight",
            shape: [config.hiddenSize, config.inChannels, config.temporalPatchSize, config.patchSize, config.patchSize]
        ).asType(.bfloat16)
        self.weight = rawWeight.transposed(0, 2, 3, 4, 1)
        self.bias = try store.take("\(prefix).proj.bias", shape: [config.hiddenSize]).asType(.bfloat16)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.patchSize = config.patchSize
        self.temporalPatchSize = config.temporalPatchSize
        self.inChannels = config.inChannels
        self.embedDim = config.hiddenSize
        let rawWeight = try quantizedStore.takeDense(
            "\(prefix).proj.weight",
            shape: [config.hiddenSize, config.inChannels, config.temporalPatchSize, config.patchSize, config.patchSize]
        ).asType(.bfloat16)
        self.weight = rawWeight.transposed(0, 2, 3, 4, 1)
        self.bias = try quantizedStore.takeDense("\(prefix).proj.bias", shape: [config.hiddenSize]).asType(.bfloat16)
    }

    func callAsFunction(_ hiddenStates: MLXArray) -> MLXArray {
        let seqLen = hiddenStates.dim(0)
        let reshaped = hiddenStates.reshaped(seqLen, inChannels, temporalPatchSize, patchSize, patchSize)
            .transposed(0, 2, 3, 4, 1)
        let w = weight.dtype == reshaped.dtype ? weight : weight.asType(reshaped.dtype)
        let b = bias.dtype == reshaped.dtype ? bias : bias.asType(reshaped.dtype)
        let conv = conv3d(
            reshaped,
            w,
            stride: [temporalPatchSize, patchSize, patchSize],
            padding: [0, 0, 0]
        )
        return (conv + b).reshaped(seqLen, embedDim)
    }
}

private final class Qwen3VLVisionAttention {
    let dim: Int
    let numHeads: Int
    let headDim: Int
    let scaling: Float
    let preserveInputDType: Bool
    let qkv: VisionLinear
    let proj: VisionLinear

    init(store: WeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.dim = config.hiddenSize
        self.numHeads = config.numHeads
        self.headDim = config.headDim
        self.scaling = 1.0 / Float(config.headDim).squareRoot()
        self.preserveInputDType = config.preserveInputDType
        self.qkv = try VisionLinear(store: store, prefix: "\(prefix).qkv", inFeatures: dim, outFeatures: dim * 3)
        self.proj = try VisionLinear(store: store, prefix: "\(prefix).proj", inFeatures: dim, outFeatures: dim)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.dim = config.hiddenSize
        self.numHeads = config.numHeads
        self.headDim = config.headDim
        self.scaling = 1.0 / Float(config.headDim).squareRoot()
        self.preserveInputDType = config.preserveInputDType
        self.qkv = try VisionLinear(quantizedStore: quantizedStore, prefix: "\(prefix).qkv", inFeatures: dim, outFeatures: dim * 3)
        self.proj = try VisionLinear(quantizedStore: quantizedStore, prefix: "\(prefix).proj", inFeatures: dim, outFeatures: dim)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        chunkLengths: [Int],
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let seqLen = hiddenStates.dim(0)
        let qkvOut = qkv(hiddenStates)
            .reshaped(seqLen, 3, numHeads, headDim)
            .transposed(1, 0, 2, 3)
        var q = qkvOut[0]
        var k = qkvOut[1]
        let v = qkvOut[2]

        let cosExp = cos.expandedDimensions(axis: 1)  // [S, 1, headDim]
        let sinExp = sin.expandedDimensions(axis: 1)
        q = (q * cosExp) + (Self.rotateHalf(q) * sinExp)
        k = (k * cosExp) + (Self.rotateHalf(k) * sinExp)
        if preserveInputDType {
            q = q.asType(v.dtype)
            k = k.asType(v.dtype)
        }

        let attnOut: MLXArray
        if chunkLengths.count > 1 {
            var chunks: [MLXArray] = []
            chunks.reserveCapacity(chunkLengths.count)
            var offset = 0
            for length in chunkLengths {
                let end = offset + length
                let qChunk = q[offset ..< end].transposed(1, 0, 2).expandedDimensions(axis: 0)
                let kChunk = k[offset ..< end].transposed(1, 0, 2).expandedDimensions(axis: 0)
                let vChunk = v[offset ..< end].transposed(1, 0, 2).expandedDimensions(axis: 0)
                let outChunk = MLXFast.scaledDotProductAttention(
                    queries: qChunk,
                    keys: kChunk,
                    values: vChunk,
                    scale: scaling,
                    mask: .none
                ).squeezed(axis: 0).transposed(1, 0, 2)
                chunks.append(outChunk)
                offset = end
            }
            attnOut = concatenated(chunks, axis: 0)
        } else {
            let qB = q.transposed(1, 0, 2).expandedDimensions(axis: 0)
            let kB = k.transposed(1, 0, 2).expandedDimensions(axis: 0)
            let vB = v.transposed(1, 0, 2).expandedDimensions(axis: 0)
            attnOut = MLXFast.scaledDotProductAttention(
                queries: qB,
                keys: kB,
                values: vB,
                scale: scaling,
                mask: .none
            ).squeezed(axis: 0).transposed(1, 0, 2)
        }

        return proj(attnOut.reshaped(seqLen, dim))
    }

    private static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        let x1 = x[.ellipsis, 0 ..< half]
        let x2 = x[.ellipsis, half...]
        return concatenated([-x2, x1], axis: -1)
    }
}

private final class Qwen3VLVisionMLP {
    let linearFc1: VisionLinear
    let linearFc2: VisionLinear
    let useReferenceActivations: Bool

    init(store: WeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.useReferenceActivations = config.useReferenceActivations
        self.linearFc1 = try VisionLinear(
            store: store,
            prefix: "\(prefix).linear_fc1",
            inFeatures: config.hiddenSize,
            outFeatures: config.intermediateSize
        )
        self.linearFc2 = try VisionLinear(
            store: store,
            prefix: "\(prefix).linear_fc2",
            inFeatures: config.intermediateSize,
            outFeatures: config.hiddenSize
        )
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.useReferenceActivations = config.useReferenceActivations
        self.linearFc1 = try VisionLinear(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).linear_fc1",
            inFeatures: config.hiddenSize,
            outFeatures: config.intermediateSize
        )
        self.linearFc2 = try VisionLinear(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).linear_fc2",
            inFeatures: config.intermediateSize,
            outFeatures: config.hiddenSize
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = linearFc1(x)
        return linearFc2(useReferenceActivations ? geluReferenceTanh(h) : geluPytorchTanh(h))
    }
}

private final class Qwen3VLVisionBlock {
    let norm1: VisionLayerNorm
    let norm2: VisionLayerNorm
    let attn: Qwen3VLVisionAttention
    let mlp: Qwen3VLVisionMLP

    init(store: WeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.norm1 = VisionLayerNorm(
            weight: try store.take("\(prefix).norm1.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            bias: try store.take("\(prefix).norm1.bias", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.eps
        )
        self.norm2 = VisionLayerNorm(
            weight: try store.take("\(prefix).norm2.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            bias: try store.take("\(prefix).norm2.bias", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.eps
        )
        self.attn = try Qwen3VLVisionAttention(store: store, prefix: "\(prefix).attn", config: config)
        self.mlp = try Qwen3VLVisionMLP(store: store, prefix: "\(prefix).mlp", config: config)
    }

    init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3VLVisionConfig) throws {
        self.norm1 = VisionLayerNorm(
            weight: try quantizedStore.takeDense("\(prefix).norm1.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            bias: try quantizedStore.takeDense("\(prefix).norm1.bias", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.eps
        )
        self.norm2 = VisionLayerNorm(
            weight: try quantizedStore.takeDense("\(prefix).norm2.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            bias: try quantizedStore.takeDense("\(prefix).norm2.bias", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.eps
        )
        self.attn = try Qwen3VLVisionAttention(quantizedStore: quantizedStore, prefix: "\(prefix).attn", config: config)
        self.mlp = try Qwen3VLVisionMLP(quantizedStore: quantizedStore, prefix: "\(prefix).mlp", config: config)
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        chunkLengths: [Int],
        cos: MLXArray,
        sin: MLXArray
    ) -> MLXArray {
        let h = hiddenStates + attn(norm1(hiddenStates), chunkLengths: chunkLengths, cos: cos, sin: sin)
        return h + mlp(norm2(h))
    }
}

private final class Qwen3VLVisionPatchMerger {
    let mergedHiddenSize: Int
    let usePostshuffleNorm: Bool
    let useReferenceActivations: Bool
    let norm: VisionLayerNorm
    let linearFc1: VisionLinear
    let linearFc2: VisionLinear

    init(
        store: WeightStore,
        prefix: String,
        config: Qwen3VLVisionConfig,
        usePostshuffleNorm: Bool
    ) throws {
        self.mergedHiddenSize = config.hiddenSize * config.spatialMergeUnit
        self.usePostshuffleNorm = usePostshuffleNorm
        self.useReferenceActivations = config.useReferenceActivations
        let normDim = usePostshuffleNorm ? mergedHiddenSize : config.hiddenSize
        self.norm = VisionLayerNorm(
            weight: try store.take("\(prefix).norm.weight", shape: [normDim]).asType(.bfloat16),
            bias: try store.take("\(prefix).norm.bias", shape: [normDim]).asType(.bfloat16),
            eps: config.eps
        )
        self.linearFc1 = try VisionLinear(
            store: store,
            prefix: "\(prefix).linear_fc1",
            inFeatures: mergedHiddenSize,
            outFeatures: mergedHiddenSize
        )
        self.linearFc2 = try VisionLinear(
            store: store,
            prefix: "\(prefix).linear_fc2",
            inFeatures: mergedHiddenSize,
            outFeatures: config.outHiddenSize
        )
    }

    init(
        quantizedStore: QuantizedWeightStore,
        prefix: String,
        config: Qwen3VLVisionConfig,
        usePostshuffleNorm: Bool
    ) throws {
        self.mergedHiddenSize = config.hiddenSize * config.spatialMergeUnit
        self.usePostshuffleNorm = usePostshuffleNorm
        self.useReferenceActivations = config.useReferenceActivations
        let normDim = usePostshuffleNorm ? mergedHiddenSize : config.hiddenSize
        self.norm = VisionLayerNorm(
            weight: try quantizedStore.takeDense("\(prefix).norm.weight", shape: [normDim]).asType(.bfloat16),
            bias: try quantizedStore.takeDense("\(prefix).norm.bias", shape: [normDim]).asType(.bfloat16),
            eps: config.eps
        )
        self.linearFc1 = try VisionLinear(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).linear_fc1",
            inFeatures: mergedHiddenSize,
            outFeatures: mergedHiddenSize
        )
        self.linearFc2 = try VisionLinear(
            quantizedStore: quantizedStore,
            prefix: "\(prefix).linear_fc2",
            inFeatures: mergedHiddenSize,
            outFeatures: config.outHiddenSize
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h: MLXArray
        if usePostshuffleNorm {
            h = norm(x.reshaped(-1, mergedHiddenSize)).reshaped(-1, mergedHiddenSize)
        } else {
            h = norm(x).reshaped(-1, mergedHiddenSize)
        }
        let fc1Out = linearFc1(h)
        return linearFc2(useReferenceActivations ? geluReferenceExact(fc1Out) : geluPytorchTanh(fc1Out))
    }
}

// MARK: - Qwen3VLVisionModel

/// Native MLX-Swift port of `Qwen3VLVisionModel` (`mflux/models/common_models/qwen3_vl/qwen3_vl_vision_model.py`
/// and `src/server/qds/qwen21/conditioner.py`).
public final class Qwen3VLVisionModel {
    public let config: Qwen3VLVisionConfig
    private let patchEmbed: Qwen3VLVisionPatchEmbed
    private let posEmbedWeight: MLXArray  // [numPositionEmbeddings, hiddenSize], bf16
    private let invFreq: MLXArray         // [headDim / 4], float32
    private let blocks: [Qwen3VLVisionBlock]
    private let merger: Qwen3VLVisionPatchMerger
    private let deepstackMergers: [Qwen3VLVisionPatchMerger]

    public init(store: WeightStore, prefix: String, config: Qwen3VLVisionConfig = .qwen21) throws {
        self.config = config
        self.patchEmbed = try Qwen3VLVisionPatchEmbed(store: store, prefix: "\(prefix)patch_embed", config: config)
        self.posEmbedWeight = try store.take(
            "\(prefix)pos_embed.weight",
            shape: [config.numPositionEmbeddings, config.hiddenSize]
        ).asType(.bfloat16)
        self.invFreq = ropeInverseFrequencies(base: 10_000.0, dim: config.headDim / 2)

        var loadedBlocks: [Qwen3VLVisionBlock] = []
        loadedBlocks.reserveCapacity(config.depth)
        for i in 0 ..< config.depth {
            loadedBlocks.append(try Qwen3VLVisionBlock(store: store, prefix: "\(prefix)blocks.\(i)", config: config))
        }
        self.blocks = loadedBlocks
        self.merger = try Qwen3VLVisionPatchMerger(
            store: store,
            prefix: "\(prefix)merger",
            config: config,
            usePostshuffleNorm: false
        )
        var dsMergers: [Qwen3VLVisionPatchMerger] = []
        dsMergers.reserveCapacity(config.deepstackVisualIndexes.count)
        for i in 0 ..< config.deepstackVisualIndexes.count {
            dsMergers.append(
                try Qwen3VLVisionPatchMerger(
                    store: store,
                    prefix: "\(prefix)deepstack_merger_list.\(i)",
                    config: config,
                    usePostshuffleNorm: true
                )
            )
        }
        self.deepstackMergers = dsMergers
    }

    public init(quantizedStore: QuantizedWeightStore, prefix: String, config: Qwen3VLVisionConfig = .qwen21) throws {
        self.config = config
        self.patchEmbed = try Qwen3VLVisionPatchEmbed(quantizedStore: quantizedStore, prefix: "\(prefix)patch_embed", config: config)
        self.posEmbedWeight = try quantizedStore.takeDense(
            "\(prefix)pos_embed.weight",
            shape: [config.numPositionEmbeddings, config.hiddenSize]
        ).asType(.bfloat16)
        self.invFreq = ropeInverseFrequencies(base: 10_000.0, dim: config.headDim / 2)

        var loadedBlocks: [Qwen3VLVisionBlock] = []
        loadedBlocks.reserveCapacity(config.depth)
        for i in 0 ..< config.depth {
            loadedBlocks.append(
                try Qwen3VLVisionBlock(quantizedStore: quantizedStore, prefix: "\(prefix)blocks.\(i)", config: config)
            )
        }
        self.blocks = loadedBlocks
        self.merger = try Qwen3VLVisionPatchMerger(
            quantizedStore: quantizedStore,
            prefix: "\(prefix)merger",
            config: config,
            usePostshuffleNorm: false
        )
        var dsMergers: [Qwen3VLVisionPatchMerger] = []
        dsMergers.reserveCapacity(config.deepstackVisualIndexes.count)
        for i in 0 ..< config.deepstackVisualIndexes.count {
            dsMergers.append(
                try Qwen3VLVisionPatchMerger(
                    quantizedStore: quantizedStore,
                    prefix: "\(prefix)deepstack_merger_list.\(i)",
                    config: config,
                    usePostshuffleNorm: true
                )
            )
        }
        self.deepstackMergers = dsMergers
    }

    /// Runs the vision encoder on `pixelValues` `[seqLen, 1536]` and `gridTHW` `[(t, h, w)]`.
    /// Returns `(imageEmbeds, deepstackEmbeds)`.
    public func callAsFunction(
        pixelValues: MLXArray,
        gridTHW: [(t: Int, h: Int, w: Int)],
        returnDeepstack: Bool = true
    ) -> (imageEmbeds: MLXArray, deepstackEmbeds: [MLXArray]) {
        var hiddenStates = patchEmbed(pixelValues)
        var posEmbeds = fastPosEmbedInterpolate(gridTHW: gridTHW)
        if config.preserveInputDType {
            posEmbeds = posEmbeds.asType(hiddenStates.dtype)
        }
        hiddenStates = hiddenStates + posEmbeds

        let rotaryPosEmb = rotPosEmb(gridTHW: gridTHW)
        let seqLen = hiddenStates.dim(0)
        hiddenStates = hiddenStates.reshaped(seqLen, -1)
        let rotaryFlat = rotaryPosEmb.reshaped(seqLen, -1)
        let emb = concatenated([rotaryFlat, rotaryFlat], axis: -1)
        let cosVal = cos(emb)
        let sinVal = sin(emb)

        var chunkLengths: [Int] = []
        for (t, h, w) in gridTHW {
            let seqLenImg = h * w * t
            for _ in 0 ..< t {
                chunkLengths.append(seqLenImg)
            }
        }

        var deepstackOut: [MLXArray] = []
        if returnDeepstack {
            deepstackOut.reserveCapacity(config.deepstackVisualIndexes.count)
        }

        for (layerIdx, block) in blocks.enumerated() {
            hiddenStates = block(hiddenStates, chunkLengths: chunkLengths, cos: cosVal, sin: sinVal)
            if returnDeepstack, let dsIdx = config.deepstackVisualIndexes.firstIndex(of: layerIdx) {
                deepstackOut.append(deepstackMergers[dsIdx](hiddenStates))
            }
        }

        let imageEmbeds = merger(hiddenStates)
        return (imageEmbeds, deepstackOut)
    }

    private func fastPosEmbedInterpolate(gridTHW: [(t: Int, h: Int, w: Int)]) -> MLXArray {
        let numGrid = config.numGridPerSide
        let mergeSize = config.spatialMergeSize

        var idxLists: [[Int32]] = [[], [], [], []]
        var weightLists: [[Float]] = [[], [], [], []]

        for (_, h, w) in gridTHW {
            let hIdxsArr = MLX.linspace(Float(0), Float(numGrid - 1), count: h)
            let wIdxsArr = MLX.linspace(Float(0), Float(numGrid - 1), count: w)
            eval(hIdxsArr, wIdxsArr)
            let hIdxs = hIdxsArr.asArray(Float.self)
            let wIdxs = wIdxsArr.asArray(Float.self)

            for r in 0 ..< h {
                let hf = Int32(hIdxs[r])
                let hc = min(hf + 1, Int32(numGrid - 1))
                let dh = hIdxs[r] - Float(hf)
                let baseH = hf * Int32(numGrid)
                let baseHCeil = hc * Int32(numGrid)

                for c in 0 ..< w {
                    let wf = Int32(wIdxs[c])
                    let wc = min(wf + 1, Int32(numGrid - 1))
                    let dw = wIdxs[c] - Float(wf)

                    idxLists[0].append(baseH + wf)
                    idxLists[1].append(baseH + wc)
                    idxLists[2].append(baseHCeil + wf)
                    idxLists[3].append(baseHCeil + wc)

                    weightLists[0].append((1.0 - dh) * (1.0 - dw))
                    weightLists[1].append((1.0 - dh) * dw)
                    weightLists[2].append(dh * (1.0 - dw))
                    weightLists[3].append(dh * dw)
                }
            }
        }

        let idxArray = stacked(idxLists.map { MLXArray($0) }, axis: 0)        // [4, totalPatches]
        let weightArray = stacked(weightLists.map { MLXArray($0) }, axis: 0)  // [4, totalPatches]

        let gathered = posEmbedWeight[idxArray] * weightArray.expandedDimensions(axis: -1)
        let patchPosEmbeds = gathered[0] + gathered[1] + gathered[2] + gathered[3]

        var permuted: [MLXArray] = []
        permuted.reserveCapacity(gridTHW.count)
        var start = 0
        for (t, h, w) in gridTHW {
            let end = start + h * w
            var slice = patchPosEmbeds[start ..< end]
            start = end
            if t > 1 {
                slice = tiled(slice, repetitions: [t, 1])
            }
            let dim = slice.dim(-1)
            slice = slice
                .reshaped(t, h / mergeSize, mergeSize, w / mergeSize, mergeSize, dim)
                .transposed(0, 1, 3, 2, 4, 5)
                .reshaped(-1, dim)
            permuted.append(slice)
        }
        return permuted.count == 1 ? permuted[0] : concatenated(permuted, axis: 0)
    }

    private func rotPosEmb(gridTHW: [(t: Int, h: Int, w: Int)]) -> MLXArray {
        let mergeSize = config.spatialMergeSize
        var hIndices: [Int32] = []
        var wIndices: [Int32] = []
        var maxGridSize = 0

        for (t, h, w) in gridTHW {
            maxGridSize = max(maxGridSize, max(h, w))
            let mergeH = h / mergeSize
            let mergeW = w / mergeSize
            for _ in 0 ..< t {
                for mh in 0 ..< mergeH {
                    for mw in 0 ..< mergeW {
                        for sh in 0 ..< mergeSize {
                            for sw in 0 ..< mergeSize {
                                hIndices.append(Int32(mh * mergeSize + sh))
                                wIndices.append(Int32(mw * mergeSize + sw))
                            }
                        }
                    }
                }
            }
        }

        let seq = MLXArray(Int32(0) ..< Int32(maxGridSize)).asType(.float32)
        let full = seq.expandedDimensions(axis: 1) * invFreq.expandedDimensions(axis: 0)  // [maxGrid, dim/2]
        let hEmb = full[MLXArray(hIndices)]
        let wEmb = full[MLXArray(wIndices)]
        return stacked([hEmb, wEmb], axis: 1).reshaped(hIndices.count, -1)
    }

    /// Expected checkpoint keys for `Qwen3VLVisionModel` under `prefix` (e.g. `"model.visual."`).
    public static func expectedKeys(prefix: String, config: Qwen3VLVisionConfig = .qwen21) -> Set<String> {
        var keys = Set<String>()
        keys.insert("\(prefix)patch_embed.proj.weight")
        keys.insert("\(prefix)patch_embed.proj.bias")
        keys.insert("\(prefix)pos_embed.weight")

        for i in 0 ..< config.depth {
            let p = "\(prefix)blocks.\(i)"
            for name in [
                "norm1.weight", "norm1.bias",
                "norm2.weight", "norm2.bias",
                "attn.qkv.weight", "attn.qkv.bias",
                "attn.proj.weight", "attn.proj.bias",
                "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
                "mlp.linear_fc2.weight", "mlp.linear_fc2.bias",
            ] {
                keys.insert("\(p).\(name)")
            }
        }

        for name in [
            "norm.weight", "norm.bias",
            "linear_fc1.weight", "linear_fc1.bias",
            "linear_fc2.weight", "linear_fc2.bias",
        ] {
            keys.insert("\(prefix)merger.\(name)")
        }
        for i in 0 ..< config.deepstackVisualIndexes.count {
            for name in [
                "norm.weight", "norm.bias",
                "linear_fc1.weight", "linear_fc1.bias",
                "linear_fc2.weight", "linear_fc2.bias",
            ] {
                keys.insert("\(prefix)deepstack_merger_list.\(i).\(name)")
            }
        }
        return keys
    }
}
