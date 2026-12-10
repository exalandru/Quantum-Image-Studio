import Foundation
import MLX

/// Summary of checkpoint key accounting for a sharded or single-file Qwen3 text encoder.
public struct Qwen3KeyAccounting: Sendable {
    public let totalKeys: Int
    public let consumedKeys: Int
    public let skippedByPrefix: [(prefix: String, count: Int)]
    public let unexpectedKeys: [String]
}

/// Qwen3 text decoder stack shared by Krea 2 (bf16), Ideogram 4 (FP8), and MiniMax-H3-Image (32B bf16).
///
/// Weights are loaded in `bfloat16` (or FP8 when `config.useFP8Linear` is set).
/// Keys from unused Qwen3-VL components (the vision tower, LM head, optional final norm, and
/// truncated tail layers) are explicitly skipped by prefix before `WeightStore.finish()` validates
/// that no unexpected keys remain.
public final class Qwen3TextEncoder {
    /// Key prefixes deliberately skipped by the text-only encoder, with the reason for skipping.
    public static let skippedKeyPrefixes: [(prefix: String, reason: String)] = [
        ("visual.", "Qwen3-VL vision encoder (blocks, patch_embed, pos_embed, merger, deepstack_merger_list); unused by text-only conditioning."),
        ("model.visual.", "Alternate HF Qwen3-VL vision encoder prefix; unused by text-only conditioning."),
        ("lm_head.", "Language-model output projection; unused because conditioning taps intermediate decoder hidden states."),
    ]

    private static let candidatePrefixes = ["model.language_model.", "language_model.", "model."]
    private static let visionCandidatePrefixes = ["model.visual.", "visual."]

    public let config: Qwen3TextConfig
    public let visionModel: Qwen3VLVisionModel?
    private let embedTokensWeight: MLXArray  // [vocabSize, hiddenSize], bf16
    private let layers: [Qwen3DecoderLayer]
    private let norm: Qwen3RMSNorm?
    private let rotaryEmb: Qwen3TextRotaryEmbedding

    public init(store: WeightStore, config: Qwen3TextConfig = .krea2) throws {
        self.config = config

        let prefix = Self.detectPrefix(in: store)

        self.embedTokensWeight = try store.take(
            "\(prefix)embed_tokens.weight",
            shape: [config.vocabSize, config.hiddenSize]
        ).asType(.bfloat16)

        var loadedLayers: [Qwen3DecoderLayer] = []
        loadedLayers.reserveCapacity(config.numHiddenLayers)
        for i in 0 ..< config.numHiddenLayers {
            loadedLayers.append(
                try Qwen3DecoderLayer(store: store, prefix: "\(prefix)layers.\(i)", config: config)
            )
        }
        self.layers = loadedLayers

        if config.loadFinalNorm {
            self.norm = Qwen3RMSNorm(
                weight: try store.take("\(prefix)norm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
                eps: config.rmsNormEps
            )
        } else {
            self.norm = nil
            store.skip(prefix: "\(prefix)norm.")
        }

        if config.loadVisionTower {
            let vPrefix = Self.detectVisionPrefix(in: store.tensors.keys)
            self.visionModel = try Qwen3VLVisionModel(
                store: store,
                prefix: vPrefix,
                config: config.visionConfig ?? .qwen21
            )
        } else {
            self.visionModel = nil
        }

        self.rotaryEmb = Qwen3TextRotaryEmbedding(
            dim: config.headDim,
            base: config.ropeTheta,
            outputFloat32: config.ropeOutputFloat32,
            mropeSection: config.mropeSection
        )

        for entry in Self.skippedKeyPrefixes {
            if config.loadVisionTower && (entry.prefix == "visual." || entry.prefix == "model.visual.") {
                continue
            }
            store.skip(prefix: entry.prefix)
        }
        Self.skipTruncatedLayers(in: store, prefix: prefix, numHiddenLayers: config.numHiddenLayers)
    }

    /// Initializes a Qwen3 text encoder from a prequantized (or mixed dense/quantized) `QuantizedWeightStore`.
    public init(quantizedStore: QuantizedWeightStore, config: Qwen3TextConfig = .krea2) throws {
        self.config = config

        let prefix = Self.detectPrefix(in: quantizedStore.allKeys)

        self.embedTokensWeight = try quantizedStore.takeDense(
            "\(prefix)embed_tokens.weight",
            shape: [config.vocabSize, config.hiddenSize]
        ).asType(quantizedStore.computeDType)

        var loadedLayers: [Qwen3DecoderLayer] = []
        loadedLayers.reserveCapacity(config.numHiddenLayers)
        for i in 0 ..< config.numHiddenLayers {
            loadedLayers.append(
                try Qwen3DecoderLayer(quantizedStore: quantizedStore, prefix: "\(prefix)layers.\(i)", config: config)
            )
        }
        self.layers = loadedLayers

        if config.loadFinalNorm {
            self.norm = Qwen3RMSNorm(
                weight: try quantizedStore.takeDense("\(prefix)norm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
                eps: config.rmsNormEps
            )
        } else {
            self.norm = nil
            quantizedStore.skip(prefix: "\(prefix)norm.")
        }

        if config.loadVisionTower, let vPrefix = Self.findVisionPrefix(in: quantizedStore.allKeys) {
            self.visionModel = try Qwen3VLVisionModel(
                quantizedStore: quantizedStore,
                prefix: vPrefix,
                config: config.visionConfig ?? .qwen21
            )
        } else {
            self.visionModel = nil
        }

        self.rotaryEmb = Qwen3TextRotaryEmbedding(
            dim: config.headDim,
            base: config.ropeTheta,
            outputFloat32: config.ropeOutputFloat32,
            mropeSection: config.mropeSection
        )

        for entry in Self.skippedKeyPrefixes {
            if config.loadVisionTower && (entry.prefix == "visual." || entry.prefix == "model.visual.") {
                continue
            }
            quantizedStore.skip(prefix: entry.prefix)
        }
    }

    /// Loads a prequantized Qwen3 text encoder from converted safetensors shard(s).
    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .krea2,
        mixedWidth8: Bool = false,
        computeDType: DType? = nil
    ) throws {
        let store = try QuantizedWeightStore.loadPrequantizedShards(
            shardURLs: shardURLs,
            bits: bits,
            groupSize: groupSize,
            denseDType: { _ in computeDType ?? .bfloat16 },
            mixedWidth8: mixedWidth8,
            computeDType: computeDType
        )
        try self.init(quantizedStore: store, config: config)
        try store.finish()
    }

    public convenience init(safetensors url: URL, config: Qwen3TextConfig = .krea2) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
        try store.finish()
    }

    /// Loads a sharded (or single-file) Qwen3 checkpoint directory, opening only the shards that
    /// contain `embed_tokens`, `layers.0 ..< config.numHiddenLayers`, and (if `config.loadFinalNorm`)
    /// `norm`. Vision tower, `lm_head`, and truncated tail layers are filtered out per shard so they
    /// are never retained in memory.
    public convenience init(directory: URL, config: Qwen3TextConfig = .krea2) throws {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        if FileManager.default.fileExists(atPath: indexURL.path) {
            let weightMap = try Self.readWeightMap(indexURL: indexURL)
            let prefix = Self.detectPrefix(in: weightMap.keys)
            var neededShards = Set<String>()
            for (key, shard) in weightMap {
                if Self.isNeededKey(key, prefix: prefix, config: config) {
                    neededShards.insert(shard)
                }
            }
            var filtered: [String: MLXArray] = [:]
            for shardName in neededShards.sorted() {
                let shardURL = directory.appendingPathComponent(shardName)
                let shardTensors = try loadSafetensors(shardURL)
                for (key, tensor) in shardTensors {
                    if Self.isNeededKey(key, prefix: prefix, config: config) {
                        filtered[key] = tensor
                    }
                }
            }
            let store = WeightStore(tensors: filtered)
            try self.init(store: store, config: config)
            try store.finish()
        } else {
            let singleURL = directory.appendingPathComponent("model.safetensors")
            try self.init(safetensors: singleURL, config: config)
        }
    }

    /// Audits every key in a sharded checkpoint's `model.safetensors.index.json` without loading
    /// tensor data, classifying each key as consumed, explicitly skipped by prefix, or unexpected.
    public static func accountCheckpointKeys(
        directory: URL,
        config: Qwen3TextConfig
    ) throws -> Qwen3KeyAccounting {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        let weightMap = try readWeightMap(indexURL: indexURL)
        let allKeys = weightMap.keys.sorted()
        let prefix = detectPrefix(in: allKeys)

        let expected = expectedConsumedKeys(
            prefix: prefix,
            visionPrefix: config.loadVisionTower ? findVisionPrefix(in: allKeys) : nil,
            config: config
        )
        var consumed = 0
        var skippedCounts: [String: Int] = [:]
        var unexpected: [String] = []

        for key in allKeys {
            if expected.contains(key) {
                consumed += 1
            } else if let skippedPrefix = matchedSkippedPrefix(key, prefix: prefix, config: config) {
                skippedCounts[skippedPrefix, default: 0] += 1
            } else {
                unexpected.append(key)
            }
        }

        let skippedSummary = skippedCounts.keys.sorted().map { ($0, skippedCounts[$0]!) }
        return Qwen3KeyAccounting(
            totalKeys: allKeys.count,
            consumedKeys: consumed,
            skippedByPrefix: skippedSummary,
            unexpectedKeys: unexpected
        )
    }

    /// Returns the HF-style hidden-state list: `[embeddings, layer0_out, ..., layer{N-1}_out]`.
    public func hiddenStates(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        positionIds: MLXArray? = nil
    ) -> [MLXArray] {
        let (embeddings, attentionMask4D, positionEmbeddings) = prepareForward(
            inputIds: inputIds,
            attentionMask: attentionMask,
            positionIds: positionIds
        )

        var h = embeddings
        var results: [MLXArray] = []
        results.reserveCapacity(layers.count + 1)
        results.append(h)  // index 0 = embeddings (HF convention)

        for layer in layers {
            h = layer(h, attentionMask: attentionMask4D, positionEmbeddings: positionEmbeddings)
            results.append(h)
        }
        return results
    }

    /// Runs all decoder layers and applies the final RMSNorm (when loaded), matching
    /// mflux's `Qwen3TextEncoder.__call__` primary output.
    public func finalHiddenState(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        let (embeddings, attentionMask4D, positionEmbeddings) = prepareForward(
            inputIds: inputIds,
            attentionMask: attentionMask,
            positionIds: positionIds
        )
        var h = embeddings
        for layer in layers {
            h = layer(h, attentionMask: attentionMask4D, positionEmbeddings: positionEmbeddings)
        }
        if let norm {
            h = norm(h)
        }
        return h
    }

    /// Runs the decoder stack up to `tapLayers.max()` and returns only the requested 0-based layer
    /// outputs (`layerIdx` in `0 ..< numHiddenLayers`).
    public func tappedLayerOutputs(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        tapLayers: [Int]
    ) -> [MLXArray] {
        guard let maxTap = tapLayers.max() else { return [] }
        let (embeddings, attentionMask4D, positionEmbeddings) = prepareForward(
            inputIds: inputIds,
            attentionMask: attentionMask,
            positionIds: positionIds
        )

        let tapSet = Set(tapLayers)
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(tapSet.count)
        var h = embeddings

        for (layerIdx, layer) in layers.enumerated() {
            h = layer(h, attentionMask: attentionMask4D, positionEmbeddings: positionEmbeddings)
            if tapSet.contains(layerIdx) {
                captured[layerIdx] = h
            }
            if layerIdx >= maxTap {
                break
            }
        }
        return tapLayers.map { captured[$0]! }
    }

    private func prepareForward(
        inputIds: MLXArray,
        attentionMask: MLXArray?,
        positionIds: MLXArray?
    ) -> (embeddings: MLXArray, attentionMask4D: MLXArray, positionEmbeddings: (cos: MLXArray, sin: MLXArray)) {
        let batchSize = inputIds.dim(0)
        let seqLen = inputIds.dim(1)

        let h = embedTokensWeight[inputIds]  // [B, L, hiddenSize], bf16
        let maskDType = h.dtype

        let mask2D = attentionMask ?? MLXArray.ones([batchSize, seqLen], dtype: .int32)
        let zerosPad = MLXArray.zeros(mask2D.shape, dtype: maskDType)
        let negInfPad = MLXArray.full(mask2D.shape, values: MLXArray(-Float.infinity, dtype: maskDType))
        let paddingMask = which(mask2D .== 1, zerosPad, negInfPad)
            .expandedDimensions(axes: [1, 2])  // [B, 1, 1, L]

        let idx = MLXArray(Int32(0) ..< Int32(seqLen))
        let causal = idx.expandedDimensions(axis: 0) .> idx.expandedDimensions(axis: 1)  // [L, L]
        let negInfCausal = MLXArray.full([seqLen, seqLen], values: MLXArray(-Float.infinity, dtype: maskDType))
        let zerosCausal = MLXArray.zeros([seqLen, seqLen], dtype: maskDType)
        let causalMask2D = which(causal, negInfCausal, zerosCausal)
        let causalMask = broadcast(
            causalMask2D.expandedDimensions(axes: [0, 1]),
            to: [batchSize, 1, seqLen, seqLen]
        )

        let attentionMask4D = causalMask + paddingMask

        let posIds = positionIds ?? broadcast(
            MLXArray(Int32(0) ..< Int32(seqLen)).expandedDimensions(axis: 0),
            to: [batchSize, seqLen]
        )
        let positionEmbeddings = rotaryEmb(h, positionIds: posIds)
        return (h, attentionMask4D, positionEmbeddings)
    }

    /// Runs the full multimodal Qwen3-VL encoder (vision tower + DeepStack injection + 3D mRoPE),
    /// matching `Qwen21TextEncoder.__call__` in `src/server/qds/qwen21/conditioner.py`.
    public func forwardMultimodal(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        pixelValues: MLXArray,
        imageGridTHW: [(t: Int, h: Int, w: Int)],
        mmTokenTypeIds: [Int32],
        imageTokenId: Int32 = 151_655
    ) -> (hiddenStates: MLXArray, imageEmbeds: MLXArray, deepstackEmbeds: [MLXArray], positionIds: MLXArray) {
        guard let visionModel else {
            preconditionFailure("forwardMultimodal requires a loaded Qwen3VLVisionModel (config.loadVisionTower == true)")
        }
        let batchSize = inputIds.dim(0)
        let seqLen = inputIds.dim(1)
        precondition(batchSize == 1, "forwardMultimodal supports batchSize == 1")

        var inputsEmbeds = embedTokensWeight[inputIds]  // [1, L, hiddenSize], bf16
        let (imageEmbeds, deepstackEmbeds) = visionModel(
            pixelValues: pixelValues,
            gridTHW: imageGridTHW,
            returnDeepstack: true
        )

        let idsRow = inputIds[0].asType(.int32)
        eval(idsRow)
        let idValues = idsRow.asArray(Int32.self)
        let visualMask = idValues.map { $0 == imageTokenId }

        inputsEmbeds = Self.replaceVisualTokens(
            hiddenStates: inputsEmbeds,
            visualMask: visualMask,
            visualFeatures: imageEmbeds,
            add: false
        )

        let mask2D = attentionMask ?? MLXArray.ones([batchSize, seqLen], dtype: .int32)
        let maskDType = inputsEmbeds.dtype
        let zerosPad = MLXArray.zeros(mask2D.shape, dtype: maskDType)
        let negInfPad = MLXArray.full(mask2D.shape, values: MLXArray(-Float.infinity, dtype: maskDType))
        let paddingMask = which(mask2D .== 1, zerosPad, negInfPad).expandedDimensions(axes: [1, 2])

        let idx = MLXArray(Int32(0) ..< Int32(seqLen))
        let causal = idx.expandedDimensions(axis: 0) .> idx.expandedDimensions(axis: 1)
        let negInfCausal = MLXArray.full([seqLen, seqLen], values: MLXArray(-Float.infinity, dtype: maskDType))
        let zerosCausal = MLXArray.zeros([seqLen, seqLen], dtype: maskDType)
        let causalMask = broadcast(
            which(causal, negInfCausal, zerosCausal).expandedDimensions(axes: [0, 1]),
            to: [batchSize, 1, seqLen, seqLen]
        )
        let attentionMask4D = causalMask + paddingMask

        let maskRow = mask2D[0].asType(.int32)
        eval(maskRow)
        let maskValues = maskRow.asArray(Int32.self)
        let positionIds = Self.buildPositionIds(
            mmTokenTypeIds: mmTokenTypeIds,
            imageGridTHW: imageGridTHW,
            attentionMask: maskValues,
            spatialMergeSize: visionModel.config.spatialMergeSize
        )
        let positionEmbeddings = rotaryEmb(inputsEmbeds, positionIds: positionIds)

        var h = inputsEmbeds
        for (layerIdx, layer) in layers.enumerated() {
            h = layer(h, attentionMask: attentionMask4D, positionEmbeddings: positionEmbeddings)
            if layerIdx < deepstackEmbeds.count {
                h = Self.replaceVisualTokens(
                    hiddenStates: h,
                    visualMask: visualMask,
                    visualFeatures: deepstackEmbeds[layerIdx],
                    add: true
                )
            }
        }
        return (h, imageEmbeds, deepstackEmbeds, positionIds)
    }

    /// Runs the Qwen3-VL encoder in mflux `Fibo2TextEncoder` mode: optional vision tower + DeepStack
    /// injection + `Qwen3VLMultimodal.mrope_positions` + causal mask, returning all `layers.count + 1`
    /// hidden states (`[embeddings, layer_0, ..., layer_{N-1}]`).
    public func allHiddenStatesMultimodal(
        inputIds: MLXArray,
        pixelValues: MLXArray? = nil,
        imageGridTHW: [(t: Int, h: Int, w: Int)]? = nil,
        imageTokenId: Int32 = 151_655
    ) -> [MLXArray] {
        let batchSize = inputIds.dim(0)
        let seqLen = inputIds.dim(1)
        precondition(batchSize == 1, "allHiddenStatesMultimodal supports batchSize == 1")

        var h = embedTokensWeight[inputIds]  // [1, L, hiddenSize], bf16

        let idsRow = inputIds[0].asType(.int32)
        eval(idsRow)
        let idValues = idsRow.asArray(Int32.self)
        let visualMask = idValues.map { $0 == imageTokenId }

        var deepstackEmbeds: [MLXArray]? = nil
        if let pixelValues, let imageGridTHW, !imageGridTHW.isEmpty {
            guard let visionModel else {
                preconditionFailure("allHiddenStatesMultimodal with images requires config.loadVisionTower == true")
            }
            let (imageEmbeds, deepstack) = visionModel(
                pixelValues: pixelValues.asType(h.dtype),
                gridTHW: imageGridTHW,
                returnDeepstack: true
            )
            h = Self.replaceVisualTokens(
                hiddenStates: h,
                visualMask: visualMask,
                visualFeatures: imageEmbeds.asType(h.dtype),
                add: false
            )
            deepstackEmbeds = deepstack
        }

        let mergeSize = visionModel?.config.spatialMergeSize ?? 2
        let positionIds = Self.buildMropePositions(
            idValues: idValues,
            imageGridTHW: imageGridTHW,
            imageTokenId: imageTokenId,
            spatialMergeSize: mergeSize
        )
        let positionEmbeddings = rotaryEmb(h, positionIds: positionIds)

        let idx = MLXArray(Int32(0) ..< Int32(seqLen))
        let causal = idx.expandedDimensions(axis: 0) .> idx.expandedDimensions(axis: 1)
        let negInf = MLXArray.full([seqLen, seqLen], values: MLXArray(-Float.infinity, dtype: h.dtype))
        let zeros = MLXArray.zeros([seqLen, seqLen], dtype: h.dtype)
        let attentionMask4D = which(causal, negInf, zeros).expandedDimensions(axes: [0, 1])

        var results: [MLXArray] = []
        results.reserveCapacity(layers.count + 1)
        results.append(h)

        for (layerIdx, layer) in layers.enumerated() {
            h = layer(h, attentionMask: attentionMask4D, positionEmbeddings: positionEmbeddings)
            if let deepstack = deepstackEmbeds, layerIdx < deepstack.count {
                h = Self.replaceVisualTokens(
                    hiddenStates: h,
                    visualMask: visualMask,
                    visualFeatures: deepstack[layerIdx].asType(h.dtype),
                    add: true
                )
            }
            results.append(h)
        }
        return results
    }

    /// Exact port of `Qwen3VLMultimodal.mrope_positions` (`mflux/models/common_models/qwen3_vl/qwen3_vl_multimodal.py`).
    public static func buildMropePositions(
        idValues: [Int32],
        imageGridTHW: [(t: Int, h: Int, w: Int)]?,
        imageTokenId: Int32 = 151_655,
        spatialMergeSize: Int = 2
    ) -> MLXArray {
        let seqLen = idValues.count
        var posT = [Int32](repeating: 0, count: seqLen)
        var posH = [Int32](repeating: 0, count: seqLen)
        var posW = [Int32](repeating: 0, count: seqLen)

        var cursor = 0
        var position: Int32 = 0
        if let grids = imageGridTHW {
            for grid in grids {
                let h = grid.h / spatialMergeSize
                let w = grid.w / spatialMergeSize
                guard let relStart = idValues[cursor...].firstIndex(of: imageTokenId) else {
                    preconditionFailure("Expected image token id \(imageTokenId) in input_ids")
                }
                for i in cursor ..< relStart {
                    let p = position + Int32(i - cursor)
                    posT[i] = p
                    posH[i] = p
                    posW[i] = p
                }
                position += Int32(relStart - cursor)

                var offset = relStart
                for tIdx in 0 ..< grid.t {
                    for hIdx in 0 ..< h {
                        for wIdx in 0 ..< w {
                            posT[offset] = position + Int32(tIdx)
                            posH[offset] = position + Int32(hIdx)
                            posW[offset] = position + Int32(wIdx)
                            offset += 1
                        }
                    }
                }
                cursor = relStart + grid.t * h * w
                position += Int32(max(h, w))
            }
        }
        for i in cursor ..< seqLen {
            let p = position + Int32(i - cursor)
            posT[i] = p
            posH[i] = p
            posW[i] = p
        }

        let flat = posT + posH + posW
        return MLXArray(flat, [3, 1, seqLen])
    }

    /// Builds 3D `[3, 1, L]` temporal/height/width position IDs matching `build_position_ids` in `qds/qwen21/conditioner.py`.
    public static func buildPositionIds(
        mmTokenTypeIds: [Int32],
        imageGridTHW: [(t: Int, h: Int, w: Int)],
        attentionMask: [Int32],
        spatialMergeSize: Int
    ) -> MLXArray {
        let seqLen = mmTokenTypeIds.count
        var posT = [Int32](repeating: 0, count: seqLen)
        var posH = [Int32](repeating: 0, count: seqLen)
        var posW = [Int32](repeating: 0, count: seqLen)

        let validIndices = attentionMask.enumerated().compactMap { $0.element != 0 ? $0.offset : nil }
        var currentPos: Int32 = 0
        var gridIndex = 0
        var i = 0
        while i < validIndices.count {
            let modality = mmTokenTypeIds[validIndices[i]]
            var j = i + 1
            while j < validIndices.count && mmTokenTypeIds[validIndices[j]] == modality {
                j += 1
            }
            let groupLen = j - i
            if modality == 0 {
                for k in 0 ..< groupLen {
                    let slot = validIndices[i + k]
                    let p = currentPos + Int32(k)
                    posT[slot] = p
                    posH[slot] = p
                    posW[slot] = p
                }
                currentPos += Int32(groupLen)
            } else {
                precondition(modality == 1, "Unsupported modality \(modality)")
                precondition(gridIndex < imageGridTHW.count, "Image token groups outnumber imageGridTHW")
                let (t, h, w) = imageGridTHW[gridIndex]
                gridIndex += 1
                let llmH = h / spatialMergeSize
                let llmW = w / spatialMergeSize
                precondition(groupLen == t * llmH * llmW, "Image token group length mismatch")
                var k = 0
                for ti in 0 ..< t {
                    for hi in 0 ..< llmH {
                        for wi in 0 ..< llmW {
                            let slot = validIndices[i + k]
                            posT[slot] = currentPos + Int32(ti)
                            posH[slot] = currentPos + Int32(hi)
                            posW[slot] = currentPos + Int32(wi)
                            k += 1
                        }
                    }
                }
                currentPos += Int32(max(h, w) / spatialMergeSize)
            }
            i = j
        }
        precondition(gridIndex == imageGridTHW.count, "imageGridTHW entries outnumber image token groups")
        let flat = posT + posH + posW
        return MLXArray(flat, [3, 1, seqLen])
    }

    /// Replaces or adds `visualFeatures` `[N, D]` at positions where `visualMask` is `true` in `hiddenStates` `[1, L, D]`.
    private static func replaceVisualTokens(
        hiddenStates: MLXArray,
        visualMask: [Bool],
        visualFeatures: MLXArray,
        add: Bool
    ) -> MLXArray {
        let seqLen = visualMask.count
        let hidden = hiddenStates.dim(-1)
        let targetDType: DType = (hiddenStates.dtype == .float32 || visualFeatures.dtype == .float32)
            ? .float32
            : hiddenStates.dtype
        let flat = hiddenStates.asType(targetDType).reshaped(seqLen, hidden)
        let features = visualFeatures.asType(targetDType)
        precondition(visualMask.filter { $0 }.count == features.dim(0), "Visual feature count mismatch")

        var chunks: [MLXArray] = []
        var featOffset = 0
        var idx = 0
        while idx < seqLen {
            let isVis = visualMask[idx]
            var end = idx + 1
            while end < seqLen && visualMask[end] == isVis {
                end += 1
            }
            let runLen = end - idx
            if isVis {
                let featSlice = features[featOffset ..< (featOffset + runLen)]
                if add {
                    chunks.append(flat[idx ..< end] + featSlice)
                } else {
                    chunks.append(featSlice)
                }
                featOffset += runLen
            } else {
                chunks.append(flat[idx ..< end])
            }
            idx = end
        }
        let merged = chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: 0)
        return merged.reshaped(hiddenStates.shape)
    }

    private static func detectVisionPrefix<S: Sequence>(in keys: S) -> String where S.Element == String {
        findVisionPrefix(in: keys) ?? "model.visual."
    }

    private static func findVisionPrefix<S: Sequence>(in keys: S) -> String? where S.Element == String {
        let keySet = Set(keys)
        for candidate in visionCandidatePrefixes {
            if keySet.contains("\(candidate)pos_embed.weight") {
                return candidate
            }
        }
        return nil
    }

    private static func detectPrefix(in store: WeightStore) -> String {
        detectPrefix(in: store.tensors.keys)
    }

    private static func detectPrefix<S: Sequence>(in keys: S) -> String where S.Element == String {
        let keySet = Set(keys)
        for candidate in candidatePrefixes {
            if keySet.contains("\(candidate)embed_tokens.weight") {
                return candidate
            }
        }
        return ""
    }

    /// Shard file names of a sharded checkpoint index that hold at least one key this encoder
    /// loads for `config` (truncated layers, no vision tower / `lm_head` unless configured).
    /// Shards outside this list never need to be on disk. Sorted; nil when the index is unreadable.
    public static func neededShardNames(indexURL: URL, config: Qwen3TextConfig) -> [String]? {
        guard let weightMap = try? readWeightMap(indexURL: indexURL) else { return nil }
        let prefix = detectPrefix(in: weightMap.keys)
        var shards = Set<String>()
        for (key, shard) in weightMap where isNeededKey(key, prefix: prefix, config: config) {
            shards.insert(shard)
        }
        return shards.sorted()
    }

    private static func readWeightMap(indexURL: URL) throws -> [String: String] {
        struct ShardIndex: Decodable {
            let weight_map: [String: String]
        }
        let data = try Data(contentsOf: indexURL)
        return try JSONDecoder().decode(ShardIndex.self, from: data).weight_map
    }

    public static func isNeededKey(_ key: String, prefix: String, config: Qwen3TextConfig) -> Bool {
        if config.loadVisionTower && (key.hasPrefix("model.visual.") || key.hasPrefix("visual.")) {
            return true
        }
        if key == "\(prefix)embed_tokens.weight" {
            return true
        }
        if config.loadFinalNorm && key == "\(prefix)norm.weight" {
            return true
        }
        let layersPrefix = "\(prefix)layers."
        if key.hasPrefix(layersPrefix) {
            let rest = key.dropFirst(layersPrefix.count)
            if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]) {
                return idx >= 0 && idx < config.numHiddenLayers
            }
        }
        return false
    }

    private static func skipTruncatedLayers(in store: WeightStore, prefix: String, numHiddenLayers: Int) {
        let layersPrefix = "\(prefix)layers."
        var skippedIndices = Set<Int>()
        for key in store.tensors.keys where key.hasPrefix(layersPrefix) {
            let rest = key.dropFirst(layersPrefix.count)
            if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]), idx >= numHiddenLayers {
                skippedIndices.insert(idx)
            }
        }
        for idx in skippedIndices {
            store.skip(prefix: "\(layersPrefix)\(idx).")
        }
    }

    private static func expectedConsumedKeys(
        prefix: String,
        visionPrefix: String? = nil,
        config: Qwen3TextConfig
    ) -> Set<String> {
        var keys = Set<String>()
        keys.insert("\(prefix)embed_tokens.weight")
        if config.loadFinalNorm {
            keys.insert("\(prefix)norm.weight")
        }
        let linearNames = [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ]
        for i in 0 ..< config.numHiddenLayers {
            let p = "\(prefix)layers.\(i)"
            keys.insert("\(p).input_layernorm.weight")
            keys.insert("\(p).post_attention_layernorm.weight")
            keys.insert("\(p).self_attn.q_norm.weight")
            keys.insert("\(p).self_attn.k_norm.weight")
            for name in linearNames {
                keys.insert("\(p).\(name).weight")
                if config.useFP8Linear {
                    keys.insert("\(p).\(name).weight_scale")
                }
            }
        }
        if config.loadVisionTower, let visionPrefix {
            keys.formUnion(Qwen3VLVisionModel.expectedKeys(prefix: visionPrefix, config: config.visionConfig ?? .qwen21))
        }
        return keys
    }

    private static func matchedSkippedPrefix(_ key: String, prefix: String, config: Qwen3TextConfig) -> String? {
        for entry in skippedKeyPrefixes where key.hasPrefix(entry.prefix) {
            if config.loadVisionTower && (entry.prefix == "visual." || entry.prefix == "model.visual.") {
                continue
            }
            return entry.prefix
        }
        if !config.loadFinalNorm && key.hasPrefix("\(prefix)norm.") {
            return "\(prefix)norm."
        }
        let layersPrefix = "\(prefix)layers."
        if key.hasPrefix(layersPrefix) {
            let rest = key.dropFirst(layersPrefix.count)
            if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]), idx >= config.numHiddenLayers {
                return "\(layersPrefix)\(idx)."
            }
        }
        return nil
    }
}
