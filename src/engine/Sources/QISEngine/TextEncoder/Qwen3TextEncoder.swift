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

    public let config: Qwen3TextConfig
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

        self.rotaryEmb = Qwen3TextRotaryEmbedding(
            dim: config.headDim,
            base: config.ropeTheta,
            outputFloat32: config.ropeOutputFloat32
        )

        for entry in Self.skippedKeyPrefixes {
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
        ).asType(.bfloat16)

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

        self.rotaryEmb = Qwen3TextRotaryEmbedding(
            dim: config.headDim,
            base: config.ropeTheta,
            outputFloat32: config.ropeOutputFloat32
        )

        for entry in Self.skippedKeyPrefixes {
            quantizedStore.skip(prefix: entry.prefix)
        }
    }

    /// Loads a prequantized Qwen3 text encoder from converted safetensors shard(s).
    public convenience init(
        prequantizedShards shardURLs: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .krea2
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
                let shardTensors = try loadArrays(url: shardURL)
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

        let expected = expectedConsumedKeys(prefix: prefix, config: config)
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

    private static func readWeightMap(indexURL: URL) throws -> [String: String] {
        struct ShardIndex: Decodable {
            let weight_map: [String: String]
        }
        let data = try Data(contentsOf: indexURL)
        return try JSONDecoder().decode(ShardIndex.self, from: data).weight_map
    }

    public static func isNeededKey(_ key: String, prefix: String, config: Qwen3TextConfig) -> Bool {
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

    private static func expectedConsumedKeys(prefix: String, config: Qwen3TextConfig) -> Set<String> {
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
        return keys
    }

    private static func matchedSkippedPrefix(_ key: String, prefix: String, config: Qwen3TextConfig) -> String? {
        for entry in skippedKeyPrefixes where key.hasPrefix(entry.prefix) {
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
