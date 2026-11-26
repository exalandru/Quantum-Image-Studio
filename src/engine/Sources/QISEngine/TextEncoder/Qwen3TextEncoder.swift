import Foundation
import MLX

/// Qwen3 text decoder stack matching `mflux`'s `Krea2TextEncoder`.
///
/// Weights are loaded in `bfloat16` (matching `Krea2WeightDefinition` with `precision=mx.bfloat16`).
/// Keys from unused Qwen3-VL components (the vision tower and LM head) are explicitly skipped by prefix
/// before `WeightStore.finish()` validates that no unexpected keys remain.
public final class Qwen3TextEncoder {
    /// Key prefixes deliberately skipped by the text-only encoder, with the reason for skipping.
    public static let skippedKeyPrefixes: [(prefix: String, reason: String)] = [
        ("visual.", "Qwen3-VL vision encoder (blocks, patch_embed, pos_embed, merger, deepstack_merger_list); unused by Krea 2 text-only conditioning."),
        ("model.visual.", "Alternate HF Qwen3-VL vision encoder prefix; unused by Krea 2 text-only conditioning."),
        ("lm_head.", "Language-model output projection; unused because Krea 2 taps intermediate decoder hidden states."),
    ]

    private static let candidatePrefixes = ["model.language_model.", "language_model."]

    public let config: Qwen3TextConfig
    private let embedTokensWeight: MLXArray  // [vocabSize, hiddenSize], bf16
    private let layers: [Qwen3DecoderLayer]
    private let norm: Qwen3RMSNorm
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

        self.norm = Qwen3RMSNorm(
            weight: try store.take("\(prefix)norm.weight", shape: [config.hiddenSize]).asType(.bfloat16),
            eps: config.rmsNormEps
        )
        self.rotaryEmb = Qwen3TextRotaryEmbedding(
            dim: config.headDim,
            base: config.ropeTheta
        )

        for entry in Self.skippedKeyPrefixes {
            store.skip(prefix: entry.prefix)
        }
    }

    public convenience init(safetensors url: URL, config: Qwen3TextConfig = .krea2) throws {
        let store = try WeightStore(safetensors: url)
        try self.init(store: store, config: config)
        try store.finish()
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

    /// Runs the decoder stack and returns only the requested 0-based layer outputs (`layerIdx` in `0 ..< numHiddenLayers`),
    /// matching `mflux/models/ideogram4/model/ideogram4_text_encoder/text_encoder.py`.
    public func tappedLayerOutputs(
        inputIds: MLXArray,
        attentionMask: MLXArray? = nil,
        positionIds: MLXArray? = nil,
        tapLayers: [Int]
    ) -> [MLXArray] {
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
        for candidate in candidatePrefixes {
            if store.tensors["\(candidate)embed_tokens.weight"] != nil {
                return candidate
            }
        }
        return ""
    }
}
