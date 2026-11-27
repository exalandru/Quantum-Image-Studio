import Foundation
import Hub
import MLX
import Tokenizers

/// Encoded prompt outputs for `Qwen21Transformer`.
public struct Qwen21EncodedPrompt {
    public let promptEmbeds: MLXArray      // [1, L, 4096]
    public let promptMask: MLXArray        // [1, L], bool
    public let imagePadMask: [Bool]        // length L (false for text tokens, true for image pad slots)
}

/// Qwen-Image 2.1 text conditioner wrapping the shared `Qwen3TextEncoder` (configured as
/// `Qwen3TextConfig.qwen21`, 36 × 4096, bf16, float32 RoPE) and the offline Qwen2 tokenizer.
///
/// Matches `encode_prompt` and `Qwen21TextEncoder` in `src/server/qds/qwen21/conditioner.py`:
/// - Formats prompt with `SYS_PROMPT` chat template
/// - Tokenizes offline from `processor/`
/// - Runs Qwen3 decoder layers 0..35 (pre final RMSNorm)
/// - Drops the leading `DROP_IDX = 14` system-prompt tokens.
public final class Qwen21Conditioner {
    public let encoder: Qwen3TextEncoder
    private let tokenizer: any Tokenizer

    public init(processorDirectory: URL, encoder: Qwen3TextEncoder) throws {
        self.tokenizer = try Self.loadTokenizer(from: processorDirectory)
        self.encoder = encoder
    }

    public convenience init(
        processorDirectory: URL,
        textEncoderDirectory: URL,
        config: Qwen3TextConfig = .qwen21
    ) throws {
        let encoder = try Qwen3TextEncoder(directory: textEncoderDirectory, config: config)
        try self.init(processorDirectory: processorDirectory, encoder: encoder)
    }

    public convenience init(
        tokenizerDirectory: URL,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .qwen21
    ) throws {
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: prequantizedShards,
            bits: bits,
            groupSize: groupSize,
            config: config
        )
        try self.init(processorDirectory: tokenizerDirectory, encoder: encoder)
    }

    public static func loadTokenizer(from processorDirectory: URL) throws -> any Tokenizer {
        let hub = HubApi(useOfflineMode: true)
        let configURL = processorDirectory.appendingPathComponent("tokenizer_config.json")
        let dataURL = processorDirectory.appendingPathComponent("tokenizer.json")
        let tokenizerConfig = try hub.configuration(fileURL: configURL)
        let tokenizerData = try hub.configuration(fileURL: dataURL)
        return try AutoTokenizer.from(
            tokenizerConfig: tokenizerConfig,
            tokenizerData: tokenizerData,
            strict: true
        )
    }

    public static func formatPrompt(_ prompt: String) -> String {
        "<|im_start|>system\n\(Qwen21Constants.sysPrompt)<|im_end|>\n"
            + "<|im_start|>user\n\(prompt)<|im_end|>\n"
            + "<|im_start|>assistant\n"
    }

    public static func tokenize(_ prompt: String, with tokenizer: any Tokenizer) -> [Int32] {
        let formatted = formatPrompt(prompt)
        let ids = tokenizer.encode(text: formatted, addSpecialTokens: true)
        return ids.map { Int32($0) }
    }

    public func tokenize(_ prompt: String) -> (inputIds: MLXArray, attentionMask: MLXArray) {
        let ids = Self.tokenize(prompt, with: tokenizer)
        let inputIds = MLXArray(ids).reshaped(1, ids.count)
        let attentionMask = MLXArray.ones([1, ids.count], dtype: .int32)
        return (inputIds, attentionMask)
    }

    /// Runs the decoder stack and extracts the post-drop prompt embeddings, attention mask, and image pad mask.
    public func encode(inputIds: MLXArray, attentionMask: MLXArray? = nil) -> Qwen21EncodedPrompt {
        let mask = attentionMask ?? MLXArray.ones(inputIds.shape, dtype: .int32)
        let finalLayer = encoder.tappedLayerOutputs(
            inputIds: inputIds,
            attentionMask: mask,
            tapLayers: [encoder.config.numHiddenLayers - 1]
        )[0]

        let maskRow = mask[0].asType(.int32)
        let idsRow = inputIds[0].asType(.int32)
        eval(maskRow, idsRow)
        let maskValues = maskRow.asArray(Int32.self)
        let idValues = idsRow.asArray(Int32.self)

        var validIndices: [Int32] = []
        var validIds: [Int32] = []
        validIndices.reserveCapacity(maskValues.count)
        validIds.reserveCapacity(maskValues.count)
        for (i, v) in maskValues.enumerated() where v != 0 {
            validIndices.append(Int32(i))
            validIds.append(idValues[i])
        }

        let validHidden: MLXArray
        if validIndices.count == maskValues.count {
            validHidden = finalLayer[0]
        } else {
            validHidden = finalLayer[0][MLXArray(validIndices)]
        }

        let drop = min(Qwen21Constants.dropIdx, validIds.count)
        let promptEmbeds = validHidden[drop..., 0...].expandedDimensions(axis: 0)
        let imagePadMask = validIds[drop...].map { $0 == Qwen21Constants.imagePadTokenId }
        let promptMask = MLXArray.ones([1, promptEmbeds.dim(1)], dtype: .bool)
        return Qwen21EncodedPrompt(
            promptEmbeds: promptEmbeds,
            promptMask: promptMask,
            imagePadMask: imagePadMask
        )
    }

    /// Full text-to-image conditioning path.
    public func encodePrompt(_ prompt: String) -> Qwen21EncodedPrompt {
        let (inputIds, attentionMask) = tokenize(prompt)
        return encode(inputIds: inputIds, attentionMask: attentionMask)
    }
}
