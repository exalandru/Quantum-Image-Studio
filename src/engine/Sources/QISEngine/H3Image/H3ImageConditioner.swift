import Foundation
import Hub
import MLX
import Tokenizers

/// MiniMax-H3-Image text conditioner wrapping the shared `Qwen3TextEncoder` (configured as
/// `Qwen3TextConfig.h3Image`, 51 decoder layers, bf16) and the offline Qwen2 tokenizer.
///
/// Matches `MiniMaxH3ImageTextEncoderStep` in `diffusers/modular_pipelines/minimax_h3_image/encoders.py`:
/// - Tokenizes the prompt **verbatim** (no chat template, no special tokens), truncated to 4096 tokens.
/// - Runs Qwen3-VL decoder layers `0..49` and returns `hidden_states[50]` (output of the 50th decoder
///   layer, pre final norm), shape `(1, numTokens, 5120)` in `bfloat16`.
public final class H3ImageConditioner {
    public let encoder: Qwen3TextEncoder
    private let tokenizer: any Tokenizer

    /// Store form: the tokenizer was built from the job's files (`TokenizerLoading`).
    public init(tokenizer: any Tokenizer, encoder: Qwen3TextEncoder) {
        self.tokenizer = tokenizer
        self.encoder = encoder
    }

    public init(tokenizerDirectory: URL, encoder: Qwen3TextEncoder) throws {
        self.tokenizer = try Self.loadTokenizer(from: tokenizerDirectory)
        self.encoder = encoder
    }

    public convenience init(
        tokenizerDirectory: URL,
        textEncoderDirectory: URL,
        config: Qwen3TextConfig = .h3Image
    ) throws {
        let encoder = try Qwen3TextEncoder(directory: textEncoderDirectory, config: config)
        try self.init(tokenizerDirectory: tokenizerDirectory, encoder: encoder)
    }

    public convenience init(
        tokenizer: any Tokenizer,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .h3Image
    ) throws {
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: prequantizedShards,
            bits: bits,
            groupSize: groupSize,
            config: config
        )
        self.init(tokenizer: tokenizer, encoder: encoder)
    }

    /// Loads only the offline tokenizer (useful for layout/tokenization tests without loading 48 GB of weights).
    public static func loadTokenizer(from tokenizerDirectory: URL) throws -> any Tokenizer {
        let hub = HubApi(useOfflineMode: true)
        let configURL = tokenizerDirectory.appendingPathComponent("tokenizer_config.json")
        let dataURL = tokenizerDirectory.appendingPathComponent("tokenizer.json")
        let tokenizerConfig = try hub.configuration(fileURL: configURL)
        let tokenizerData = try hub.configuration(fileURL: dataURL)
        return try AutoTokenizer.from(
            tokenizerConfig: tokenizerConfig,
            tokenizerData: tokenizerData,
            strict: true
        )
    }

    /// Tokenizes a prompt verbatim with `addSpecialTokens: false` and truncates to `maxLength`.
    public static func tokenize(
        _ prompt: String,
        with tokenizer: any Tokenizer,
        maxLength: Int = H3ImageConstants.maxSequenceLength
    ) -> [Int32] {
        var ids = tokenizer.encode(text: prompt, addSpecialTokens: false)
        if ids.count > maxLength {
            ids = Array(ids.prefix(maxLength))
        }
        return ids.map { Int32($0) }
    }

    public func tokenize(_ prompt: String, maxLength: Int = H3ImageConstants.maxSequenceLength) -> MLXArray {
        let ids = Self.tokenize(prompt, with: tokenizer, maxLength: maxLength)
        return MLXArray(ids).reshaped(1, ids.count)
    }

    /// Encodes `inputIds` `(1, L)` to `prompt_embeds` `(1, L, 5120)` bf16 (`hidden_states[50]`,
    /// i.e. 0-based decoder layer 49, pre final norm).
    public func encode(inputIds: MLXArray) -> MLXArray {
        let tapIndex = H3ImageConstants.textEncoderLayer - 1  // 0-based layer 49 == hidden_states[50]
        return encoder.tappedLayerOutputs(inputIds: inputIds, tapLayers: [tapIndex])[0]
    }

    /// Full text2image conditioning path: verbatim tokenize -> Qwen3-VL layer 49 output -> `(1, L, 5120)` bf16.
    public func encodePrompt(_ prompt: String) -> MLXArray {
        let inputIds = tokenize(prompt)
        return encode(inputIds: inputIds)
    }
}
