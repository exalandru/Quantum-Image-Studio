import Foundation
import Hub
import MLX
import Tokenizers

/// MOSS-Image text conditioner wrapping `Qwen35TextEncoder` and offline Qwen2 BPE tokenizer.
///
/// Matches `mflux/models/moss_image/model/moss_image_text_encoder/moss_image_prompt_encoder.py`:
/// - Applies Qwen3.5 user chat template (`add_generation_prompt=True`, `enable_thinking=True`)
/// - No padding (`padding="do_not_pad"`, `keep_empty=True`, `max_length=4096`) so Gated DeltaNet
///   state is never perturbed by pad tokens.
public final class MossConditioner {
    public let encoder: Qwen35TextEncoder
    private let tokenizer: any Tokenizer

    /// Store form: the tokenizer was built from the job's files (`TokenizerLoading`).
    public init(tokenizer: any Tokenizer, encoder: Qwen35TextEncoder) {
        self.tokenizer = tokenizer
        self.encoder = encoder
    }

    public init(tokenizerDirectory: URL, encoder: Qwen35TextEncoder) throws {
        self.tokenizer = try Self.loadTokenizer(from: tokenizerDirectory)
        self.encoder = encoder
    }

    public convenience init(
        textEncoderDirectory: URL,
        tokenizerDirectory: URL,
        quantizeBits: Int? = nil,
        config: Qwen35TextConfig = .qwen35_9B
    ) throws {
        let encoder = try Qwen35TextEncoder(
            directory: textEncoderDirectory,
            quantizeBits: quantizeBits,
            config: config
        )
        try self.init(tokenizerDirectory: tokenizerDirectory, encoder: encoder)
    }

    public convenience init(
        tokenizer: any Tokenizer,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen35TextConfig = .qwen35_9B
    ) throws {
        let encoder = try Qwen35TextEncoder(
            prequantizedShards: prequantizedShards,
            bits: bits,
            groupSize: groupSize,
            config: config
        )
        self.init(tokenizer: tokenizer, encoder: encoder)
    }

    public static func loadTokenizer(from directory: URL) throws -> any Tokenizer {
        let hub = HubApi(useOfflineMode: true)
        let configURL = directory.appendingPathComponent("tokenizer_config.json")
        let dataURL = directory.appendingPathComponent("tokenizer.json")
        let tokenizerConfig = try hub.configuration(fileURL: configURL)
        let tokenizerData = try hub.configuration(fileURL: dataURL)
        return try AutoTokenizer.from(
            tokenizerConfig: tokenizerConfig,
            tokenizerData: tokenizerData,
            strict: true
        )
    }

    /// Formats a user prompt using MOSS-Image's Qwen3.5 chat template (`enable_thinking=True`).
    public static func formatPrompt(_ prompt: String) -> String {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        return "<|im_start|>user\n\(trimmed)<|im_end|>\n<|im_start|>assistant\n<think>\n"
    }

    /// Tokenizes `prompt` without padding, capped at `MossConstants.textMaxLength` (4096).
    public func tokenize(_ prompt: String) -> MLXArray {
        let formatted = Self.formatPrompt(prompt)
        var ids = tokenizer.encode(text: formatted, addSpecialTokens: false).map { Int32($0) }
        if ids.count > MossConstants.textMaxLength {
            ids = Array(ids.prefix(MossConstants.textMaxLength))
        }
        return MLXArray(ids).reshaped(1, ids.count)
    }

    /// Encodes `prompt` to `[1, L, 4096]` in `bfloat16`.
    public func encode(prompt: String) -> MLXArray {
        let inputIds = tokenize(prompt)
        let embeds = encoder(inputIds)
        eval(embeds)
        return embeds
    }
}
