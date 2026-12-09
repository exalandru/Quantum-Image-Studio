import Foundation
import Hub
import MLX
import Tokenizers

/// Krea 2 text conditioning pipeline matching `mflux`'s `Krea2PromptEncoder.encode_prompt`
/// and `Krea2TextEncoder.get_prompt_embeds`:
/// chat template -> offline HF tokenizer -> Qwen3 decoder -> 12-layer tap stack -> prefix strip.
public final class Krea2TextConditioner {
    /// HF-style hidden-state indices tapped by Krea 2 (index 0 = token embeddings).
    public static let tapLayers: [Int] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]

    public static let maxLength: Int = 1024

    private static let templatePrefix =
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
        + "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
    private static let templateSuffix = "<|im_end|>\n<|im_start|>assistant\n"

    // Qwen2 tokenizer ids used to locate the chat-template prefix to strip (matching `_template_end`).
    private static let imStartTokenId: Int32 = 151_644
    private static let userTokenId: Int32 = 872
    private static let newlineTokenId: Int32 = 198

    public let encoder: Qwen3TextEncoder
    private let tokenizer: any Tokenizer

    /// Store form: the tokenizer was built from the job's files (`TokenizerLoading`).
    public init(tokenizer: any Tokenizer, encoder: Qwen3TextEncoder) {
        self.tokenizer = tokenizer
        self.encoder = encoder
    }

    /// Loads the tokenizer strictly offline from a local snapshot `tokenizer/` directory.
    public init(tokenizerDirectory: URL, encoder: Qwen3TextEncoder) throws {
        let hub = HubApi(useOfflineMode: true)
        let configURL = tokenizerDirectory.appendingPathComponent("tokenizer_config.json")
        let dataURL = tokenizerDirectory.appendingPathComponent("tokenizer.json")
        let tokenizerConfig = try hub.configuration(fileURL: configURL)
        let tokenizerData = try hub.configuration(fileURL: dataURL)
        self.tokenizer = try AutoTokenizer.from(
            tokenizerConfig: tokenizerConfig,
            tokenizerData: tokenizerData,
            strict: true
        )
        self.encoder = encoder
    }

    public convenience init(
        tokenizerDirectory: URL,
        textEncoderSafetensors: URL,
        config: Qwen3TextConfig = .krea2
    ) throws {
        let encoder = try Qwen3TextEncoder(safetensors: textEncoderSafetensors, config: config)
        try self.init(tokenizerDirectory: tokenizerDirectory, encoder: encoder)
    }

    public convenience init(
        tokenizer: any Tokenizer,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .krea2
    ) throws {
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: prequantizedShards,
            bits: bits,
            groupSize: groupSize,
            config: config
        )
        self.init(tokenizer: tokenizer, encoder: encoder)
    }

    /// Applies `KREA2_TEMPLATE` and tokenizes a single prompt with `max_length=1024` truncation
    /// and `padding="longest"` (no padding for batch size 1).
    public func tokenize(_ prompt: String) -> (inputIds: MLXArray, attentionMask: MLXArray) {
        if prompt.isEmpty {
            let empty = MLXArray.zeros([1, 0], dtype: .int32)
            return (empty, empty)
        }
        let formatted = Self.templatePrefix + prompt + Self.templateSuffix
        var ids = tokenizer.encode(text: formatted, addSpecialTokens: true)
        if ids.count > Self.maxLength {
            ids = Array(ids.prefix(Self.maxLength))
        }
        let ids32 = ids.map { Int32($0) }
        let inputIds = MLXArray(ids32).reshaped(1, ids32.count)
        let attentionMask = MLXArray.ones([1, ids32.count], dtype: .int32)
        return (inputIds, attentionMask)
    }

    /// Stacks the 12 tapped hidden states layer-major into `(B, seq, 30720)` and strips
    /// the chat-template system+user prefix (`_template_end`).
    public func promptEmbeds(inputIds: MLXArray, attentionMask: MLXArray? = nil) -> MLXArray {
        let states = encoder.hiddenStates(inputIds: inputIds, attentionMask: attentionMask)
        let tapped = Self.tapLayers.map { states[$0] }
        let stacked = stacked(tapped, axis: 2)  // [B, seq, 12, 2560]
        let b = stacked.dim(0)
        let s = stacked.dim(1)
        let n = stacked.dim(2)
        let h = stacked.dim(3)
        let embeds = stacked.reshaped(b, s, n * h)
        let end = Self.templateEnd(inputIds: inputIds)
        return embeds[0..., end..., 0...]
    }

    /// Full conditioning path: template -> tokenize -> Qwen3 -> taps -> prefix strip -> `(1, seq', 30720)`.
    public func encodePrompt(_ prompt: String) -> MLXArray {
        let (inputIds, attentionMask) = tokenize(prompt)
        return promptEmbeds(inputIds: inputIds, attentionMask: attentionMask)
    }

    private static func templateEnd(inputIds: MLXArray) -> Int {
        let row = inputIds[0].asType(.int32)
        eval(row)
        let ids = row.asArray(Int32.self)
        var count = 0
        var end = 0
        for (i, tok) in ids.enumerated() {
            if tok == imStartTokenId && count < 2 {
                end = i
                count += 1
            }
        }
        if ids.count > end + 3 && ids[end + 1] == userTokenId && ids[end + 2] == newlineTokenId {
            end += 3
        }
        return end
    }
}
