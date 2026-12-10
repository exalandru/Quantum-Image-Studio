import Foundation
import Hub
import MLX
import Tokenizers

/// Anima text conditioner:
///   Qwen tokenizer -> Qwen3-0.6B (bf16 or prequantized) -> zero-mask padding ->
///   T5 tokenizer -> `AnimaTextAdapter` (`llm_adapter`, bf16) -> `[1, 512, 1024]` DiT context.
///
/// Mirrors `Anima._condition`, `Anima._encode_prompts`, and `Anima._tokenize` in
/// `src/server/qds/anima/model.py`.
public final class AnimaConditioner {
    public let encoder: Qwen3TextEncoder
    public let adapter: AnimaTextAdapter
    private let qwenTokenizer: any Tokenizer
    private let t5Tokenizer: any Tokenizer

    public init(
        qwenTokenizerDirectory: URL,
        t5TokenizerDirectory: URL,
        encoder: Qwen3TextEncoder,
        adapter: AnimaTextAdapter
    ) throws {
        self.qwenTokenizer = try Self.loadTokenizer(from: qwenTokenizerDirectory)
        self.t5Tokenizer = try Self.loadTokenizer(from: t5TokenizerDirectory)
        self.encoder = encoder
        self.adapter = adapter
    }

    public init(
        qwenTokenizer: any Tokenizer,
        t5Tokenizer: any Tokenizer,
        encoder: Qwen3TextEncoder,
        adapter: AnimaTextAdapter
    ) {
        self.qwenTokenizer = qwenTokenizer
        self.t5Tokenizer = t5Tokenizer
        self.encoder = encoder
        self.adapter = adapter
    }

    /// Loads unquantized bf16 Qwen3-0.6B + `llm_adapter` from official Anima snapshots.
    public convenience init(
        paths: AnimaModelPaths,
        variant: AnimaVariant = .aesthetic,
        encoderConfig: Qwen3TextConfig = .anima,
        adapterConfig: AnimaAdapterConfig = .default
    ) throws {
        let encoder = try Qwen3TextEncoder(safetensors: paths.textEncoderURL, config: encoderConfig)
        let adapter = try AnimaTextAdapter(checkpointSafetensors: paths.transformerURL(for: variant), config: adapterConfig)
        try self.init(
            qwenTokenizerDirectory: paths.qwenTokenizerDirectory,
            t5TokenizerDirectory: paths.t5TokenizerDirectory,
            encoder: encoder,
            adapter: adapter
        )
    }

    /// Loads prequantized Qwen3-0.6B + bf16 `llm_adapter` from the job's Anima files.
    public convenience init(
        converted model: QISStoreModel,
        encoderConfig: Qwen3TextConfig = .anima,
        adapterConfig: AnimaAdapterConfig = .default
    ) throws {
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
            bits: try model.bits(for: .textEncoder),
            groupSize: try model.groupSize(for: .textEncoder),
            config: encoderConfig,
            mixedWidth8: true  // a q4 Anima model keeps its text encoder at 8 bits (`AnimaQuantPolicy`)
        )
        let adapterURL = try model.safetensorsURLs(for: .textConditioner)[0]
        let adapter = try AnimaTextAdapter(safetensors: adapterURL, config: adapterConfig)
        self.init(
            qwenTokenizer: try model.tokenizer(.tokenizer),
            t5Tokenizer: try model.tokenizer(.t5Tokenizer),
            encoder: encoder,
            adapter: adapter
        )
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

    /// Tokenizes raw prompt with Qwen3 tokenizer (no chat template, truncated to 512).
    public func tokenizeQwen3(_ prompt: String) -> (inputIds: MLXArray, attentionMask: MLXArray) {
        let ids = Array(qwenTokenizer.encode(text: prompt, addSpecialTokens: true).prefix(AnimaConstants.maxSequenceLength))
            .map { Int32($0) }
        let inputIds = MLXArray(ids).reshaped(1, ids.count)
        let attentionMask = MLXArray.ones([1, ids.count], dtype: .int32)
        return (inputIds, attentionMask)
    }

    /// Tokenizes raw prompt with T5 tokenizer (with EOS `</s>`, truncated to 512).
    public func tokenizeT5(_ prompt: String) -> (inputIds: MLXArray, attentionMask: MLXArray) {
        let ids = Array(t5Tokenizer.encode(text: prompt, addSpecialTokens: true).prefix(AnimaConstants.maxSequenceLength))
            .map { Int32($0) }
        let inputIds = MLXArray(ids).reshaped(1, ids.count)
        let attentionMask = MLXArray.ones([1, ids.count], dtype: .int32)
        return (inputIds, attentionMask)
    }

    /// Runs Qwen3-0.6B + zero-mask + `AnimaTextAdapter` on explicit token arrays.
    public func encode(
        qwenInputIds: MLXArray,
        qwenAttentionMask: MLXArray,
        t5InputIds: MLXArray,
        t5AttentionMask: MLXArray,
        tap: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let hiddenNormed = encoder.finalHiddenState(inputIds: qwenInputIds, attentionMask: qwenAttentionMask)
        tap?("qwen_hidden_normed", hiddenNormed)

        let hiddenMasked = hiddenNormed * qwenAttentionMask.asType(hiddenNormed.dtype).expandedDimensions(axis: -1)
        tap?("qwen_hidden_masked", hiddenMasked)

        return adapter(
            sourceHiddenStates: hiddenMasked,
            targetInputIds: t5InputIds,
            targetAttentionMask: t5AttentionMask,
            sourceAttentionMask: qwenAttentionMask,
            tap: tap
        )
    }

    /// Encodes a single prompt into `[1, 512, 1024]` DiT cross-attention context.
    public func encodePrompt(_ prompt: String, tap: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let (qwenIds, qwenMask) = tokenizeQwen3(prompt)
        let (t5Ids, t5Mask) = tokenizeT5(prompt)
        return encode(
            qwenInputIds: qwenIds,
            qwenAttentionMask: qwenMask,
            t5InputIds: t5Ids,
            t5AttentionMask: t5Mask,
            tap: tap
        )
    }

    /// Encodes positive prompt and (when `guidance > 1.0`) negative prompt (defaulting empty/whitespace
    /// negative prompt to `" "`, matching `qds/anima/model.py`'s `_encode_prompts`).
    public func encodePrompts(
        prompt: String,
        negativePrompt: String?,
        guidance: Float
    ) -> (embeds: MLXArray, negativeEmbeds: MLXArray?) {
        let embeds = encodePrompt(prompt)
        var negativeEmbeds: MLXArray? = nil
        if guidance > 1.0 {
            let trimmed = negativePrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let text = trimmed.isEmpty ? " " : negativePrompt!
            negativeEmbeds = encodePrompt(text)
        }
        return (embeds, negativeEmbeds)
    }
}
