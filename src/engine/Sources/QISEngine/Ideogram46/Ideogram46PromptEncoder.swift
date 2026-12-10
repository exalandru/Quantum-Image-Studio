import Foundation
import Hub
import MLX
import Tokenizers

/// Ideogram 4.6 prompt encoder: chat template, tokenizer, and the 13-tap Qwen3-VL language-tower features.
///
/// The reference runs the text encoder over the whole packed sequence (text, references, image) with an attention mask that is 1 on
/// text positions only. The language model is causal, so the hidden states of the text positions do not depend on later tokens; the
/// engine runs the text alone and the transformer takes features of the text positions (`Ideogram46Transformer`). The vision tower is
/// never run for generation and is not loaded.
// ref: pipeline_ideogram4_6.py:501-514 (`_tokenize`), :729-795 (`_get_qwen3_vl_embeddings`, `_encode_text`)
public final class Ideogram46PromptEncoder {
    public static let tapLayers: [Int] = Ideogram46Constants.activationLayers

    private let tokenizer: any Tokenizer
    public let encoder: Qwen3TextEncoder?
    public let limits: Ideogram46Limits

    public init(tokenizer: any Tokenizer, encoder: Qwen3TextEncoder? = nil, limits: Ideogram46Limits = .default) {
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.limits = limits
    }

    public convenience init(
        tokenizer: any Tokenizer,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        computeDType: DType? = nil
    ) throws {
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: prequantizedShards,
            bits: bits,
            groupSize: groupSize,
            config: .ideogram46,
            computeDType: computeDType
        )
        self.init(tokenizer: tokenizer, encoder: encoder)
    }

    /// `<|im_start|>user\n{prompt}<|im_end|>\n`, plus `<|im_start|>assistant\n` unless the prompt has reference images.
    // ref: pipeline_ideogram4_6.py:504-507; `add_generation_prompt=not images` at :627
    public static func chatText(prompt: String, addGenerationPrompt: Bool) -> String {
        var text = "<|im_start|>user\n\(prompt)<|im_end|>\n"
        if addGenerationPrompt {
            text += "<|im_start|>assistant\n"
        }
        return text
    }

    public func tokenize(_ prompt: String, addGenerationPrompt: Bool) throws -> [Int32] {
        let text = Self.chatText(prompt: prompt, addGenerationPrompt: addGenerationPrompt)
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)  // ref: :508 (`add_special_tokens=False`)
        if ids.count > limits.maxTextTokens {
            throw Ideogram46Error.promptTooLong(count: ids.count, max: limits.maxTextTokens)  // ref: :511-514
        }
        return ids.map { Int32($0) }
    }

    /// Features of the text positions: `(1, Lt, 13 * 4096)` float32.
    public func encodeText(tokenIds: [Int32]) -> MLXArray {
        guard let encoder else {
            preconditionFailure("Ideogram46PromptEncoder requires a loaded Qwen3TextEncoder to encode prompts")
        }
        let n = tokenIds.count
        let ids = MLXArray(tokenIds).reshaped(1, n)
        let mask = MLXArray.ones([1, n], dtype: .int32)  // every position is a text position (indicator == 3)
        let pos = MLXArray(Array(0 ..< Int32(n))).reshaped(1, n)  // text positions (i, i, i); the TE uses the first axis
        let selected = encoder.tappedLayerOutputs(
            inputIds: ids,
            attentionMask: mask,
            positionIds: pos,
            tapLayers: Self.tapLayers
        )
        return IdeogramTextFeatures.stackTaps(selected, attentionMask: mask)
    }
}
