import Foundation
import Hub
import MLX
import Tokenizers

public enum Ideogram4PromptError: Error, CustomStringConvertible {
    case promptTooLong(count: Int, maxLength: Int)
    case emptyPrompts

    public var description: String {
        switch self {
        case .promptTooLong(let count, let maxLength):
            return "prompt has \(count) tokens, exceeds max_length=\(maxLength)"
        case .emptyPrompts:
            return "prompts must not be empty"
        }
    }
}

/// Tensors and metadata built by `Ideogram4PromptEncoder.buildInputs(...)`,
/// matching `mflux/models/ideogram4/model/ideogram4_text_encoder/prompt_encoder.py`.
public struct Ideogram4PromptInputs {
    public let tokenIds: MLXArray         // [B, totalSeqLen], int32
    public let textPositionIds: MLXArray  // [B, totalSeqLen, 3], int32
    public let positionIds: MLXArray      // [B, totalSeqLen, 3], int32
    public let segmentIds: MLXArray       // [B, totalSeqLen], int32
    public let indicator: MLXArray        // [B, totalSeqLen], int32
    public let numImageTokens: Int
    public let gridH: Int
    public let gridW: Int
    public let maxTextTokens: Int
}

/// Unconditional branch inputs built by `Ideogram4PromptEncoder.negativeInputs(...)`.
public struct Ideogram4NegativeInputs {
    public let positionIds: MLXArray   // [B, numImageTokens, 3], int32
    public let segmentIds: MLXArray    // [B, numImageTokens], int32
    public let indicator: MLXArray     // [B, numImageTokens], int32
    public let llmFeatures: MLXArray   // [1, numImageTokens, 53248], float32
}

/// Ideogram 4 tokenizer, input builder, and Qwen3-FP8 prompt encoder.
public final class Ideogram4PromptEncoder {
    /// 0-based Qwen3 decoder layer indices tapped by Ideogram 4 (13 layers × 4096 = 53248).
    public static let tapLayers: [Int] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]
    public static let maxLength: Int = 2048

    private static let chatPrefix = "<|im_start|>user\n"
    private static let chatSuffix = "<|im_end|>\n<|im_start|>assistant\n"

    private let tokenizer: any Tokenizer
    public let encoder: Qwen3TextEncoder?

    /// Store form: the tokenizer was built from the job's files (`TokenizerLoading`).
    public init(tokenizer: any Tokenizer, encoder: Qwen3TextEncoder? = nil) {
        self.tokenizer = tokenizer
        self.encoder = encoder
    }

    /// Loads the tokenizer strictly offline from a local snapshot `tokenizer/` directory.
    /// `encoder` may be nil when only input building / tokenization is needed.
    public init(tokenizerDirectory: URL, encoder: Qwen3TextEncoder? = nil) throws {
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
        config: Qwen3TextConfig = .ideogram4
    ) throws {
        let encoder = try Qwen3TextEncoder(safetensors: textEncoderSafetensors, config: config)
        try self.init(tokenizerDirectory: tokenizerDirectory, encoder: encoder)
    }

    public convenience init(
        tokenizer: any Tokenizer,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .ideogram4
    ) throws {
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: prequantizedShards,
            bits: bits,
            groupSize: groupSize,
            config: config
        )
        self.init(tokenizer: tokenizer, encoder: encoder)
    }

    /// Applies Ideogram 4's chat template and encodes a single prompt without extra special tokens.
    public func tokenizeOne(_ prompt: String, maxLength: Int = Ideogram4PromptEncoder.maxLength) throws -> [Int32] {
        let formatted = Self.chatPrefix + prompt + Self.chatSuffix
        let ids = tokenizer.encode(text: formatted, addSpecialTokens: false)
        if ids.count > maxLength {
            throw Ideogram4PromptError.promptTooLong(count: ids.count, maxLength: maxLength)
        }
        return ids.map { Int32($0) }
    }

    /// Builds `token_ids`, `text_position_ids`, `position_ids`, `segment_ids`, and `indicator`
    /// matching `Ideogram4PromptEncoder.build_inputs` in mflux.
    public func buildInputs(prompts: [String], height: Int, width: Int) throws -> Ideogram4PromptInputs {
        guard !prompts.isEmpty else { throw Ideogram4PromptError.emptyPrompts }
        let tokenized = try prompts.map { try tokenizeOne($0) }
        let batchSize = prompts.count
        let gridH = height / 16
        let gridW = width / 16
        let numImageTokens = gridH * gridW
        let maxTextTokens = tokenized.map(\.count).max() ?? 0
        let totalSeqLen = maxTextTokens + numImageTokens

        var imagePos = [Int32](repeating: 0, count: numImageTokens * 3)
        for h in 0 ..< gridH {
            for w in 0 ..< gridW {
                let idx = (h * gridW + w) * 3
                imagePos[idx] = 65536
                imagePos[idx + 1] = Int32(h + 65536)
                imagePos[idx + 2] = Int32(w + 65536)
            }
        }

        var tokenIds = [Int32](repeating: 0, count: batchSize * totalSeqLen)
        var textPositionIds = [Int32](repeating: 0, count: batchSize * totalSeqLen * 3)
        var positionIds = [Int32](repeating: 0, count: batchSize * totalSeqLen * 3)
        var segmentIds = [Int32](repeating: -1, count: batchSize * totalSeqLen)
        var indicator = [Int32](repeating: 0, count: batchSize * totalSeqLen)

        for (b, tokens) in tokenized.enumerated() {
            let numText = tokens.count
            let padLen = maxTextTokens - numText
            let totalUnpadded = numText + numImageTokens
            let offset = padLen
            let rowBase = b * totalSeqLen

            for j in 0 ..< numText {
                let pos = rowBase + offset + j
                tokenIds[pos] = tokens[j]
                let p3 = pos * 3
                let tj = Int32(j)
                textPositionIds[p3] = tj
                textPositionIds[p3 + 1] = tj
                textPositionIds[p3 + 2] = tj
                positionIds[p3] = tj
                positionIds[p3 + 1] = tj
                positionIds[p3 + 2] = tj
                indicator[pos] = 3
            }

            let imgStart = rowBase + offset + numText
            for k in 0 ..< numImageTokens {
                let pos = imgStart + k
                let p3 = pos * 3
                let src = k * 3
                positionIds[p3] = imagePos[src]
                positionIds[p3 + 1] = imagePos[src + 1]
                positionIds[p3 + 2] = imagePos[src + 2]
                indicator[pos] = 2
            }

            for j in 0 ..< totalUnpadded {
                segmentIds[rowBase + offset + j] = 1
            }
        }

        return Ideogram4PromptInputs(
            tokenIds: MLXArray(tokenIds).reshaped(batchSize, totalSeqLen),
            textPositionIds: MLXArray(textPositionIds).reshaped(batchSize, totalSeqLen, 3),
            positionIds: MLXArray(positionIds).reshaped(batchSize, totalSeqLen, 3),
            segmentIds: MLXArray(segmentIds).reshaped(batchSize, totalSeqLen),
            indicator: MLXArray(indicator).reshaped(batchSize, totalSeqLen),
            numImageTokens: numImageTokens,
            gridH: gridH,
            gridW: gridW,
            maxTextTokens: maxTextTokens
        )
    }

    /// Runs the FP8 Qwen3 text encoder, taps 13 layers feature-major `(B, seq, 4096 * 13)`,
    /// masks non-text positions to zero, and returns `float32` `llm_features`.
    public func encodePrompt(inputs: Ideogram4PromptInputs) -> MLXArray {
        guard let encoder else {
            preconditionFailure("Ideogram4PromptEncoder requires a loaded Qwen3TextEncoder to encode prompts")
        }
        let attentionMask = (inputs.indicator .== 3).asType(.int32)
        let pos2D = inputs.textPositionIds[0..., 0..., 0]
        let selected = encoder.tappedLayerOutputs(
            inputIds: inputs.tokenIds,
            attentionMask: attentionMask,
            positionIds: pos2D,
            tapLayers: Self.tapLayers
        )
        // mflux: mx.stack(selected, axis=0).transpose(1, 2, 3, 0).reshape(B, L, hidden * 13)
        let stackedLayers = stacked(selected, axis: 0).transposed(1, 2, 3, 0)
        let b = stackedLayers.dim(0)
        let l = stackedLayers.dim(1)
        let hidden = stackedLayers.dim(2)
        let numLayers = stackedLayers.dim(3)
        var embeds = stackedLayers.reshaped(b, l, hidden * numLayers)
        embeds = embeds * attentionMask.expandedDimensions(axis: -1).asType(embeds.dtype)
        return embeds.asType(.float32)
    }

    /// Builds the unconditional branch inputs matching `Ideogram4PromptEncoder.negative_inputs`.
    public static func negativeInputs(
        inputs: Ideogram4PromptInputs,
        llmFeatures: MLXArray
    ) -> Ideogram4NegativeInputs {
        let start = inputs.maxTextTokens
        let featDim = llmFeatures.dim(llmFeatures.ndim - 1)
        return Ideogram4NegativeInputs(
            positionIds: inputs.positionIds[0..., start..., 0...],
            segmentIds: inputs.segmentIds[0..., start...],
            indicator: inputs.indicator[0..., start...],
            llmFeatures: MLXArray.zeros([1, inputs.numImageTokens, featDim], dtype: llmFeatures.dtype)
        )
    }
}
