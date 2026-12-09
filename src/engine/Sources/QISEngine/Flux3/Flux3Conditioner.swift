import Foundation
import Hub
import MLX
import Tokenizers

/// Encoded prompt outputs for `Flux3Transformer`.
public struct Flux3EncodedPrompt {
    public let textTokens: MLXArray  // [1, L, 20480], bfloat16
    public let textIds: MLXArray     // [L, 4], float32
}

/// FLUX 3 Image Klein text conditioner wrapping the shared `Qwen3TextEncoder` (configured as
/// `Qwen3TextConfig.flux3`: 32 × 2560 Qwen3-VL-4B language tower, bf16) and offline Qwen2 tokenizer.
///
/// Matches `mflux/models/flux3/model/flux3_text_encoder/prompt_encoder.py`:
/// - Formats prompt with Qwen3-VL user chat template (`add_generation_prompt=True`)
/// - Right-pads to the next multiple of 80 (capped at 4096) using `<|endoftext|>` (`151643`)
/// - Computes `position_ids = where(mask == 0, 1, cumsum(mask) - 1)`
/// - Taps HF hidden states `(4, 8, 12, 16, 20, 24, 28, 32)` (0-based decoder layers `3, 7, ..., 31`)
///   and concatenates along the channel axis to `[1, L, 20480]` in `bfloat16`.
public final class Flux3Conditioner {
    public static let padTokenId: Int32 = 151_643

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
        textEncoderDirectory: URL,
        config: Qwen3TextConfig = .flux3
    ) throws {
        let encoder = try Qwen3TextEncoder(directory: textEncoderDirectory, config: config)
        try self.init(tokenizerDirectory: textEncoderDirectory, encoder: encoder)
    }

    public convenience init(
        tokenizer: any Tokenizer,
        prequantizedShards: [URL],
        bits: Int,
        groupSize: Int = QuantizedWeightStore.defaultGroupSize,
        config: Qwen3TextConfig = .flux3
    ) throws {
        let encoder = try Qwen3TextEncoder(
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

    public static func formatPrompt(_ prompt: String) -> String {
        "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
    }

    public func tokenize(_ prompt: String) -> (inputIds: MLXArray, attentionMask: MLXArray) {
        let formatted = Self.formatPrompt(prompt)
        let cap = Flux3Constants.textMaxLength
        let multiple = Flux3Constants.textPadMultiple

        var ids = tokenizer.encode(text: formatted, addSpecialTokens: true).map { Int32($0) }
        if ids.count > cap {
            ids = Array(ids.prefix(cap))
        }
        let real = ids.count
        let paddedLen = min(max(1, (real + multiple - 1) / multiple) * multiple, cap)

        var mask = Array(repeating: Int32(1), count: real)
        if paddedLen > real {
            ids.append(contentsOf: repeatElement(Self.padTokenId, count: paddedLen - real))
            mask.append(contentsOf: repeatElement(Int32(0), count: paddedLen - real))
        }

        return (
            MLXArray(ids).reshaped(1, paddedLen),
            MLXArray(mask).reshaped(1, paddedLen)
        )
    }

    public static func positions(attentionMask: MLXArray) -> MLXArray {
        let mask32 = attentionMask.asType(.int32)
        let cum = cumsum(mask32, axis: -1) - Int32(1)
        return which(mask32 .== Int32(0), MLXArray(Int32(1)), cum)
    }

    public static func prepareTextIds(length: Int) -> MLXArray {
        let zeros = MLXArray.zeros([length], dtype: .float32)
        let pos = MLXArray(Int32(0) ..< Int32(length)).asType(.float32)
        return stacked([zeros, zeros, zeros, pos], axis: 1)
    }

    /// Runs the decoder stack on pre-tokenized inputs and stacks the 8 tapped layers into
    /// `[B, L, 20480]` (`bfloat16`) plus `[L, 4]` (`float32`) text RoPE ids.
    public func encode(inputIds: MLXArray, attentionMask: MLXArray) -> Flux3EncodedPrompt {
        let posIds = Self.positions(attentionMask: attentionMask)
        let tapLayers = Flux3Constants.textOutputHiddenIndices.map { $0 - 1 }
        let tapped = encoder.tappedLayerOutputs(
            inputIds: inputIds,
            attentionMask: attentionMask,
            positionIds: posIds,
            tapLayers: tapLayers
        )
        let stackedLayers = stacked(tapped, axis: 1)  // [B, 8, L, 2560]
        let b = stackedLayers.dim(0)
        let nLayers = stackedLayers.dim(1)
        let seqLen = stackedLayers.dim(2)
        let hiddenDim = stackedLayers.dim(3)
        let embeds = stackedLayers
            .transposed(0, 2, 1, 3)
            .reshaped(b, seqLen, nLayers * hiddenDim)
            .asType(.bfloat16)
        return Flux3EncodedPrompt(
            textTokens: embeds,
            textIds: Self.prepareTextIds(length: seqLen)
        )
    }

    public func encodePrompt(_ prompt: String) -> Flux3EncodedPrompt {
        let (inputIds, attentionMask) = tokenize(prompt)
        return encode(inputIds: inputIds, attentionMask: attentionMask)
    }
}
