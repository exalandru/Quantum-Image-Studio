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

    /// Store form: the tokenizer was built from the job's files (`TokenizerLoading`).
    public init(tokenizer: any Tokenizer, encoder: Qwen3TextEncoder) {
        self.tokenizer = tokenizer
        self.encoder = encoder
    }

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
        tokenizer: any Tokenizer,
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
        self.init(tokenizer: tokenizer, encoder: encoder)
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

    public static func formatPrompt(_ prompt: String, numImages: Int = 0) -> String {
        if numImages == 0 {
            return "<|im_start|>system\n\(Qwen21Constants.sysPrompt)<|im_end|>\n"
                + "<|im_start|>user\n\(prompt)<|im_end|>\n"
                + "<|im_start|>assistant\n"
        }
        var replace = "<image1><|vision_start|><|image_pad|><|vision_end|>"
        if numImages >= 2 {
            for i in 2 ... numImages {
                replace += " <image\(i)><|vision_start|><|image_pad|><|vision_end|>"
            }
        }
        return "<|im_start|>system\n\(Qwen21Constants.sysPrompt)<|im_end|>\n"
            + "<|im_start|>user\n\(replace)\(prompt)<|im_end|>\n"
            + "<|im_start|>assistant\n"
    }

    public static func tokenize(_ prompt: String, with tokenizer: any Tokenizer) -> [Int32] {
        let formatted = formatPrompt(prompt, numImages: 0)
        let ids = tokenizer.encode(text: formatted, addSpecialTokens: true)
        return ids.map { Int32($0) }
    }

    public func tokenize(_ prompt: String) -> (inputIds: MLXArray, attentionMask: MLXArray) {
        let ids = Self.tokenize(prompt, with: tokenizer)
        let inputIds = MLXArray(ids).reshaped(1, ids.count)
        let attentionMask = MLXArray.ones([1, ids.count], dtype: .int32)
        return (inputIds, attentionMask)
    }

    /// Tokenizes a multimodal edit prompt and expands each `<|image_pad|>` token into
    /// `(t * h * w) / (mergeSize * mergeSize)` pad tokens, returning `inputIds`, `attentionMask`,
    /// and `mmTokenTypeIds` matching `Qwen3VLProcessor.__call__`.
    public func tokenizeMultimodal(
        _ prompt: String,
        imageGridTHW: [(t: Int, h: Int, w: Int)],
        mergeSize: Int = Qwen21ReferenceImages.visionMergeSize
    ) -> (inputIds: MLXArray, attentionMask: MLXArray, mmTokenTypeIds: [Int32]) {
        let formatted = Self.formatPrompt(prompt, numImages: imageGridTHW.count)
        let rawIds = tokenizer.encode(text: formatted, addSpecialTokens: true).map { Int32($0) }
        let mergeUnit = mergeSize * mergeSize
        var expanded: [Int32] = []
        var mmTypes: [Int32] = []
        var imageIdx = 0
        for id in rawIds {
            if id == Qwen21Constants.imagePadTokenId {
                precondition(imageIdx < imageGridTHW.count, "More <|image_pad|> placeholders than reference images")
                let g = imageGridTHW[imageIdx]
                imageIdx += 1
                let tokenCount = (g.t * g.h * g.w) / mergeUnit
                expanded.append(contentsOf: repeatElement(Qwen21Constants.imagePadTokenId, count: tokenCount))
                mmTypes.append(contentsOf: repeatElement(Int32(1), count: tokenCount))
            } else {
                expanded.append(id)
                mmTypes.append(0)
            }
        }
        precondition(imageIdx == imageGridTHW.count, "Fewer <|image_pad|> placeholders than reference images")
        let inputIds = MLXArray(expanded).reshaped(1, expanded.count)
        let attentionMask = MLXArray.ones([1, expanded.count], dtype: .int32)
        return (inputIds, attentionMask, mmTypes)
    }

    /// Runs the decoder stack and extracts the post-drop prompt embeddings, attention mask, and image pad mask.
    public func encode(inputIds: MLXArray, attentionMask: MLXArray? = nil) -> Qwen21EncodedPrompt {
        let mask = attentionMask ?? MLXArray.ones(inputIds.shape, dtype: .int32)
        let finalLayer = encoder.tappedLayerOutputs(
            inputIds: inputIds,
            attentionMask: mask,
            tapLayers: [encoder.config.numHiddenLayers - 1]
        )[0]
        return Self.extractPromptOutputs(finalLayer: finalLayer, inputIds: inputIds, attentionMask: mask)
    }

    /// Multimodal conditioning path (vision tower + DeepStack + 3D mRoPE) for reference-image editing.
    public func encodeMultimodal(
        prompt: String,
        visionImages: [RGBImageU8]
    ) -> (
        encoded: Qwen21EncodedPrompt,
        visionInputs: Qwen21VisionInputs,
        inputIds: MLXArray,
        mmTokenTypeIds: [Int32],
        positionIds: MLXArray,
        imageEmbeds: MLXArray,
        deepstackEmbeds: [MLXArray]
    ) {
        let visionInputs = Qwen21ReferenceImages.preprocessVisionImages(visionImages)
        let (inputIds, attentionMask, mmTypes) = tokenizeMultimodal(
            prompt,
            imageGridTHW: visionInputs.imageGridTHW
        )
        let (finalLayer, imageEmbeds, deepstackEmbeds, positionIds) = encoder.forwardMultimodal(
            inputIds: inputIds,
            attentionMask: attentionMask,
            pixelValues: visionInputs.pixelValues,
            imageGridTHW: visionInputs.imageGridTHW,
            mmTokenTypeIds: mmTypes,
            imageTokenId: Qwen21Constants.imagePadTokenId
        )
        let encoded = Self.extractPromptOutputs(
            finalLayer: finalLayer,
            inputIds: inputIds,
            attentionMask: attentionMask
        )
        return (encoded, visionInputs, inputIds, mmTypes, positionIds, imageEmbeds, deepstackEmbeds)
    }

    private static func extractPromptOutputs(
        finalLayer: MLXArray,
        inputIds: MLXArray,
        attentionMask: MLXArray
    ) -> Qwen21EncodedPrompt {
        let maskRow = attentionMask[0].asType(.int32)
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

    /// Full text-to-image or multimodal conditioning path.
    public func encodePrompt(_ prompt: String, images: [RGBImageU8] = []) -> Qwen21EncodedPrompt {
        if images.isEmpty {
            let (inputIds, attentionMask) = tokenize(prompt)
            return encode(inputIds: inputIds, attentionMask: attentionMask)
        }
        return encodeMultimodal(prompt: prompt, visionImages: images).encoded
    }
}
