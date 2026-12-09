import Foundation
import Hub
import MLX
import Tokenizers

/// Bria Fibo 2.0 text & multimodal conditioner wrapping `Qwen3TextEncoder` (`Qwen3TextConfig.fibo2`,
/// 35 decoder layers + 24-layer vision tower) and the offline Qwen3-VL tokenizer.
///
/// Exact port of `Fibo2PromptEncoder` (`mflux/models/fibo2/model/fibo2_text_encoder/prompt_encoder.py`).
public final class Fibo2Conditioner {
    public static let imagePadTokenId: Int32 = 151_655
    /// Six 3-layer bundles: bundle 0 feeds the Perceiver; bundles 1..5 feed injection blocks 6, 14, 22, 30, 38.
    public static let outputLayers: [[Int]] = [
        [9, 20, 31],
        [5, 16, 27],
        [7, 18, 29],
        [9, 20, 31],
        [11, 22, 33],
        [13, 24, 35],
    ]

    public let encoder: Qwen3TextEncoder
    private let tokenizer: any Tokenizer

    public init(processorDirectory: URL, encoder: Qwen3TextEncoder) throws {
        self.tokenizer = try Qwen21Conditioner.loadTokenizer(from: processorDirectory)
        self.encoder = encoder
    }

    public init(tokenizer: any Tokenizer, encoder: Qwen3TextEncoder) {
        self.tokenizer = tokenizer
        self.encoder = encoder
    }

    public convenience init(paths: Fibo2ModelPaths, config: Qwen3TextConfig = .fibo2) throws {
        let encoder = try Qwen3TextEncoder(directory: paths.textEncoderDir, config: config)
        try self.init(processorDirectory: paths.processorDir, encoder: encoder)
    }

    public convenience init(
        converted: QISStoreModel,
        config: Qwen3TextConfig = .fibo2
    ) throws {
        let shards = try converted.safetensorsURLs(for: .textEncoder)
        let tokenizer = try converted.tokenizer()
        let encoder = try Qwen3TextEncoder(
            prequantizedShards: shards,
            bits: try converted.bits(for: .textEncoder),
            groupSize: try converted.groupSize(for: .textEncoder),
            config: config
        )
        self.init(tokenizer: tokenizer, encoder: encoder)
    }

    /// Tokenizes a formatted (or edit-wrapped) prompt, expanding `<|image_pad|>` slots when `imageGridTHW` is provided,
    /// and truncating to `Fibo2Constants.maxPromptLength`.
    public func tokenize(
        formattedPrompt: String,
        imageGridTHW: [(t: Int, h: Int, w: Int)]? = nil,
        mergeSize: Int = Fibo2ReferenceImages.visionMergeSize
    ) -> MLXArray {
        let templated = Fibo2PromptFormat.applyChatTemplate(formattedPrompt)
        let rawIds = tokenizer.encode(text: templated, addSpecialTokens: true).map { Int32($0) }
        var expanded: [Int32] = []
        expanded.reserveCapacity(rawIds.count)
        let mergeUnit = mergeSize * mergeSize
        var imageIdx = 0
        for id in rawIds {
            if id == Self.imagePadTokenId, let grids = imageGridTHW {
                precondition(imageIdx < grids.count, "More <|image_pad|> placeholders than reference images")
                let g = grids[imageIdx]
                imageIdx += 1
                let count = (g.t * g.h * g.w) / mergeUnit
                expanded.append(contentsOf: repeatElement(Self.imagePadTokenId, count: count))
            } else {
                expanded.append(id)
            }
        }
        if expanded.count > Fibo2Constants.maxPromptLength {
            expanded = Array(expanded.prefix(Fibo2Constants.maxPromptLength))
        }
        return MLXArray(expanded).reshaped(1, expanded.count)
    }

    /// Runs Qwen3-VL (with optional vision inputs) and builds the `[1, 6, L, 7680]` unit-RMS-normalized
    /// bundle tensor matching `Fibo2PromptEncoder.encode_prompt`.
    public func encodeFormatted(
        formattedPrompt: String,
        visionImages: [RGBImageU8]? = nil
    ) -> (embeds: MLXArray, inputIds: MLXArray, hiddenStates: [MLXArray], visionInputs: Fibo2VisionInputs?) {
        let visionInputs: Fibo2VisionInputs? = (visionImages != nil && !visionImages!.isEmpty)
            ? Fibo2ReferenceImages.preprocessVisionImages(visionImages!)
            : nil
        let inputIds = tokenize(
            formattedPrompt: formattedPrompt,
            imageGridTHW: visionInputs?.imageGridTHW
        )
        let hs = encoder.allHiddenStatesMultimodal(
            inputIds: inputIds,
            pixelValues: visionInputs?.pixelValues,
            imageGridTHW: visionInputs?.imageGridTHW,
            imageTokenId: Self.imagePadTokenId
        )
        let embeds = Self.bundleHiddenStates(hs)
        return (embeds, inputIds, hs, visionInputs)
    }

    /// High-level prompt + negative prompt encoding matching `_Fibo2Core._encode_prompts` and CFG defaults.
    public func encodePrompts(
        prompt: String,
        negativePrompt: String?,
        guidance: Float,
        referenceVisionImages: [RGBImageU8]?
    ) -> (promptEmbeds: MLXArray, negativeEmbeds: MLXArray?) {
        let hasRefs = (referenceVisionImages != nil && !referenceVisionImages!.isEmpty)
        let formatted: String
        if hasRefs {
            formatted = Fibo2PromptFormat.formatEditPrompt(prompt, numImages: referenceVisionImages!.count)
        } else {
            formatted = Fibo2PromptFormat.formatPrompt(prompt)
        }
        let promptEmbeds = encodeFormatted(formattedPrompt: formatted, visionImages: referenceVisionImages).embeds

        let negativeEmbeds: MLXArray?
        if guidance > 1.0 {
            let negText: String
            if let customNeg = negativePrompt, !customNeg.isEmpty {
                negText = customNeg
            } else {
                negText = hasRefs ? Fibo2PromptFormat.nullCaption : Fibo2PromptFormat.textToImageNegative
            }
            negativeEmbeds = encodeFormatted(formattedPrompt: negText, visionImages: nil).embeds
        } else {
            negativeEmbeds = nil
        }

        return (promptEmbeds, negativeEmbeds)
    }

    /// Normalizes each required layer to unit RMS in float32, concatenates 3 layers per bundle, and stacks axis 1.
    public static func bundleHiddenStates(_ hiddenStates: [MLXArray]) -> MLXArray {
        var normalized: [Int: MLXArray] = [:]
        for bundle in outputLayers {
            for layer in bundle where normalized[layer] == nil {
                normalized[layer] = unitRMS(hiddenStates[layer])
            }
        }
        let bundles = outputLayers.map { bundle in
            concatenated(bundle.map { normalized[$0]! }, axis: -1)
        }
        return stacked(bundles, axis: 1)
    }

    private static func unitRMS(_ states: MLXArray) -> MLXArray {
        let dtype = states.dtype
        let f32 = states.asType(.float32)
        let invRms = rsqrt(mean(f32 * f32, axis: -1, keepDims: true) + Float(1e-6))
        return (f32 * invRms).asType(dtype)
    }
}
