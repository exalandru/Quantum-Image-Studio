import Foundation
import MLX

/// Supported diffusion model families in `QISEngine`.
public enum QISModelFamily: String, Codable, CaseIterable, Sendable {
    case krea2 = "krea2"
    case ideogram4 = "ideogram4"
    case ideogram46 = "ideogram46"
    case h3image = "h3image"
    case qwen21 = "qwen21"
    case flux3 = "flux3"
    case anima = "anima"
    case fibo2 = "fibo2"
    case moss = "moss"
    /// LTX-2.5 distilled text/image-to-video with joint audio (`LTX25/`). Produces clips (MP4), not images.
    case ltx25 = "ltx25"

    public static let allNames: [String] = allCases.map(\.rawValue)
}

/// Logical component names: the first path segment of a store file (`transformer/...`) and the converter's output directories.
public enum QISComponentName: String, Codable, CaseIterable, Sendable {
    case textEncoder = "text_encoder"
    case textConditioner = "text_conditioner"
    case transformer = "transformer"
    case transformerAesthetic = "transformer_aesthetic"
    case transformerDev = "transformer_dev"
    case transformerTurbo = "transformer_turbo"
    case unconditionalTransformer = "unconditional_transformer"
    case vae = "vae"
    case tokenizer = "tokenizer"
    case t5Tokenizer = "t5_tokenizer"
    // LTX-2.5 (one model, one file map: `transformer/`, `text_encoder/`, `video_vae/`, `audio_vae/`, `upscaler/`, `tokenizer/`).
    case videoVae = "video_vae"
    case audioVae = "audio_vae"
    case upscaler = "upscaler"
}

/// Single source of truth for per-family quantization predicates, target dtypes, and the shared
/// MLX affine quantization function used by both `QISModelConverter` and parity tests.
public enum QISQuantizationPredicate {
    public static let predicateVersion = 1
    public static let defaultGroupSize = 64
    public static let supportedBits: Set<Int> = [8, 6, 4]

    /// Allowed quantization bit widths for a specific model family: every family offers 8, 6 and 4. Anima and LTX-2.5 at 4 are
    /// MIXED 4-bit (the bulk Linears at 4, the sensitive kinds at 8; `AnimaQuantPolicy`, `LTXQuantPredicate`): a uniform 4-bit
    /// Anima degrades severely (`8967a1a`).
    public static func supportedBits(for family: QISModelFamily) -> Set<Int> {
        switch family {
        case .anima:
            return AnimaConstants.allowedQuantizationBits
        case .krea2, .ideogram4, .ideogram46, .h3image, .qwen21, .flux3, .fibo2, .moss, .ltx25:
            return supportedBits
        }
    }

    /// The width one tensor is stored at inside a model converted at `requested` bits: the request itself, except where a family
    /// keeps a sensitive kind at 8 inside a 4-bit model (Anima: `AnimaQuantPolicy`). LTX-2.5 has its own table (`LTXQuantPredicate`).
    public static func storedBits(
        family: QISModelFamily,
        component: QISComponentName,
        key: String,
        requested bits: Int
    ) -> Int {
        switch family {
        case .anima:
            return AnimaQuantPolicy.storedBits(component: component, key: key, requested: bits)
        default:
            return bits
        }
    }

    /// Quantizes a 2D weight tensor (cast to `bfloat16` if needed) to MLX affine `bits`-bit
    /// with `groupSize`, returning `(weight, scales, biases)`.
    ///
    /// Both `QISModelConverter` and at-load parity tests call this exact function so converted
    /// models and at-load quantization are bit-identical.
    public static func quantizeWeight(
        _ weight: MLXArray,
        bits: Int,
        groupSize: Int = defaultGroupSize
    ) -> (wq: MLXArray, scales: MLXArray, biases: MLXArray) {
        let bf16 = weight.dtype == .bfloat16 ? weight : weight.asType(.bfloat16)
        let (wq, scales, qBiases) = quantized(
            bf16,
            groupSize: groupSize,
            bits: bits,
            mode: .affine
        )
        guard let qBiases else {
            preconditionFailure("MLX affine quantization must produce biases")
        }
        return (wq, scales, qBiases)
    }

    /// Dequantizes an Ideogram 4 FP8 (E4M3) weight + per-row scale to `bfloat16`,
    /// matching `Fp8Linear.callAsFunction` exactly.
    public static func dequantizeFP8(weight: MLXArray, weightScale: MLXArray) -> MLXArray {
        fromFP8(weight, dtype: .bfloat16) * weightScale.asType(.bfloat16).expandedDimensions(axis: 1)
    }

    /// Returns whether a tensor `(key, shape)` in `(family, component)` should be affine-quantized.
    public static func shouldQuantize(
        family: QISModelFamily,
        component: QISComponentName,
        key: String,
        shape: [Int],
        groupSize: Int = defaultGroupSize
    ) -> Bool {
        guard key.hasSuffix(".weight"), shape.count == 2, shape[1] % groupSize == 0 else {
            return false
        }

        switch component {
        case .vae, .tokenizer, .t5Tokenizer, .textConditioner, .videoVae, .audioVae, .upscaler:
            return false

        case .textEncoder:
            // All 6 families share Qwen3TextEncoder; Qwen-Image 2.1 also includes the Qwen3-VL
            // vision tower (`model.visual.*`). Quantize all 2D linears with `shape[1] % 64 == 0`;
            // keep token/vision position embeddings (`embed_tokens.weight`, `pos_embed.weight`) in bf16.
            if key.hasSuffix("embed_tokens.weight") || key.hasSuffix("pos_embed.weight") {
                return false
            }
            return true

        case .transformer, .unconditionalTransformer, .transformerAesthetic, .transformerDev, .transformerTurbo:
            switch family {
            case .krea2:
                // Keep patch input proj (`first.`), timestep MLP/proj (`tmlp.`, `tproj.`),
                // and final output head (`last.`) in bfloat16. `txtfusion.projector.weight`
                // has inFeatures=12 (not divisible by 64) so it is also excluded above.
                let excluded = ["first.", "tmlp.", "tproj.", "last."]
                if excluded.contains(where: { key.hasPrefix($0) }) {
                    return false
                }
                return true

            case .qwen21:
                // Matches `Qwen21WeightDefinition.quantization_predicate` and `Qwen21Transformer`.
                return true

            case .flux3:
                // Matches `Flux3KleinWeightDefinition.quantization_predicate` and `Flux3Transformer`.
                return true

            case .fibo2:
                // Matches `Fibo2WeightDefinition.quantization_predicate`: every 2D `.weight` with `shape[1] % 64 == 0`.
                return true

            case .moss:
                // Matches `MOSSImageWeightDefinition.quantization_predicate`: every 2D `.weight` with `shape[1] % 64 == 0`.
                return true

            case .anima:
                // Matches `AnimaWeightDefinition.quantization_predicate`: every 2D `.weight`
                // with `shape[1] % 64 == 0` (`patch_embed.proj.weight` has in=68 so excluded above).
                return true

            case .ltx25:
                // LTX-2.5 is quantized by `LTXConverter` (per Linear kind, `LTXQuantPredicate`), never by this predicate.
                return false

            case .h3image:
                // Matches `H3ImageTransformer.shouldQuantizeWeight`: quantize block & refiner
                // linears only; keep `proj_in`, `context_embedder`, `time_embedder`, `norm_out`,
                // and `pdd_proj_out` unquantized.
                return key.hasPrefix("transformer_blocks.")
                    || key.hasPrefix("token_refiner.refiner_blocks.")

            case .ideogram46:
                // Ideogram 4 exclusions plus the reference path (plan I-D2): `reference_latent_indicator.` is an Embedding(2, 4608) with a
                // `.weight` key and 4608 % 64 == 0, so without this entry it would be quantized and the lookup would break;
                // `ref_latent_proj.` (512 -> 4608, 4.7 MB in bf16) stays bf16. Attention is already fused (`attention.qkv`, `attention.o`).
                let excluded = [
                    "embed_image_indicator.",
                    "reference_latent_indicator.",
                    "ref_latent_proj.",
                    "input_proj.",
                    "t_embedding.",
                    "adaln_proj.",
                    "final_layer.",
                ]
                if excluded.contains(where: { key.hasPrefix($0) }) {
                    return false
                }
                return true

            case .ideogram4:
                // Keep embedding table (`embed_image_indicator.`), input proj (`input_proj.`),
                // timestep embedding (`t_embedding.`), AdaLN proj (`adaln_proj.`), and output
                // head (`final_layer.`) in bfloat16.
                let excluded = [
                    "embed_image_indicator.",
                    "input_proj.",
                    "t_embedding.",
                    "adaln_proj.",
                    "final_layer.",
                ]
                if excluded.contains(where: { key.hasPrefix($0) }) {
                    return false
                }
                return true
            }
        }
    }

    /// Target safetensors dtype for an unquantized (passthrough) tensor in `(family, component)`.
    public static func denseTargetDType(
        family: QISModelFamily,
        component: QISComponentName,
        key: String,
        originalDType: SafetensorsDType
    ) -> SafetensorsDType {
        if originalDType.isFP8 {
            return .bf16
        }
        if family == .h3image && component == .transformer {
            let fp32Prefixes = ["proj_in.", "time_embedder.", "pdd_proj_out."]
            if fp32Prefixes.contains(where: { key.hasPrefix($0) }) {
                return .f32
            }
            return .bf16
        }
        return originalDType
    }

    /// Expected quantized shapes for a 2D weight `[outFeatures, inFeatures]`.
    public static func quantizedShapes(
        originalShape: [Int],
        bits: Int,
        groupSize: Int = defaultGroupSize
    ) -> (weight: [Int], scales: [Int], biases: [Int]) {
        precondition(originalShape.count == 2)
        let outFeatures = originalShape[0]
        let inFeatures = originalShape[1]
        precondition(inFeatures % groupSize == 0)
        precondition((inFeatures * bits) % 32 == 0)
        let packedIn = (inFeatures * bits) / 32
        let numGroups = inFeatures / groupSize
        return (
            weight: [outFeatures, packedIn],
            scales: [outFeatures, numGroups],
            biases: [outFeatures, numGroups]
        )
    }
}

// MARK: - Converter output record (`qis-model.json`)
//
// The converter writes this record next to the components it produced (paths, bytes, sha256, bits, group size). The engine never
// reads it back: the app turns it into a store manifest, and a job names files by logical path (`ModelFiles`).

public struct QISManifestFile: Codable, Sendable, Equatable {
    public let path: String
    public let bytes: Int64
    public let sha256: String

    public init(path: String, bytes: Int64, sha256: String) {
        self.path = path
        self.bytes = bytes
        self.sha256 = sha256
    }
}

public struct QISComponentManifest: Codable, Sendable, Equatable {
    public let quantized: Bool
    public let bits: Int?
    public let groupSize: Int?
    public let files: [QISManifestFile]
    public let totalBytes: Int64

    public init(
        quantized: Bool,
        bits: Int? = nil,
        groupSize: Int? = nil,
        files: [QISManifestFile],
        totalBytes: Int64
    ) {
        self.quantized = quantized
        self.bits = bits
        self.groupSize = groupSize
        self.files = files
        self.totalBytes = totalBytes
    }
}

public struct QISModelManifest: Codable, Sendable, Equatable {
    public static let currentFormatVersion = 2
    public static let filename = "qis-model.json"

    public let formatVersion: Int
    public let family: String
    public let modelId: String
    public let sourceRepo: String
    public let sourceRevision: String
    public let bits: Int
    public let groupSize: Int
    public let predicateVersion: Int
    public let components: [String: QISComponentManifest]

    public init(
        formatVersion: Int = QISModelManifest.currentFormatVersion,
        family: QISModelFamily,
        modelId: String,
        sourceRepo: String,
        sourceRevision: String,
        bits: Int,
        groupSize: Int = QISQuantizationPredicate.defaultGroupSize,
        predicateVersion: Int = QISQuantizationPredicate.predicateVersion,
        components: [String: QISComponentManifest]
    ) {
        self.formatVersion = formatVersion
        self.family = family.rawValue
        self.modelId = modelId
        self.sourceRepo = sourceRepo
        self.sourceRevision = sourceRevision
        self.bits = bits
        self.groupSize = groupSize
        self.predicateVersion = predicateVersion
        self.components = components
    }

    public var totalBytes: Int64 {
        components.values.reduce(0) { $0 + $1.totalBytes }
    }

    public func write(to directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        let url = directory.appendingPathComponent(Self.filename)
        try data.write(to: url, options: .atomic)
    }
}
