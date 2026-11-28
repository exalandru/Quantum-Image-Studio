import Foundation
import MLX

/// Supported diffusion model families in `QISEngine`.
public enum QISModelFamily: String, Codable, CaseIterable, Sendable {
    case krea2 = "krea2"
    case ideogram4 = "ideogram4"
    case h3image = "h3image"
    case qwen21 = "qwen21"
    case flux3 = "flux3"
    case anima = "anima"
    case fibo2 = "fibo2"
    case moss = "moss"

    public static let allNames: [String] = allCases.map(\.rawValue)
}

/// Logical component names in a converted QIS model directory (`qis-model.json`).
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
}

/// Single source of truth for per-family quantization predicates, target dtypes, and the shared
/// MLX affine quantization function used by both `QISModelConverter` and parity tests.
public enum QISQuantizationPredicate {
    public static let predicateVersion = 1
    public static let defaultGroupSize = 64
    public static let supportedBits: Set<Int> = [8, 6, 4]

    /// Allowed quantization bit widths for a specific model family.
    /// Anima allows 8 and 6 bits only (4-bit degrades Anima severely).
    public static func supportedBits(for family: QISModelFamily) -> Set<Int> {
        switch family {
        case .anima:
            return AnimaConstants.allowedQuantizationBits
        case .krea2, .ideogram4, .h3image, .qwen21, .flux3, .fibo2, .moss:
            return supportedBits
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
        case .vae, .tokenizer, .t5Tokenizer, .textConditioner:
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

            case .h3image:
                // Matches `H3ImageTransformer.shouldQuantizeWeight`: quantize block & refiner
                // linears only; keep `proj_in`, `context_embedder`, `time_embedder`, `norm_out`,
                // and `pdd_proj_out` unquantized.
                return key.hasPrefix("transformer_blocks.")
                    || key.hasPrefix("token_refiner.refiner_blocks.")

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

// MARK: - Manifest Schema (`qis-model.json`)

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

    /// Minimum converted format version required by each family.
    /// Qwen-Image 2.1 requires v2 (includes the Qwen3-VL vision tower for reference-image editing).
    /// Other families remain compatible with v1 converted directories.
    public static func minimumFormatVersion(for family: QISModelFamily) -> Int {
        switch family {
        case .qwen21, .fibo2: return 2
        case .krea2, .ideogram4, .h3image, .flux3, .anima, .moss: return 1
        }
    }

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

    public static func load(from directory: URL) throws -> QISModelManifest {
        let url = directory.appendingPathComponent(Self.filename)
        let data = try Data(contentsOf: url)
        let manifest = try JSONDecoder().decode(QISModelManifest.self, from: data)
        let minVersion: Int
        if let fam = QISModelFamily(rawValue: manifest.family) {
            minVersion = Self.minimumFormatVersion(for: fam)
        } else {
            minVersion = Self.currentFormatVersion
        }
        guard manifest.formatVersion >= minVersion && manifest.formatVersion <= Self.currentFormatVersion else {
            throw QISModelFormatError.unsupportedFormatVersion(manifest.formatVersion)
        }
        guard QISQuantizationPredicate.supportedBits.contains(manifest.bits) else {
            throw QISModelFormatError.invalidBits(manifest.bits)
        }
        if let fam = QISModelFamily(rawValue: manifest.family),
           !QISQuantizationPredicate.supportedBits(for: fam).contains(manifest.bits)
        {
            throw QISModelFormatError.invalidBits(manifest.bits)
        }
        return manifest
    }

    public func write(to directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        let url = directory.appendingPathComponent(Self.filename)
        try data.write(to: url, options: .atomic)
    }
}

public enum QISModelFormatError: Error, CustomStringConvertible {
    case missingManifest(URL)
    case unsupportedFormatVersion(Int)
    case invalidBits(Int)
    case familyMismatch(expected: QISModelFamily, got: String)
    case missingComponent(String, URL)
    case missingFile(URL)

    public var description: String {
        switch self {
        case .missingManifest(let url):
            return "missing \(QISModelManifest.filename) in converted model directory: \(url.path)"
        case .unsupportedFormatVersion(let v):
            return "unsupported qis-model.json formatVersion \(v) (expected \(QISModelManifest.currentFormatVersion))"
        case .invalidBits(let b):
            return "unsupported quantization bits \(b) (expected 8, 6, or 4)"
        case .familyMismatch(let expected, let got):
            return "converted model family mismatch: expected '\(expected.rawValue)', got '\(got)'"
        case .missingComponent(let name, let dir):
            return "converted model in \(dir.path) is missing component '\(name)'"
        case .missingFile(let url):
            return "converted model file missing on disk: \(url.path)"
        }
    }
}

/// Validated converted-model directory handle exposing component shard URLs, VAE URL, and tokenizer dir.
public struct QISConvertedModel: Sendable {
    public let directory: URL
    public let manifest: QISModelManifest

    public init(directory: URL, expectedFamily: QISModelFamily? = nil) throws {
        let manifestURL = directory.appendingPathComponent(QISModelManifest.filename)
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw QISModelFormatError.missingManifest(directory)
        }
        let manifest = try QISModelManifest.load(from: directory)
        if let expectedFamily, manifest.family != expectedFamily.rawValue {
            throw QISModelFormatError.familyMismatch(expected: expectedFamily, got: manifest.family)
        }
        self.directory = directory
        self.manifest = manifest
    }

    public var bits: Int { manifest.bits }
    public var groupSize: Int { manifest.groupSize }

    public var tokenizerDirectory: URL {
        directory.appendingPathComponent("tokenizer", isDirectory: true)
    }

    public var t5TokenizerDirectory: URL {
        directory.appendingPathComponent("t5_tokenizer", isDirectory: true)
    }

    /// Returns all `.safetensors` shard URLs listed for a component in `qis-model.json`,
    /// verifying each file exists on disk.
    public func safetensorsURLs(for component: QISComponentName) throws -> [URL] {
        guard let comp = manifest.components[component.rawValue] else {
            throw QISModelFormatError.missingComponent(component.rawValue, directory)
        }
        let urls = comp.files
            .filter { $0.path.hasSuffix(".safetensors") }
            .map { directory.appendingPathComponent($0.path) }
        guard !urls.isEmpty else {
            throw QISModelFormatError.missingComponent(component.rawValue, directory)
        }
        for url in urls {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw QISModelFormatError.missingFile(url)
            }
        }
        return urls
    }

    /// Validates that every file listed in `qis-model.json` exists on disk.
    public func validateFilesExist() throws {
        for (_, comp) in manifest.components {
            for file in comp.files {
                let url = directory.appendingPathComponent(file.path)
                guard FileManager.default.fileExists(atPath: url.path) else {
                    throw QISModelFormatError.missingFile(url)
                }
            }
        }
    }
}
