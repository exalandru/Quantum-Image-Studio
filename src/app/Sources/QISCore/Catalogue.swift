import Foundation

public enum ModelFamily: String, Codable, Equatable, Sendable, CaseIterable {
    case krea2
    case ideogram4
    case h3image
    case qwen21
    case flux3
    case anima
    case fibo2
    case moss
    case realesrgan
    case qwen
    case sd35
    case unknown
}

public enum ModelStatus: String, Codable, Equatable, Sendable {
    /// Runnable by the native engine today.
    case available
    /// Planned for a future phase (history preserved, not runnable yet).
    case planned
    /// Retired from QDS (history preserved, never runnable).
    case retired
}

public struct SizeRules: Codable, Equatable, Sendable {
    public var minDimension: Int
    public var maxDimension: Int?
    public var multiple: Int
    public var defaultWidth: Int
    public var defaultHeight: Int

    public init(
        minDimension: Int,
        maxDimension: Int?,
        multiple: Int,
        defaultWidth: Int,
        defaultHeight: Int
    ) {
        self.minDimension = minDimension
        self.maxDimension = maxDimension
        self.multiple = multiple
        self.defaultWidth = defaultWidth
        self.defaultHeight = defaultHeight
    }

    public func validate(width: Int, height: Int) throws {
        for (name, value) in [("width", width), ("height", height)] {
            if value < minDimension {
                throw CatalogueRequestError.invalidDimension(
                    "\(name) (\(value)) must be >= \(minDimension)"
                )
            }
            if let maxDim = maxDimension, value > maxDim {
                throw CatalogueRequestError.invalidDimension(
                    "\(name) (\(value)) must be <= \(maxDim)"
                )
            }
            if value % multiple != 0 {
                throw CatalogueRequestError.invalidDimension(
                    "\(name) (\(value)) must be a multiple of \(multiple)"
                )
            }
        }
    }
}

public struct ModelCapabilities: Codable, Equatable, Sendable {
    public var supportsNegativePrompt: Bool
    public var supportsGuidance: Bool
    public var supportsImageToImage: Bool
    public var maxReferenceImages: Int
    public var defaultGuidance: Double?
    public var guidanceMin: Double?
    public var guidanceMax: Double?
    public var stepsMin: Int?
    public var stepsMax: Int?
    public var defaultSteps: Int
    public var samplers: [String]
    public var defaultSampler: String?
    public var presets: [String]
    public var defaultPreset: String?
    public var variants: [String]
    public var defaultVariant: String?
    public var sizeRules: SizeRules
    public var defaultMinArea: Int?
    public var minAreaMinimum: Int?

    public var supportsReferenceImages: Bool { maxReferenceImages > 0 }

    public init(
        supportsNegativePrompt: Bool,
        supportsGuidance: Bool = false,
        supportsImageToImage: Bool = false,
        maxReferenceImages: Int = 0,
        defaultGuidance: Double? = nil,
        guidanceMin: Double? = nil,
        guidanceMax: Double? = nil,
        stepsMin: Int? = nil,
        stepsMax: Int? = nil,
        defaultSteps: Int,
        samplers: [String] = [],
        defaultSampler: String? = nil,
        presets: [String] = [],
        defaultPreset: String? = nil,
        variants: [String] = [],
        defaultVariant: String? = nil,
        sizeRules: SizeRules,
        defaultMinArea: Int? = nil,
        minAreaMinimum: Int? = nil
    ) {
        self.supportsNegativePrompt = supportsNegativePrompt
        self.supportsGuidance = supportsGuidance
        self.supportsImageToImage = supportsImageToImage
        self.maxReferenceImages = maxReferenceImages
        self.defaultGuidance = defaultGuidance
        self.guidanceMin = guidanceMin
        self.guidanceMax = guidanceMax
        self.stepsMin = stepsMin
        self.stepsMax = stepsMax
        self.defaultSteps = defaultSteps
        self.samplers = samplers
        self.defaultSampler = defaultSampler
        self.presets = presets
        self.defaultPreset = defaultPreset
        self.variants = variants
        self.defaultVariant = defaultVariant
        self.sizeRules = sizeRules
        self.defaultMinArea = defaultMinArea
        self.minAreaMinimum = minAreaMinimum
    }
}

public enum ReferenceImageBehavior: Equatable, Sendable {
    case edit(maxImages: Int)
    case imageToImage
    case unsupported
}

/// A licence-gated Hugging Face repository: downloading needs an access token whose account accepted the licence on the model page.
public struct Gate: Codable, Equatable, Sendable {
    public var repoID: String
    /// The pinned revision of the repository (the probe resolves a file of exactly this revision).
    public var revision: String
    /// A WEIGHT file of the repository that the install really downloads. Never the README: it answers 200 before the licence is accepted.
    public var probeFile: String
    public var modelPage: URL

    public init(repoID: String, revision: String, probeFile: String) {
        self.repoID = repoID
        self.revision = revision
        self.probeFile = probeFile
        self.modelPage = URL(string: "https://huggingface.co/\(repoID)")!
    }
}

public struct ModelEntry: Codable, Equatable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var subtitle: String
    public var family: ModelFamily
    public var status: ModelStatus
    public var hfRepoID: String?
    public var snapshotRevision: String?
    /// Required file paths relative to the HF snapshot directory (exact files read by `QISModelConverter`).
    public var requiredFiles: [String]
    /// Separate HF repository for external text encoder (H3-Image: `MiniMaxAI/MiniMax-H3`).
    public var externalTextEncoderRepoID: String?
    /// Revision for the external text-encoder repository.
    public var externalTextEncoderRevision: String?
    /// Subdirectory prefix within the external text-encoder repository (e.g. `"FL2VA/text_encoder"`).
    public var externalTextEncoderPathPrefix: String?
    /// Fixed file paths relative to the external text-encoder directory (H3-Image: `config.json` and the
    /// shard index). Weight shards are NOT listed: they are derived from the index (see `externalTextEncoderKeptLayers`).
    public var externalTextEncoderFiles: [String]
    /// When set, only the language-model layers `0..<N` (plus the embeddings) are used by the engine, so only
    /// the shards of the downloaded index that hold those keys are fetched. `nil`: every shard of the index.
    public var externalTextEncoderKeptLayers: Int?
    /// Separate HF repository for shared companion files (Anima: `circlestone-labs/Anima-Base-v1.0-Diffusers`).
    public var companionRepoID: String?
    /// Revision for the companion repository.
    public var companionRevision: String?
    /// Required file paths relative to the companion snapshot directory (Anima: VAE + tokenizers).
    public var companionFiles: [String]
    /// Allowed quantization precisions (descending, e.g. `[8, 6, 4]`, or `[8, 6]` for Anima).
    public var allowedPrecisions: [Int]
    /// Approximate total download size of the official source weights in bytes.
    public var downloadSizeBytes: Int64
    public var licenceName: String
    public var licenceURL: String?
    /// Licence-gated repositories, probed in order before anything downloads. Empty: nothing to accept.
    public var gates: [Gate]
    public var capabilities: ModelCapabilities
    /// QDS model keys that map onto this entry.
    public var qdsModelIDs: [String]

    public var requiresExternalTextEncoder: Bool {
        !externalTextEncoderFiles.isEmpty
    }

    public var requiresCompanion: Bool {
        !companionFiles.isEmpty
    }

    public init(
        id: String,
        label: String,
        subtitle: String = "",
        family: ModelFamily,
        status: ModelStatus,
        hfRepoID: String?,
        snapshotRevision: String?,
        requiredFiles: [String],
        externalTextEncoderRepoID: String? = nil,
        externalTextEncoderRevision: String? = nil,
        externalTextEncoderPathPrefix: String? = nil,
        externalTextEncoderFiles: [String] = [],
        externalTextEncoderKeptLayers: Int? = nil,
        companionRepoID: String? = nil,
        companionRevision: String? = nil,
        companionFiles: [String] = [],
        allowedPrecisions: [Int] = [8, 6, 4],
        downloadSizeBytes: Int64 = 0,
        licenceName: String = "",
        licenceURL: String? = nil,
        gates: [Gate] = [],
        capabilities: ModelCapabilities,
        qdsModelIDs: [String]
    ) {
        self.id = id
        self.label = label
        self.subtitle = subtitle
        self.family = family
        self.status = status
        self.hfRepoID = hfRepoID
        self.snapshotRevision = snapshotRevision
        self.requiredFiles = requiredFiles
        self.externalTextEncoderRepoID = externalTextEncoderRepoID
        self.externalTextEncoderRevision = externalTextEncoderRevision
        self.externalTextEncoderPathPrefix = externalTextEncoderPathPrefix
        self.externalTextEncoderFiles = externalTextEncoderFiles
        self.externalTextEncoderKeptLayers = externalTextEncoderKeptLayers
        self.companionRepoID = companionRepoID
        self.companionRevision = companionRevision
        self.companionFiles = companionFiles
        self.allowedPrecisions = allowedPrecisions
        self.downloadSizeBytes = downloadSizeBytes
        self.licenceName = licenceName
        self.licenceURL = licenceURL
        self.gates = gates
        self.capabilities = capabilities
        self.qdsModelIDs = qdsModelIDs
    }
}

/// Converted model directory path sent to `qis-engine` for generation.
public struct ResolvedWeightPaths: Codable, Equatable, Sendable {
    public var converted: URL

    public init(converted: URL) {
        self.converted = converted
    }
}

public struct EngineGenerateInit: Codable, Equatable, Sendable {
    public var image: String
    public var strength: Double

    public init(image: String, strength: Double) {
        self.image = image
        self.strength = strength
    }
}

public struct GenerationParameters: Codable, Equatable, Sendable {
    public var requestID: String
    public var prompt: String
    public var negativePrompt: String?
    public var guidance: Double?
    public var width: Int
    public var height: Int
    public var steps: Int?
    public var sampler: String?
    public var preset: String?
    public var variant: String?
    public var minArea: Int?
    public var initImage: EngineGenerateInit?
    public var references: [String]?
    public var preview: Bool?

    public init(
        requestID: String,
        prompt: String,
        negativePrompt: String? = nil,
        guidance: Double? = nil,
        width: Int,
        height: Int,
        steps: Int? = nil,
        sampler: String? = nil,
        preset: String? = nil,
        variant: String? = nil,
        minArea: Int? = nil,
        initImage: EngineGenerateInit? = nil,
        references: [String]? = nil,
        preview: Bool? = nil
    ) {
        self.requestID = requestID
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.guidance = guidance
        self.width = width
        self.height = height
        self.steps = steps
        self.sampler = sampler
        self.preset = preset
        self.variant = variant
        self.minArea = minArea
        self.initImage = initImage
        self.references = references
        self.preview = preview
    }
}

public struct EngineGenerateImageTarget: Codable, Equatable, Sendable {
    public var seed: UInt64
    public var out: String

    public init(seed: UInt64, out: String) {
        self.seed = seed
        self.out = out
    }
}

public struct EngineGenerateWeights: Codable, Equatable, Sendable {
    public var converted: String

    public init(converted: String) {
        self.converted = converted
    }
}

/// Wire payload for `PROTOCOL.md` `generate` request (production: converted models only).
public struct EngineGenerateRequest: Codable, Equatable, Sendable {
    public var cmd: String
    public var id: String
    public var family: String
    public var weights: EngineGenerateWeights
    public var prompt: String
    public var negativePrompt: String?
    public var guidance: Double?
    public var width: Int
    public var height: Int
    public var images: [EngineGenerateImageTarget]
    public var steps: Int?
    public var sampler: String?
    public var preset: String?
    public var variant: String?
    public var minArea: Int?
    public var initImage: EngineGenerateInit?
    public var references: [String]?
    public var preview: Bool?

    enum CodingKeys: String, CodingKey {
        case cmd
        case id
        case family
        case weights
        case prompt
        case negativePrompt
        case guidance
        case width
        case height
        case images
        case steps
        case sampler
        case preset
        case variant
        case minArea
        case initImage = "init"
        case references
        case preview
    }

    public func toJSONData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }

    public func toJSONDictionary() throws -> [String: Any] {
        let data = try toJSONData()
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CatalogueRequestError.serializationFailed
        }
        return obj
    }
}

public enum CatalogueRequestError: Error, LocalizedError, Equatable {
    case modelNotAvailable(id: String, status: ModelStatus)
    case emptyRequestID
    case emptyPrompt
    case invalidImageCount(Int)
    case invalidOutputPath(String)
    case duplicateOutputPath(String)
    case invalidDimension(String)
    case negativePromptUnsupported(modelID: String)
    case invalidGuidance(Double)
    case invalidSteps(Int, min: Int, max: Int)
    case invalidSampler(String, allowed: [String])
    case invalidPreset(String, allowed: [String])
    case invalidVariant(String, allowed: [String])
    case invalidMinArea(Int, min: Int)
    case imageToImageUnsupported(modelID: String)
    case invalidInitImagePath(String)
    case invalidImageStrength(Double)
    case referenceImagesUnsupported(modelID: String)
    case tooManyReferenceImages(count: Int, max: Int, modelID: String)
    case invalidReferenceImagePath(String)
    case cannotCombineInitAndReferences
    case unsupportedParameter(parameter: String, family: ModelFamily)
    case serializationFailed

    public var errorDescription: String? {
        switch self {
        case .modelNotAvailable(let id, let status):
            return "Model '\(id)' is not runnable (status: \(status.rawValue))"
        case .emptyRequestID:
            return "Request id must not be empty"
        case .emptyPrompt:
            return "Prompt must not be empty"
        case .invalidImageCount(let count):
            return "images must contain between 1 and 16 entries, got \(count)"
        case .invalidOutputPath(let path):
            return "Output path must be an absolute .png path, got '\(path)'"
        case .duplicateOutputPath(let path):
            return "Duplicate output path in images: '\(path)'"
        case .invalidDimension(let msg):
            return msg
        case .negativePromptUnsupported(let modelID):
            return "Model '\(modelID)' does not support negative prompts"
        case .invalidGuidance(let value):
            return "guidance (\(value)) must be a finite number >= 0"
        case .invalidSteps(let value, let minVal, let maxVal):
            return "steps (\(value)) must be in \(minVal)...\(maxVal)"
        case .invalidSampler(let value, let allowed):
            return "Invalid sampler '\(value)'; allowed: \(allowed.joined(separator: ", "))"
        case .invalidPreset(let value, let allowed):
            return "Invalid preset '\(value)'; allowed: \(allowed.joined(separator: ", "))"
        case .invalidVariant(let value, let allowed):
            return "Invalid variant '\(value)'; allowed: \(allowed.joined(separator: ", "))"
        case .invalidMinArea(let value, let minVal):
            return "minArea (\(value)) must be >= \(minVal)"
        case .imageToImageUnsupported(let modelID):
            return "Model '\(modelID)' does not support image-to-image (Refine)"
        case .invalidInitImagePath(let path):
            return "Init image path must be an absolute path, got '\(path)'"
        case .invalidImageStrength(let value):
            return "imageStrength (\(value)) must be a finite number in 0...1"
        case .referenceImagesUnsupported(let modelID):
            return "Model '\(modelID)' does not support reference-image editing"
        case .tooManyReferenceImages(let count, let maxCount, let modelID):
            return "Model '\(modelID)' accepts at most \(maxCount) reference images, got \(count)"
        case .invalidReferenceImagePath(let path):
            return "Reference image path must be an absolute path, got '\(path)'"
        case .cannotCombineInitAndReferences:
            return "Cannot combine 'init' (image-to-image) with 'references'"
        case .unsupportedParameter(let param, let family):
            return "Parameter '\(param)' is not supported by family '\(family.rawValue)'"
        case .serializationFailed:
            return "Failed to serialize engine request"
        }
    }
}

public enum Catalogue {
    /// Default retention strength for Refine (`DEFAULT_IMAGE_STRENGTH = 0.4` in QDS `admission.py`).
    public static let defaultRefineStrength: Double = 0.4

    /// Returns whether `modelID` supports image-to-image (Refine) in QIS.
    public static func supportsImageToImage(modelID: String) -> Bool {
        let entry = resolveForHistory(modelID: modelID)
        return entry.status == .available && entry.capabilities.supportsImageToImage
    }

    /// Returns the maximum number of reference images supported by `modelID` (0 if unsupported).
    public static func maxReferenceImages(modelID: String) -> Int {
        let entry = resolveForHistory(modelID: modelID)
        return entry.status == .available ? entry.capabilities.maxReferenceImages : 0
    }

    /// Returns how `model` treats images attached in the composer Context row.
    public static func referenceImageBehavior(for model: ModelEntry) -> ReferenceImageBehavior {
        if model.capabilities.maxReferenceImages > 0 {
            return .edit(maxImages: model.capabilities.maxReferenceImages)
        }
        if model.capabilities.supportsImageToImage {
            return .imageToImage
        }
        return .unsupported
    }

    /// Human-readable hint shown in the composer Context row for `model` with `count` attached images.
    public static func referenceImageHint(for model: ModelEntry, count: Int) -> String {
        switch referenceImageBehavior(for: model) {
        case .edit(let maxImages):
            if count > maxImages {
                return "\(model.label) supports at most \(maxImages) reference images (\(count) attached)"
            }
            return "\(model.label) edits with up to \(maxImages) reference images"
        case .imageToImage:
            if count > 1 {
                return "Starts from the first image (image-to-image); extra images are ignored"
            }
            return "Starts from this image (image-to-image)"
        case .unsupported:
            return "This model ignores reference images"
        }
    }

    /// Computes actual denoising steps executed for `(steps, strength)` matching `QISImg2Img.actualStepCount`.
    public static func actualImg2ImgSteps(steps: Int, strength: Double) -> Int {
        guard steps > 0, strength > 0.0 else { return max(0, steps) }
        let clamped = min(1.0, max(0.0, strength))
        let start = max(1, Int(Double(steps) * clamped))
        return max(0, steps - start)
    }
    private static let h3TransformerShards: [String] = (1...12).map {
        String(format: "transformer_diffusers/diffusion_pytorch_model-%05d-of-00012.safetensors", $0)
    }

    private static let qwen21TransformerShards: [String] = (1...2).map {
        String(format: "transformer/diffusion_pytorch_model-%05d-of-00002.safetensors", $0)
    }

    private static let qwen21TextEncoderShards: [String] = (1...4).map {
        String(format: "text_encoder/model-%05d-of-00004.safetensors", $0)
    }

    private static let flux3TransformerShards: [String] = (1...2).map {
        String(format: "transformer/diffusion_pytorch_model-%05d-of-00002.safetensors", $0)
    }

    private static let flux3TextEncoderShards: [String] = (1...2).map {
        String(format: "text_encoder/model-%05d-of-00002.safetensors", $0)
    }

    /// Single source of truth for all known models (available, planned, retired).
    public static let models: [ModelEntry] = [
        // ── Available (runnable by qis-engine today) ─────────────────────
        ModelEntry(
            id: "krea-2-turbo",
            label: "Krea 2 Turbo",
            subtitle: "Krea · fast distilled text to image · 12.9B image model + 4B text encoder",
            family: .krea2,
            status: .available,
            hfRepoID: "krea/Krea-2-Turbo",
            snapshotRevision: "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7",
            requiredFiles: [
                "turbo.safetensors",
                "transformer/config.json",
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/chat_template.jinja",
            ],
            allowedPrecisions: [8, 6, 4],
            downloadSizeBytes: 35_678_071_180,
            licenceName: "Krea",
            licenceURL: "https://huggingface.co/krea/Krea-2-Turbo",
            gates: [
                Gate(repoID: "krea/Krea-2-Turbo", revision: "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7", probeFile: "turbo.safetensors"),
            ],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                supportsImageToImage: true,
                stepsMin: 1,
                stepsMax: 50,
                defaultSteps: 8,
                samplers: ["er_sde", "euler"],
                defaultSampler: "er_sde",
                sizeRules: SizeRules(
                    minDimension: 256,
                    maxDimension: 2048,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["krea-2-turbo"]
        ),
        ModelEntry(
            id: "qwen-image-2.1",
            label: "Qwen-Image 2.1",
            subtitle: "Qwen · text to image · 7B image model + 8B text encoder",
            family: .qwen21,
            status: .available,
            hfRepoID: "Qwen/Qwen-Image-2.1",
            snapshotRevision: "d26bb61231c349cf6b7896fa83353113880e1ba3",
            requiredFiles: [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            ] + qwen21TransformerShards + [
                "text_encoder/config.json",
                "text_encoder/model.safetensors.index.json",
            ] + qwen21TextEncoderShards + [
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "processor/tokenizer.json",
                "processor/tokenizer_config.json",
                "processor/vocab.json",
                "processor/merges.txt",
                "processor/added_tokens.json",
                "processor/special_tokens_map.json",
                "processor/chat_template.jinja",
                "processor/preprocessor_config.json",
            ],
            allowedPrecisions: [8, 6, 4],
            downloadSizeBytes: 33_131_599_631,
            licenceName: "Qwen Research",
            licenceURL: "https://huggingface.co/Qwen/Qwen-Image-2.1",
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                supportsGuidance: true,
                maxReferenceImages: 10,
                defaultGuidance: 1.0,
                guidanceMin: 0.0,
                guidanceMax: 10.0,
                stepsMin: 1,
                stepsMax: 100,
                defaultSteps: 40,
                sizeRules: SizeRules(
                    minDimension: 32,
                    maxDimension: nil,
                    multiple: 32,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["qwen-image-2.1"]
        ),
        ModelEntry(
            id: "flux-3-image-klein",
            label: "FLUX 3 Image Klein",
            subtitle: "Black Forest Labs · distilled text to image · 6B image model + 4B text encoder",
            family: .flux3,
            status: .available,
            hfRepoID: "black-forest-labs/flux-3-image-klein",
            snapshotRevision: "3b767ff9b5261d71645e2ec49d87d298d955238d",
            requiredFiles: [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            ] + flux3TransformerShards + [
                "text_encoder/config.json",
                "text_encoder/model.safetensors.index.json",
            ] + flux3TextEncoderShards + [
                "text_encoder/tokenizer.json",
                "text_encoder/tokenizer_config.json",
                "text_encoder/vocab.json",
                "text_encoder/merges.txt",
                "text_encoder/chat_template.json",
                "text_encoder/preprocessor_config.json",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            ],
            allowedPrecisions: [8, 6, 4],
            downloadSizeBytes: 20_320_941_745,
            licenceName: "FLUX Kommunity",
            licenceURL: "https://huggingface.co/black-forest-labs/flux-3-image-klein",
            gates: [
                Gate(repoID: "black-forest-labs/flux-3-image-klein", revision: "3b767ff9b5261d71645e2ec49d87d298d955238d",
                     probeFile: flux3TransformerShards[0]),
            ],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                supportsGuidance: false,
                maxReferenceImages: 10,
                stepsMin: 1,
                stepsMax: 50,
                defaultSteps: 16,
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: nil,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["flux-3-image-klein"]
        ),
        ModelEntry(
            id: "ideogram-4",
            label: "Ideogram 4",
            subtitle: "Ideogram · typography & layout · dual 9B image model + 8B text encoder",
            family: .ideogram4,
            status: .available,
            hfRepoID: "ideogram-ai/ideogram-4-fp8",
            snapshotRevision: "ee79a7237b519f1402ceacf952f30c8a31ec5073",
            requiredFiles: [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors",
                "unconditional_transformer/config.json",
                "unconditional_transformer/diffusion_pytorch_model.safetensors",
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/chat_template.jinja",
            ],
            allowedPrecisions: [8, 6, 4],
            downloadSizeBytes: 27_538_281_517,
            licenceName: "Ideogram",
            licenceURL: "https://huggingface.co/ideogram-ai/ideogram-4-fp8",
            gates: [
                Gate(repoID: "ideogram-ai/ideogram-4-fp8", revision: "ee79a7237b519f1402ceacf952f30c8a31ec5073",
                     probeFile: "transformer/diffusion_pytorch_model.safetensors"),
            ],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                defaultSteps: 20,
                presets: ["V4_TURBO_12", "V4_DEFAULT_20", "V4_QUALITY_48"],
                defaultPreset: "V4_DEFAULT_20",
                sizeRules: SizeRules(
                    minDimension: 256,
                    maxDimension: 2048,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["ideogram-4"]
        ),
        ModelEntry(
            id: "h3-image",
            label: "H3-Image",
            subtitle: "MiniMax · text to image up to 16 MP · 33B image model + 32B text encoder",
            family: .h3image,
            status: .available,
            hfRepoID: "MiniMaxAI/MiniMax-H3-Image",
            snapshotRevision: "8ced60068623def5b74b4d10558117cb61d6482d",
            requiredFiles: [
                "transformer_diffusers/config.json",
                "transformer_diffusers/diffusion_pytorch_model.safetensors.index.json",
            ] + h3TransformerShards + [
                "vae_diffusers/config.json",
                "vae_diffusers/diffusion_pytorch_model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
            ],
            externalTextEncoderRepoID: "MiniMaxAI/MiniMax-H3",
            // Pinned: `main` of MiniMaxAI/MiniMax-H3 on 2026-11-28.
            externalTextEncoderRevision: "12253298adb81e36757eabebb81d2ba1c0cc70cc",
            externalTextEncoderPathPrefix: "FL2VA/text_encoder",
            // Shards are derived from the downloaded index: the engine keeps language-model layers 0..<51
            // (`Qwen3TextConfig.h3Image`: no final norm, no lm_head, no vision tower), i.e. shards 1-11 of 14.
            externalTextEncoderFiles: [
                "config.json",
                "model.safetensors.index.json",
            ],
            externalTextEncoderKeptLayers: 51,
            allowedPrecisions: [8, 6, 4],
            // Transformer + VAE + tokenizer + text-encoder config/index + the 11 used shards (not 12-14).
            downloadSizeBytes: 122_334_826_509,
            licenceName: "MiniMax Community",
            licenceURL: "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image",
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                stepsMin: 6,
                stepsMax: 6,
                defaultSteps: 6,
                sizeRules: SizeRules(
                    minDimension: 256,
                    maxDimension: 8192,
                    multiple: 32,
                    defaultWidth: 2048,
                    defaultHeight: 2048
                ),
                defaultMinArea: 2048 * 2048,
                minAreaMinimum: 1024
            ),
            qdsModelIDs: ["h3-image"]
        ),

        ModelEntry(
            id: "anima",
            label: "Anima",
            subtitle: "Circlestone Labs · Aesthetic & Turbo 2B Cosmos DiT · max 1536 px",
            family: .anima,
            status: .available,
            hfRepoID: "circlestone-labs/Anima",
            snapshotRevision: "6e0b2da2112573380abfb6a1435a60a994b254f2",
            requiredFiles: [
                "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
                "split_files/diffusion_models/anima-turbo-v1.0.safetensors",
                "split_files/text_encoders/qwen_3_06b_base.safetensors",
            ],
            companionRepoID: "circlestone-labs/Anima-Base-v1.0-Diffusers",
            companionRevision: "073c3a9db359c31ad0e8aa268d15775473c2176c",
            companionFiles: [
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/chat_template.jinja",
                "t5_tokenizer/tokenizer.json",
                "t5_tokenizer/tokenizer_config.json",
            ],
            allowedPrecisions: [8, 6],
            downloadSizeBytes: 9_824_256_407,
            licenceName: "Anima",
            licenceURL: "https://huggingface.co/circlestone-labs/Anima",
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                supportsGuidance: true,
                supportsImageToImage: true,
                defaultGuidance: 4.5,
                guidanceMin: 0.0,
                guidanceMax: 10.0,
                stepsMin: 1,
                stepsMax: 100,
                defaultSteps: 30,
                variants: ["aesthetic", "turbo"],
                defaultVariant: "aesthetic",
                sizeRules: SizeRules(
                    minDimension: 512,
                    maxDimension: 1536,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["anima", "anima-turbo"]
        ),
        ModelEntry(
            id: "fibo-2",
            label: "Fibo 2.0",
            family: .fibo2,
            status: .available,
            hfRepoID: "briaai/Fibo-2.0-dev",
            snapshotRevision: "b01e5a34a0a9540c65f585c2c281535deabac16d",
            requiredFiles: [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "processor/tokenizer.json",
                "processor/tokenizer_config.json",
                "processor/processor_config.json",
                "processor/chat_template.jinja",
            ],
            companionRepoID: "briaai/Fibo-2.0-edit-turbo",
            companionRevision: "f14db8d1c94a314a5cb803d2fafb9db5664e1ddc",
            companionFiles: [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
            ],
            allowedPrecisions: [8, 6, 4],
            downloadSizeBytes: 41_500_000_000,
            licenceName: "CC BY-NC 4.0",
            licenceURL: "https://creativecommons.org/licenses/by-nc/4.0/deed.en",
            gates: [
                Gate(repoID: "briaai/Fibo-2.0-dev", revision: "b01e5a34a0a9540c65f585c2c281535deabac16d",
                     probeFile: "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"),
                Gate(repoID: "briaai/Fibo-2.0-edit-turbo", revision: "f14db8d1c94a314a5cb803d2fafb9db5664e1ddc",
                     probeFile: "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"),
            ],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                supportsGuidance: true,
                supportsImageToImage: false,
                maxReferenceImages: 5,
                defaultGuidance: 5.0,
                guidanceMin: 0.0,
                guidanceMax: 10.0,
                stepsMin: 1,
                stepsMax: 100,
                defaultSteps: 50,
                variants: ["dev", "turbo"],
                defaultVariant: "dev",
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: 8192,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["fibo-2", "fibo2", "fibo-2-dev", "fibo-2-turbo", "fibo2-edit-turbo"]
        ),
        ModelEntry(
            id: "moss-image",
            label: "MOSS-Image",
            family: .moss,
            status: .available,
            hfRepoID: "OpenMOSS-Team/MOSS-Image-SFT",
            snapshotRevision: "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
            requiredFiles: [
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
                "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
                "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
                "text_encoder/config.json",
                "text_encoder/model.safetensors.index.json",
                "text_encoder/model-00001-of-00004.safetensors",
                "text_encoder/model-00002-of-00004.safetensors",
                "text_encoder/model-00003-of-00004.safetensors",
                "text_encoder/model-00004-of-00004.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/chat_template.jinja",
            ],
            allowedPrecisions: [8, 6, 4],
            downloadSizeBytes: 27_220_000_000,
            licenceName: "Apache-2.0",
            licenceURL: "https://www.apache.org/licenses/LICENSE-2.0",
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                supportsGuidance: true,
                supportsImageToImage: false,
                maxReferenceImages: 0,
                defaultGuidance: 3.0,
                guidanceMin: 0.0,
                guidanceMax: 10.0,
                stepsMin: 1,
                stepsMax: 218,
                defaultSteps: 50,
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: 8192,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["moss-image", "moss", "moss-image-sft"]
        ),

        // ── Retired (history only) ───────────────────────────────────────
        ModelEntry(
            id: "qwen-image-2512",
            label: "Qwen-Image 2512",
            family: .qwen,
            status: .retired,
            hfRepoID: "Qwen/Qwen-Image-2512",
            snapshotRevision: nil,
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                defaultSteps: 50,
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: nil,
                    multiple: 16,
                    defaultWidth: 1920,
                    defaultHeight: 1072
                )
            ),
            qdsModelIDs: ["qwen-image-2512"]
        ),
        ModelEntry(
            id: "sd35-large",
            label: "SD 3.5 Large",
            family: .sd35,
            status: .retired,
            hfRepoID: "stabilityai/stable-diffusion-3.5-large",
            snapshotRevision: nil,
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                defaultSteps: 28,
                sizeRules: SizeRules(
                    minDimension: 512,
                    maxDimension: 1536,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["sd35-large"]
        ),
        ModelEntry(
            id: "sd35-large-turbo",
            label: "SD 3.5 Large Turbo",
            family: .sd35,
            status: .retired,
            hfRepoID: "stabilityai/stable-diffusion-3.5-large-turbo",
            snapshotRevision: nil,
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                defaultSteps: 4,
                sizeRules: SizeRules(
                    minDimension: 512,
                    maxDimension: 1536,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["sd35-large-turbo"]
        ),
    ]

    public static func model(id: String) -> ModelEntry? {
        models.first { $0.id == id }
    }

    public static func model(forQDSModelID qdsID: String) -> ModelEntry? {
        models.first { $0.qdsModelIDs.contains(qdsID) || $0.id == qdsID }
    }

    /// Resolves any QDS model id to a catalogue entry, synthesizing a `.retired` entry for unknown legacy ids.
    public static func resolveForHistory(modelID: String) -> ModelEntry {
        if let known = model(forQDSModelID: modelID) {
            return known
        }
        if let upscaler = Upscalers.entry(forAnyID: modelID) {
            return ModelEntry(
                id: upscaler.qdsKey,
                label: upscaler.displayName,
                subtitle: upscaler.detailSubtitle,
                family: .realesrgan,
                status: .available,
                hfRepoID: upscaler.hfRepoID,
                snapshotRevision: upscaler.snapshotRevision,
                requiredFiles: [upscaler.filename],
                capabilities: ModelCapabilities(
                    supportsNegativePrompt: false,
                    defaultSteps: 0,
                    sizeRules: SizeRules(
                        minDimension: 16,
                        maxDimension: nil,
                        multiple: 1,
                        defaultWidth: 1024,
                        defaultHeight: 1024
                    )
                ),
                qdsModelIDs: [upscaler.qdsKey, upscaler.id]
            )
        }
        return ModelEntry(
            id: modelID,
            label: modelID,
            family: .unknown,
            status: .retired,
            hfRepoID: nil,
            snapshotRevision: nil,
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                defaultSteps: 1,
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: nil,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: [modelID]
        )
    }

    /// Pure function that validates parameters and builds a PROTOCOL.md `generate` request
    /// targeting a converted model directory (`weights.converted`).
    public static func buildGenerateRequest(
        model: ModelEntry,
        parameters: GenerationParameters,
        weights: ResolvedWeightPaths,
        images: [EngineGenerateImageTarget]
    ) throws -> EngineGenerateRequest {
        guard model.status == .available else {
            throw CatalogueRequestError.modelNotAvailable(id: model.id, status: model.status)
        }
        guard !parameters.requestID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw CatalogueRequestError.emptyRequestID
        }
        guard !parameters.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw CatalogueRequestError.emptyPrompt
        }
        guard !images.isEmpty, images.count <= 16 else {
            throw CatalogueRequestError.invalidImageCount(images.count)
        }
        var seenOutPaths = Set<String>()
        for target in images {
            guard target.out.hasPrefix("/"),
                  target.out.hasSuffix(".png"),
                  !target.out.hasSuffix("/.png")
            else {
                throw CatalogueRequestError.invalidOutputPath(target.out)
            }
            let normalized = URL(fileURLWithPath: target.out).standardizedFileURL.path
            guard seenOutPaths.insert(normalized).inserted else {
                throw CatalogueRequestError.duplicateOutputPath(target.out)
            }
        }

        try model.capabilities.sizeRules.validate(width: parameters.width, height: parameters.height)

        let trimmedNegative = parameters.negativePrompt?.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasNegative = !(trimmedNegative?.isEmpty ?? true)
        if hasNegative && !model.capabilities.supportsNegativePrompt {
            throw CatalogueRequestError.negativePromptUnsupported(modelID: model.id)
        }
        if parameters.guidance != nil && !model.capabilities.supportsGuidance {
            throw CatalogueRequestError.unsupportedParameter(parameter: "guidance", family: model.family)
        }
        var initOut: EngineGenerateInit?
        if let initImg = parameters.initImage {
            guard model.capabilities.supportsImageToImage else {
                throw CatalogueRequestError.imageToImageUnsupported(modelID: model.id)
            }
            guard !initImg.image.isEmpty, initImg.image.hasPrefix("/") else {
                throw CatalogueRequestError.invalidInitImagePath(initImg.image)
            }
            guard initImg.strength.isFinite, initImg.strength >= 0.0, initImg.strength <= 1.0 else {
                throw CatalogueRequestError.invalidImageStrength(initImg.strength)
            }
            initOut = initImg
        }

        var referencesOut: [String]?
        if let refs = parameters.references, !refs.isEmpty {
            if initOut != nil {
                throw CatalogueRequestError.cannotCombineInitAndReferences
            }
            guard model.capabilities.supportsReferenceImages else {
                throw CatalogueRequestError.referenceImagesUnsupported(modelID: model.id)
            }
            guard refs.count <= model.capabilities.maxReferenceImages else {
                throw CatalogueRequestError.tooManyReferenceImages(
                    count: refs.count,
                    max: model.capabilities.maxReferenceImages,
                    modelID: model.id
                )
            }
            for path in refs {
                guard !path.isEmpty, path.hasPrefix("/") else {
                    throw CatalogueRequestError.invalidReferenceImagePath(path)
                }
            }
            referencesOut = refs
        }

        let wireWeights = EngineGenerateWeights(converted: weights.converted.path)
        var stepsOut: Int?
        var samplerOut: String?
        var presetOut: String?
        var variantOut: String?
        var minAreaOut: Int?
        var negativeOut: String?
        var guidanceOut: Double?

        if parameters.variant != nil && model.capabilities.variants.isEmpty {
            throw CatalogueRequestError.unsupportedParameter(parameter: "variant", family: model.family)
        }

        switch model.family {
        case .krea2:
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .krea2)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .krea2)
            }
            let steps = parameters.steps ?? model.capabilities.defaultSteps
            if let minS = model.capabilities.stepsMin, let maxS = model.capabilities.stepsMax,
               steps < minS || steps > maxS {
                throw CatalogueRequestError.invalidSteps(steps, min: minS, max: maxS)
            }
            let sampler = parameters.sampler ?? model.capabilities.defaultSampler ?? "er_sde"
            guard model.capabilities.samplers.contains(sampler) else {
                throw CatalogueRequestError.invalidSampler(sampler, allowed: model.capabilities.samplers)
            }
            stepsOut = steps
            samplerOut = sampler

        case .ideogram4:
            if parameters.steps != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "steps", family: .ideogram4)
            }
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .ideogram4)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .ideogram4)
            }
            let preset = parameters.preset ?? model.capabilities.defaultPreset ?? "V4_DEFAULT_20"
            guard model.capabilities.presets.contains(preset) else {
                throw CatalogueRequestError.invalidPreset(preset, allowed: model.capabilities.presets)
            }
            presetOut = preset

        case .h3image:
            if parameters.steps != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "steps", family: .h3image)
            }
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .h3image)
            }
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .h3image)
            }
            if let minArea = parameters.minArea {
                let floor = model.capabilities.minAreaMinimum ?? 1024
                guard minArea >= floor else {
                    throw CatalogueRequestError.invalidMinArea(minArea, min: floor)
                }
                minAreaOut = minArea
            }

        case .qwen21:
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .qwen21)
            }
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .qwen21)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .qwen21)
            }
            let steps = parameters.steps ?? model.capabilities.defaultSteps
            if let minS = model.capabilities.stepsMin, let maxS = model.capabilities.stepsMax,
               steps < minS || steps > maxS {
                throw CatalogueRequestError.invalidSteps(steps, min: minS, max: maxS)
            }
            stepsOut = steps
            if let g = parameters.guidance {
                guard g.isFinite && g >= 0 else {
                    throw CatalogueRequestError.invalidGuidance(g)
                }
                guidanceOut = g
            } else if let defG = model.capabilities.defaultGuidance {
                guidanceOut = defG
            }
            if hasNegative {
                negativeOut = trimmedNegative
            }

        case .flux3:
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .flux3)
            }
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .flux3)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .flux3)
            }
            let steps = parameters.steps ?? model.capabilities.defaultSteps
            if let minS = model.capabilities.stepsMin, let maxS = model.capabilities.stepsMax,
               steps < minS || steps > maxS {
                throw CatalogueRequestError.invalidSteps(steps, min: minS, max: maxS)
            }
            stepsOut = steps

        case .anima:
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .anima)
            }
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .anima)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .anima)
            }
            let variant = parameters.variant ?? model.capabilities.defaultVariant ?? "aesthetic"
            guard model.capabilities.variants.contains(variant) else {
                throw CatalogueRequestError.invalidVariant(variant, allowed: model.capabilities.variants)
            }
            variantOut = variant
            let defaultStepsForVariant = (variant == "turbo") ? 10 : 30
            let defaultGuidanceForVariant = (variant == "turbo") ? 1.0 : 4.5
            let steps = parameters.steps ?? defaultStepsForVariant
            if let minS = model.capabilities.stepsMin, let maxS = model.capabilities.stepsMax,
               steps < minS || steps > maxS {
                throw CatalogueRequestError.invalidSteps(steps, min: minS, max: maxS)
            }
            stepsOut = steps
            if let g = parameters.guidance {
                guard g.isFinite && g >= 0 else {
                    throw CatalogueRequestError.invalidGuidance(g)
                }
                guidanceOut = g
            } else {
                guidanceOut = defaultGuidanceForVariant
            }
            if hasNegative {
                negativeOut = trimmedNegative
            }

        case .fibo2:
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .fibo2)
            }
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .fibo2)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .fibo2)
            }
            let variant = parameters.variant ?? model.capabilities.defaultVariant ?? "dev"
            guard model.capabilities.variants.contains(variant) else {
                throw CatalogueRequestError.invalidVariant(variant, allowed: model.capabilities.variants)
            }
            variantOut = variant
            let defaultStepsForVariant = (variant == "turbo") ? 4 : 50
            let defaultGuidanceForVariant = (variant == "turbo") ? 1.0 : 5.0
            let steps = parameters.steps ?? defaultStepsForVariant
            if let minS = model.capabilities.stepsMin, let maxS = model.capabilities.stepsMax,
               steps < minS || steps > maxS {
                throw CatalogueRequestError.invalidSteps(steps, min: minS, max: maxS)
            }
            stepsOut = steps
            if let g = parameters.guidance {
                guard g.isFinite && g >= 0 else {
                    throw CatalogueRequestError.invalidGuidance(g)
                }
                guidanceOut = g
            } else {
                guidanceOut = defaultGuidanceForVariant
            }
            if hasNegative {
                negativeOut = trimmedNegative
            }

        case .moss:
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .moss)
            }
            if parameters.preset != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "preset", family: .moss)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .moss)
            }
            if parameters.variant != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "variant", family: .moss)
            }
            let steps = parameters.steps ?? model.capabilities.defaultSteps
            if let minS = model.capabilities.stepsMin, let maxS = model.capabilities.stepsMax,
               steps < minS || steps > maxS {
                throw CatalogueRequestError.invalidSteps(steps, min: minS, max: maxS)
            }
            stepsOut = steps
            if let g = parameters.guidance {
                guard g.isFinite && g >= 0 else {
                    throw CatalogueRequestError.invalidGuidance(g)
                }
                guidanceOut = g
            } else {
                guidanceOut = model.capabilities.defaultGuidance ?? 3.0
            }
            if hasNegative {
                negativeOut = trimmedNegative
            }

        default:
            throw CatalogueRequestError.modelNotAvailable(id: model.id, status: model.status)
        }

        return EngineGenerateRequest(
            cmd: "generate",
            id: parameters.requestID,
            family: model.family.rawValue,
            weights: wireWeights,
            prompt: parameters.prompt,
            negativePrompt: negativeOut,
            guidance: guidanceOut,
            width: parameters.width,
            height: parameters.height,
            images: images,
            steps: stepsOut,
            sampler: samplerOut,
            preset: presetOut,
            variant: variantOut,
            minArea: minAreaOut,
            initImage: initOut,
            references: referencesOut,
            preview: parameters.preview
        )
    }
}


// MARK: - External text-encoder shard derivation

/// Derives which weight shards of an external text encoder must be downloaded / present, from its
/// `model.safetensors.index.json`. Mirrors `Qwen3TextEncoder.isNeededKey` for the H3 configuration
/// (embeddings + layers `0..<keptLayers`; final norm, `lm_head` and the vision tower are never loaded).
public enum ExternalTextEncoderShards {
    /// Shard file names (sorted) needed for `model`, or `nil` when the index is unreadable.
    public static func neededShardNames(indexData: Data, keptLayers: Int?) -> [String]? {
        struct Index: Decodable { let weight_map: [String: String] }
        guard let map = try? JSONDecoder().decode(Index.self, from: indexData).weight_map else { return nil }
        guard let keptLayers else { return Array(Set(map.values)).sorted() }
        let prefix = ["model.language_model.", "language_model.", "model."].first {
            map["\($0)embed_tokens.weight"] != nil
        } ?? ""
        let layersPrefix = "\(prefix)layers."
        var shards = Set<String>()
        for (key, shard) in map {
            if key == "\(prefix)embed_tokens.weight" {
                shards.insert(shard)
            } else if key.hasPrefix(layersPrefix) {
                let rest = key.dropFirst(layersPrefix.count)
                if let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]), idx >= 0, idx < keptLayers {
                    shards.insert(shard)
                }
            }
        }
        return shards.sorted()
    }

    /// Reads `<directory>/model.safetensors.index.json` and derives the needed shards; `nil` when absent/unreadable.
    public static func neededShardNames(inDirectory directory: URL, keptLayers: Int?) -> [String]? {
        let url = directory.appendingPathComponent("model.safetensors.index.json")
        guard let data = try? Data(contentsOf: url) else { return nil }
        return neededShardNames(indexData: data, keptLayers: keptLayers)
    }
}
