import Foundation

public enum ModelFamily: String, Codable, Equatable, Sendable, CaseIterable {
    case krea2
    case ideogram46
    case h3image
    case qwen21
    case flux3
    case anima
    case fibo2
    case moss
    /// Video (`VideoCatalogue`); not in `Catalogue.models`.
    case ltx25
    /// Video: Wan 2.2 (TI2V-5B, I2V-A14B Lightning; T2V-A14B has an engine but no row in the accepted mockup).
    case wan22
    case realesrgan
    case qwen
    case sd35
    case unknown
}

public enum ModelStatus: String, Codable, Equatable, Sendable {
    /// Runnable by the native engine today.
    case available
    /// Not runnable yet, shown as "coming soon" (history preserved). No model is planned today (FLUX.3 klein was published to the store on 2026-12-11);
    /// H3-Image and Anima are converted on this Mac (`LocalConverter`), not planned.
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
    /// Largest `width × height` the model accepts, when it has a limit of its own besides the side length.
    public var maxPixels: Int?
    /// Largest long-side to short-side ratio the model accepts, when it has a limit.
    public var maxAspectRatio: Double?

    public init(
        minDimension: Int,
        maxDimension: Int?,
        multiple: Int,
        defaultWidth: Int,
        defaultHeight: Int,
        maxPixels: Int? = nil,
        maxAspectRatio: Double? = nil
    ) {
        self.minDimension = minDimension
        self.maxDimension = maxDimension
        self.multiple = multiple
        self.defaultWidth = defaultWidth
        self.defaultHeight = defaultHeight
        self.maxPixels = maxPixels
        self.maxAspectRatio = maxAspectRatio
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
        if let maxPixels, width * height > maxPixels {
            throw CatalogueRequestError.invalidDimension(
                "\(width)×\(height) has \(width * height) pixels; at most \(maxPixels) are allowed"
            )
        }
        if let maxAspectRatio, Double(max(width, height)) > maxAspectRatio * Double(min(width, height)) {
            throw CatalogueRequestError.invalidDimension(
                "\(width)×\(height) is wider than the \(Int(maxAspectRatio)):1 the model allows"
            )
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

public struct ModelEntry: Codable, Equatable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var subtitle: String
    public var family: ModelFamily
    public var status: ModelStatus
    public var capabilities: ModelCapabilities
    /// QDS model keys that map onto this entry.
    public var qdsModelIDs: [String]

    public init(
        id: String,
        label: String,
        subtitle: String = "",
        family: ModelFamily,
        status: ModelStatus,
        capabilities: ModelCapabilities,
        qdsModelIDs: [String]
    ) {
        self.id = id
        self.label = label
        self.subtitle = subtitle
        self.family = family
        self.status = status
        self.capabilities = capabilities
        self.qdsModelIDs = qdsModelIDs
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

/// `contentFilter` of a `generate` request (ADR 0008): the engine scores every output it writes with the classifier at `weights`
/// (an absolute `model.safetensors` path in the store) and reports the verdict on the `image` / `clip` event.
public struct EngineContentFilterRequest: Codable, Equatable, Sendable {
    public var weights: String
    public var threshold: Double

    public init(weights: String, threshold: Double = ContentFilterPolicy.threshold) {
        self.weights = weights
        self.threshold = threshold
    }
}

/// Wire payload for `PROTOCOL.md` `generate` request (production: store models, `weights.models[]`).
public struct EngineGenerateRequest: Codable, Equatable, Sendable {
    public var cmd: String
    public var id: String
    public var family: String
    public var weights: EngineWeights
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
    /// Krea 2 style LoRAs (`krea2` only), in job order; nil when none apply.
    public var loras: [EngineLoRA]?
    /// ADR 0008: ask the engine for a content filter verdict on each image; nil = no verdict requested.
    public var contentFilter: EngineContentFilterRequest?

    enum CodingKeys: String, CodingKey {
        case contentFilter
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
        case loras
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
    case invalidLoRA(String)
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
        case .invalidLoRA(let msg):
            return msg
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
    /// Single source of truth for all known models (available, planned, retired).
    public static let models: [ModelEntry] = [
        // ── Available (runnable by qis-engine today) ─────────────────────
        ModelEntry(
            id: "krea-2-turbo",
            label: "Krea 2 Turbo",
            subtitle: "Krea · fast distilled text to image · 12.9B image model + 4B text encoder",
            family: .krea2,
            status: .available,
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
            id: "ideogram-4.6-dev",
            label: "Ideogram 4.6 Dev",
            subtitle: "Ideogram · typography & layout, text to image and reference edits · 9B image model + 8B text encoder",
            family: .ideogram46,
            status: .available,
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                maxReferenceImages: 10,
                defaultSteps: 12,
                presets: ["V4_6_TURBO_12"],
                defaultPreset: "V4_6_TURBO_12",
                sizeRules: SizeRules(
                    minDimension: 256,
                    maxDimension: 8192,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024,
                    maxPixels: 4096 * 4096,
                    maxAspectRatio: 6
                )
            ),
            qdsModelIDs: ["ideogram-4.6-dev"]
        ),
        ModelEntry(
            id: "h3-image",
            label: "H3-Image",
            subtitle: "MiniMax · text to image up to 16 MP · 33B image model + 32B text encoder",
            family: .h3image,
            status: .available,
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

    /// Model ids removed from the suite, each with the sentence that says what replaced it.
    private static let replacedModelNotes: [String: String] = [
        "ideogram-4": "Ideogram 4 was replaced by Ideogram 4.6 Dev",
    ]

    /// The sentence that says what replaced `modelID`, nil when the id was not replaced by another model.
    public static func replacementNote(forModelID modelID: String) -> String? {
        replacedModelNotes[modelID]
    }

    /// Whether the Enhance rewrite applies to a job of `model`. Ideogram 4.6 edits read an `instruction_caption` that the
    /// text-to-image caption rewrite cannot write, so a job with reference images is sent as the user wrote it.
    public static func enhanceApplies(to model: ModelEntry, hasReferences: Bool) -> Bool {
        !(model.family == .ideogram46 && hasReferences)
    }

    /// Resolves any QDS model id to a catalogue entry, synthesizing a `.retired` entry for unknown legacy ids.
    public static func resolveForHistory(modelID: String) -> ModelEntry {
        if let known = model(forQDSModelID: modelID) {
            return known
        }
        if let video = VideoCatalogue.model(id: modelID) {
            return video
        }
        if let label = LegacyUpscale.displayName(forModelID: modelID), let qdsKey = LegacyUpscale.qdsKey(forModelID: modelID) {
            return ModelEntry(
                id: qdsKey,
                label: label,
                subtitle: "Upscaled in an earlier version",
                family: .realesrgan,
                status: .available,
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
                qdsModelIDs: [qdsKey, LegacyUpscale.canonicalModel(modelID)]
            )
        }
        return ModelEntry(
            id: modelID,
            label: modelID,
            family: .unknown,
            status: .retired,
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
    /// carrying the job's store models (`weights.models[]`).
    public static func buildGenerateRequest(
        model: ModelEntry,
        parameters: GenerationParameters,
        weights: EngineWeights,
        images: [EngineGenerateImageTarget],
        loras: [EngineLoRA] = []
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

        let wireWeights = weights
        // Style LoRAs: krea2 only; a weight of 0 is not sent; the engine takes 0…2.
        var lorasOut: [EngineLoRA]?
        if !loras.isEmpty {
            guard model.family == .krea2 else {
                throw CatalogueRequestError.unsupportedParameter(parameter: "loras", family: model.family)
            }
            var seenLoRAs = Set<String>()
            var kept: [EngineLoRA] = []
            for l in loras {
                guard !l.modelId.isEmpty, seenLoRAs.insert(l.modelId).inserted else {
                    throw CatalogueRequestError.invalidLoRA("Style '\(l.modelId)' is empty or listed twice")
                }
                guard l.weight.isFinite, l.weight >= 0, l.weight <= 2 else {
                    throw CatalogueRequestError.invalidLoRA("Style weight (\(l.weight)) must be a finite number in 0...2")
                }
                guard !l.files.isEmpty, l.files.allSatisfy({ $0.value.hasPrefix("/") }) else {
                    throw CatalogueRequestError.invalidLoRA("Style '\(l.modelId)' needs its files as absolute paths")
                }
                if l.weight > 0 { kept.append(l) }
            }
            lorasOut = kept.isEmpty ? nil : kept
        }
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

        case .ideogram46:
            if parameters.steps != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "steps", family: .ideogram46)
            }
            if parameters.sampler != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "sampler", family: .ideogram46)
            }
            if parameters.minArea != nil {
                throw CatalogueRequestError.unsupportedParameter(parameter: "minArea", family: .ideogram46)
            }
            let preset = parameters.preset ?? model.capabilities.defaultPreset ?? "V4_6_TURBO_12"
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
            preview: parameters.preview,
            loras: lorasOut
        )
    }
}
