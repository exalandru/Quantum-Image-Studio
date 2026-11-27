import Foundation

public enum ModelFamily: String, Codable, Equatable, Sendable, CaseIterable {
    case krea2
    case ideogram4
    case h3image
    case qwen21
    case anima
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
    public var stepsMin: Int?
    public var stepsMax: Int?
    public var defaultSteps: Int
    public var samplers: [String]
    public var defaultSampler: String?
    public var presets: [String]
    public var defaultPreset: String?
    public var sizeRules: SizeRules
    public var defaultMinArea: Int?
    public var minAreaMinimum: Int?

    public init(
        supportsNegativePrompt: Bool,
        stepsMin: Int? = nil,
        stepsMax: Int? = nil,
        defaultSteps: Int,
        samplers: [String] = [],
        defaultSampler: String? = nil,
        presets: [String] = [],
        defaultPreset: String? = nil,
        sizeRules: SizeRules,
        defaultMinArea: Int? = nil,
        minAreaMinimum: Int? = nil
    ) {
        self.supportsNegativePrompt = supportsNegativePrompt
        self.stepsMin = stepsMin
        self.stepsMax = stepsMax
        self.defaultSteps = defaultSteps
        self.samplers = samplers
        self.defaultSampler = defaultSampler
        self.presets = presets
        self.defaultPreset = defaultPreset
        self.sizeRules = sizeRules
        self.defaultMinArea = defaultMinArea
        self.minAreaMinimum = minAreaMinimum
    }
}

public struct ModelEntry: Codable, Equatable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var family: ModelFamily
    public var status: ModelStatus
    public var hfRepoID: String?
    public var snapshotRevision: String?
    /// Required file paths relative to the HF snapshot directory.
    public var requiredFiles: [String]
    /// Required file paths relative to an external text-encoder directory (H3-Image).
    public var externalTextEncoderFiles: [String]
    public var capabilities: ModelCapabilities
    /// QDS model keys that map onto this entry.
    public var qdsModelIDs: [String]

    public var requiresExternalTextEncoder: Bool {
        !externalTextEncoderFiles.isEmpty
    }

    public init(
        id: String,
        label: String,
        family: ModelFamily,
        status: ModelStatus,
        hfRepoID: String?,
        snapshotRevision: String?,
        requiredFiles: [String],
        externalTextEncoderFiles: [String] = [],
        capabilities: ModelCapabilities,
        qdsModelIDs: [String]
    ) {
        self.id = id
        self.label = label
        self.family = family
        self.status = status
        self.hfRepoID = hfRepoID
        self.snapshotRevision = snapshotRevision
        self.requiredFiles = requiredFiles
        self.externalTextEncoderFiles = externalTextEncoderFiles
        self.capabilities = capabilities
        self.qdsModelIDs = qdsModelIDs
    }
}

public struct ResolvedWeightPaths: Codable, Equatable, Sendable {
    public var root: URL
    public var textEncoder: URL?

    public init(root: URL, textEncoder: URL? = nil) {
        self.root = root
        self.textEncoder = textEncoder
    }
}

public struct GenerationParameters: Codable, Equatable, Sendable {
    public var requestID: String
    public var prompt: String
    public var negativePrompt: String?
    public var width: Int
    public var height: Int
    public var steps: Int?
    public var sampler: String?
    public var preset: String?
    public var minArea: Int?

    public init(
        requestID: String,
        prompt: String,
        negativePrompt: String? = nil,
        width: Int,
        height: Int,
        steps: Int? = nil,
        sampler: String? = nil,
        preset: String? = nil,
        minArea: Int? = nil
    ) {
        self.requestID = requestID
        self.prompt = prompt
        self.negativePrompt = negativePrompt
        self.width = width
        self.height = height
        self.steps = steps
        self.sampler = sampler
        self.preset = preset
        self.minArea = minArea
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
    public var root: String
    public var textEncoder: String?

    public init(root: String, textEncoder: String? = nil) {
        self.root = root
        self.textEncoder = textEncoder
    }
}

/// Wire payload for `PROTOCOL.md` `generate` request.
public struct EngineGenerateRequest: Codable, Equatable, Sendable {
    public var cmd: String
    public var id: String
    public var family: String
    public var weights: EngineGenerateWeights
    public var prompt: String
    public var width: Int
    public var height: Int
    public var images: [EngineGenerateImageTarget]
    public var steps: Int?
    public var sampler: String?
    public var preset: String?
    public var minArea: Int?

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
    case invalidSteps(Int, min: Int, max: Int)
    case invalidSampler(String, allowed: [String])
    case invalidPreset(String, allowed: [String])
    case invalidMinArea(Int, min: Int)
    case unsupportedParameter(parameter: String, family: ModelFamily)
    case missingExternalTextEncoder(modelID: String)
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
        case .invalidSteps(let value, let minVal, let maxVal):
            return "steps (\(value)) must be in \(minVal)...\(maxVal)"
        case .invalidSampler(let value, let allowed):
            return "Invalid sampler '\(value)'; allowed: \(allowed.joined(separator: ", "))"
        case .invalidPreset(let value, let allowed):
            return "Invalid preset '\(value)'; allowed: \(allowed.joined(separator: ", "))"
        case .invalidMinArea(let value, let minVal):
            return "minArea (\(value)) must be >= \(minVal)"
        case .unsupportedParameter(let param, let family):
            return "Parameter '\(param)' is not supported by family '\(family.rawValue)'"
        case .missingExternalTextEncoder(let modelID):
            return "Model '\(modelID)' requires an external textEncoder directory"
        case .serializationFailed:
            return "Failed to serialize engine request"
        }
    }
}

public enum Catalogue {
    private static let h3TransformerShards: [String] = (1...12).map {
        String(format: "transformer_diffusers/diffusion_pytorch_model-%05d-of-00012.safetensors", $0)
    }

    private static let h3TextEncoderShards: [String] = (1...14).map {
        String(format: "model-%05d-of-00014.safetensors", $0)
    }

    /// Single source of truth for all known models (available, planned, retired).
    public static let models: [ModelEntry] = [
        // ── Available (runnable by qis-engine today) ─────────────────────
        ModelEntry(
            id: "krea-2-turbo",
            label: "Krea 2 Turbo",
            family: .krea2,
            status: .available,
            hfRepoID: "krea/Krea-2-Turbo",
            snapshotRevision: "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7",
            requiredFiles: [
                "turbo.safetensors",
                "text_encoder/model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "vae/diffusion_pytorch_model.safetensors",
            ],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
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
            id: "ideogram-4",
            label: "Ideogram 4",
            family: .ideogram4,
            status: .available,
            hfRepoID: "ideogram-ai/ideogram-4-fp8",
            snapshotRevision: "ee79a7237b519f1402ceacf952f30c8a31ec5073",
            requiredFiles: [
                "transformer/diffusion_pytorch_model.safetensors",
                "unconditional_transformer/diffusion_pytorch_model.safetensors",
                "text_encoder/model.safetensors",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "vae/diffusion_pytorch_model.safetensors",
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
                "scheduler/scheduler_config.json",
            ],
            externalTextEncoderFiles: [
                "config.json",
                "model.safetensors.index.json",
            ] + h3TextEncoderShards,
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

        // ── Planned (Phase 4) ────────────────────────────────────────────
        ModelEntry(
            id: "qwen-image-2.1",
            label: "Qwen-Image 2.1",
            family: .qwen21,
            status: .planned,
            hfRepoID: "Qwen/Qwen-Image-2.1",
            snapshotRevision: "d26bb61231c349cf6b7896fa83353113880e1ba3",
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                stepsMin: 1,
                stepsMax: 100,
                defaultSteps: 40,
                sizeRules: SizeRules(
                    minDimension: 32,
                    maxDimension: nil,
                    multiple: 32,
                    defaultWidth: 2048,
                    defaultHeight: 2048
                )
            ),
            qdsModelIDs: ["qwen-image-2.1"]
        ),
        ModelEntry(
            id: "anima",
            label: "Anima",
            family: .anima,
            status: .planned,
            hfRepoID: "circlestone-labs/Anima",
            snapshotRevision: nil,
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                stepsMin: 1,
                stepsMax: 100,
                defaultSteps: 30,
                sizeRules: SizeRules(
                    minDimension: 512,
                    maxDimension: 1536,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["anima"]
        ),
        ModelEntry(
            id: "anima-turbo",
            label: "Anima Turbo",
            family: .anima,
            status: .planned,
            hfRepoID: "circlestone-labs/Anima",
            snapshotRevision: nil,
            requiredFiles: [],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: true,
                stepsMin: 1,
                stepsMax: 50,
                defaultSteps: 10,
                sizeRules: SizeRules(
                    minDimension: 512,
                    maxDimension: 1536,
                    multiple: 16,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["anima-turbo"]
        ),
        ModelEntry(
            id: "realesrgan-x4plus",
            label: "Real-ESRGAN ×4",
            family: .realesrgan,
            status: .planned,
            hfRepoID: "mlx-community/Real-ESRGAN-x4plus",
            snapshotRevision: "16c284e716eeec6a5634154c813b9148d35e8ea8",
            requiredFiles: ["model.safetensors"],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                defaultSteps: 1,
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: nil,
                    multiple: 1,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["realesrgan-x4plus"]
        ),
        ModelEntry(
            id: "realesrgan-x4plus-anime",
            label: "Real-ESRGAN ×4 Anime",
            family: .realesrgan,
            status: .planned,
            hfRepoID: "mlx-community/Real-ESRGAN-x4plus-anime-6B",
            snapshotRevision: nil,
            requiredFiles: ["model.safetensors"],
            capabilities: ModelCapabilities(
                supportsNegativePrompt: false,
                defaultSteps: 1,
                sizeRules: SizeRules(
                    minDimension: 16,
                    maxDimension: nil,
                    multiple: 1,
                    defaultWidth: 1024,
                    defaultHeight: 1024
                )
            ),
            qdsModelIDs: ["realesrgan-x4plus-anime"]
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

    /// Pure function that validates parameters and builds a PROTOCOL.md `generate` request.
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

        if let neg = parameters.negativePrompt,
           !neg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           !model.capabilities.supportsNegativePrompt {
            throw CatalogueRequestError.negativePromptUnsupported(modelID: model.id)
        }

        let wireWeights: EngineGenerateWeights
        var stepsOut: Int?
        var samplerOut: String?
        var presetOut: String?
        var minAreaOut: Int?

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
            wireWeights = EngineGenerateWeights(root: weights.root.path)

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
            wireWeights = EngineGenerateWeights(root: weights.root.path)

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
            guard let teURL = weights.textEncoder else {
                throw CatalogueRequestError.missingExternalTextEncoder(modelID: model.id)
            }
            if let minArea = parameters.minArea {
                let floor = model.capabilities.minAreaMinimum ?? 1024
                guard minArea >= floor else {
                    throw CatalogueRequestError.invalidMinArea(minArea, min: floor)
                }
                minAreaOut = minArea
            }
            wireWeights = EngineGenerateWeights(root: weights.root.path, textEncoder: teURL.path)

        default:
            throw CatalogueRequestError.modelNotAvailable(id: model.id, status: model.status)
        }

        return EngineGenerateRequest(
            cmd: "generate",
            id: parameters.requestID,
            family: model.family.rawValue,
            weights: wireWeights,
            prompt: parameters.prompt,
            width: parameters.width,
            height: parameters.height,
            images: images,
            steps: stepsOut,
            sampler: samplerOut,
            preset: presetOut,
            minArea: minAreaOut
        )
    }
}
