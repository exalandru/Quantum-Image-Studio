import Foundation

/// Anima DiT checkpoint variant. Both variants share the Qwen3-0.6B text encoder,
/// `llm_adapter` text conditioner, tokenizers, and Qwen-Image VAE; only the 2B Cosmos DiT differs.
public enum AnimaVariant: String, Codable, CaseIterable, Sendable {
    case aesthetic = "aesthetic"
    case turbo = "turbo"

    public static let allNames: [String] = allCases.map(\.rawValue)

    public var defaultSteps: Int {
        switch self {
        case .aesthetic: return 30
        case .turbo: return 10
        }
    }

    public var defaultGuidance: Float {
        switch self {
        case .aesthetic: return 4.5
        case .turbo: return 1.0
        }
    }

    public var weightFilename: String {
        switch self {
        case .aesthetic: return "anima-aesthetic-v1.1.safetensors"
        case .turbo: return "anima-turbo-v1.0.safetensors"
        }
    }

    public var convertedComponent: QISComponentName {
        switch self {
        case .aesthetic: return .transformerAesthetic
        case .turbo: return .transformerTurbo
        }
    }
}

/// Constants for Anima (Aesthetic v1.1 + Turbo v1.0), matching `src/server/qds/anima/config.py`
/// and `src/server/qds/registry.py`.
public enum AnimaConstants {
    public static let vaeScaleFactor = 8
    public static let latentChannels = 16
    public static let maxSequenceLength = 512
    public static let sigmaShift: Double = 3.0
    public static let numTrainTimesteps: Double = 1000.0
    public static let minDimension = 512
    public static let maxDimension = 1536
    public static let dimensionMultiple = 16
    public static let defaultWidth = 1024
    public static let defaultHeight = 1024
    public static let checkpointPrefix = "model.diffusion_model."
    public static let adapterPrefix = "model.diffusion_model.llm_adapter."
    public static let allowedQuantizationBits: Set<Int> = [8, 6]
}

/// Configuration for Anima's 2B Cosmos-Predict2 DiT (`src/server/qds/anima/config.py`).
public struct AnimaTransformerConfig: Sendable, Equatable {
    public let inChannels: Int
    public let outChannels: Int
    public let numLayers: Int
    public let numAttentionHeads: Int
    public let attentionHeadDim: Int
    public let textEmbedDim: Int
    public let adalnLoraDim: Int
    public let mlpRatio: Float
    public let patchSize: (t: Int, h: Int, w: Int)
    public let ropeScale: (t: Double, h: Double, w: Double)
    public let maxSize: (t: Int, h: Int, w: Int)
    public let concatPaddingMask: Bool

    public var hiddenSize: Int { numAttentionHeads * attentionHeadDim }

    public init(
        inChannels: Int = 16,
        outChannels: Int = 16,
        numLayers: Int = 28,
        numAttentionHeads: Int = 16,
        attentionHeadDim: Int = 128,
        textEmbedDim: Int = 1024,
        adalnLoraDim: Int = 256,
        mlpRatio: Float = 4.0,
        patchSize: (t: Int, h: Int, w: Int) = (1, 2, 2),
        ropeScale: (t: Double, h: Double, w: Double) = (1.0, 4.0, 4.0),
        maxSize: (t: Int, h: Int, w: Int) = (128, 240, 240),
        concatPaddingMask: Bool = true
    ) {
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.numLayers = numLayers
        self.numAttentionHeads = numAttentionHeads
        self.attentionHeadDim = attentionHeadDim
        self.textEmbedDim = textEmbedDim
        self.adalnLoraDim = adalnLoraDim
        self.mlpRatio = mlpRatio
        self.patchSize = patchSize
        self.ropeScale = ropeScale
        self.maxSize = maxSize
        self.concatPaddingMask = concatPaddingMask
    }

    public static let `default` = AnimaTransformerConfig()

    public static func == (lhs: AnimaTransformerConfig, rhs: AnimaTransformerConfig) -> Bool {
        lhs.inChannels == rhs.inChannels
            && lhs.outChannels == rhs.outChannels
            && lhs.numLayers == rhs.numLayers
            && lhs.numAttentionHeads == rhs.numAttentionHeads
            && lhs.attentionHeadDim == rhs.attentionHeadDim
            && lhs.textEmbedDim == rhs.textEmbedDim
            && lhs.adalnLoraDim == rhs.adalnLoraDim
            && lhs.mlpRatio == rhs.mlpRatio
            && lhs.patchSize == rhs.patchSize
            && lhs.ropeScale == rhs.ropeScale
            && lhs.maxSize == rhs.maxSize
            && lhs.concatPaddingMask == rhs.concatPaddingMask
    }
}

/// Configuration for Anima's 6-layer `llm_adapter` (`AnimaTextConditioner`).
public struct AnimaAdapterConfig: Sendable, Equatable {
    public let sourceDim: Int
    public let targetDim: Int
    public let modelDim: Int
    public let numLayers: Int
    public let numAttentionHeads: Int
    public let mlpRatio: Float
    public let targetVocabSize: Int
    public let minSequenceLength: Int

    public var headDim: Int { modelDim / numAttentionHeads }

    public init(
        sourceDim: Int = 1024,
        targetDim: Int = 1024,
        modelDim: Int = 1024,
        numLayers: Int = 6,
        numAttentionHeads: Int = 16,
        mlpRatio: Float = 4.0,
        targetVocabSize: Int = 32_128,
        minSequenceLength: Int = 512
    ) {
        self.sourceDim = sourceDim
        self.targetDim = targetDim
        self.modelDim = modelDim
        self.numLayers = numLayers
        self.numAttentionHeads = numAttentionHeads
        self.mlpRatio = mlpRatio
        self.targetVocabSize = targetVocabSize
        self.minSequenceLength = minSequenceLength
    }

    public static let `default` = AnimaAdapterConfig()
}

/// Paths into the official Anima HuggingFace snapshots:
/// - `snapshotRoot`: `circlestone-labs/Anima` (`split_files/diffusion_models/*`, `split_files/text_encoders/qwen_3_06b_base.safetensors`)
/// - `companionRoot`: `circlestone-labs/Anima-Base-v1.0-Diffusers` (`vae/`, `tokenizer/`, `t5_tokenizer/`)
public struct AnimaModelPaths: Sendable {
    public let snapshotRoot: URL
    public let companionRoot: URL

    public init(snapshotRoot: URL, companionRoot: URL? = nil) {
        self.snapshotRoot = snapshotRoot
        self.companionRoot = Self.resolveCompanionRoot(mainSnapshotRoot: snapshotRoot, explicit: companionRoot)
    }

    public var diffusionModelsDirectory: URL {
        snapshotRoot.appendingPathComponent("split_files/diffusion_models", isDirectory: true)
    }

    public func transformerURL(for variant: AnimaVariant) -> URL {
        diffusionModelsDirectory.appendingPathComponent(variant.weightFilename)
    }

    public var aestheticTransformerURL: URL {
        transformerURL(for: .aesthetic)
    }

    public var turboTransformerURL: URL {
        transformerURL(for: .turbo)
    }

    public var textEncoderURL: URL {
        snapshotRoot.appendingPathComponent("split_files/text_encoders/qwen_3_06b_base.safetensors")
    }

    public var vaeURL: URL {
        companionRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }

    public var qwenTokenizerDirectory: URL {
        companionRoot.appendingPathComponent("tokenizer", isDirectory: true)
    }

    public var t5TokenizerDirectory: URL {
        companionRoot.appendingPathComponent("t5_tokenizer", isDirectory: true)
    }

    /// Resolves the companion diffusers snapshot when not passed explicitly:
    /// 1. Explicit URL if provided
    /// 2. `snapshotRoot` itself if it already contains `vae/` and `t5_tokenizer/`
    /// 3. Sibling HF cache entry `models--circlestone-labs--Anima-Base-v1.0-Diffusers/snapshots/<rev>`
    public static func resolveCompanionRoot(mainSnapshotRoot: URL, explicit: URL?) -> URL {
        if let explicit { return explicit }
        let fm = FileManager.default
        if fm.fileExists(atPath: mainSnapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors").path),
           fm.fileExists(atPath: mainSnapshotRoot.appendingPathComponent("t5_tokenizer/tokenizer.json").path)
        {
            return mainSnapshotRoot
        }
        // Standard HF cache layout: <hub>/models--circlestone-labs--Anima/snapshots/<rev>
        let hubDir = mainSnapshotRoot
            .deletingLastPathComponent() // snapshots
            .deletingLastPathComponent() // models--circlestone-labs--Anima
            .deletingLastPathComponent() // hub
        let companionSnapshots = hubDir
            .appendingPathComponent("models--circlestone-labs--Anima-Base-v1.0-Diffusers/snapshots", isDirectory: true)
        if let entries = try? fm.contentsOfDirectory(at: companionSnapshots, includingPropertiesForKeys: nil)
            .sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
        {
            for dir in entries {
                if fm.fileExists(atPath: dir.appendingPathComponent("vae/diffusion_pytorch_model.safetensors").path) {
                    return dir
                }
            }
        }
        return mainSnapshotRoot
    }
}
