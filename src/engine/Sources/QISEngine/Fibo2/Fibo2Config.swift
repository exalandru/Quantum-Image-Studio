import Foundation

/// Fibo 2.0 checkpoint variant sharing Qwen3-VL-4B text encoder, processor/tokenizer, and FLUX.2 VAE.
public enum Fibo2Variant: String, Codable, CaseIterable, Sendable {
    case dev = "dev"
    case turbo = "turbo"

    public static let allNames: [String] = allCases.map(\.rawValue)

    /// Default inference step count per Bria's model cards (Dev: 50, Edit Turbo: 4).
    public var defaultSteps: Int {
        switch self {
        case .dev: return 50
        case .turbo: return 4
        }
    }

    /// Default classifier-free guidance scale (Dev: 5.0, Edit Turbo: 1.0 = no guidance).
    public var defaultGuidance: Float {
        switch self {
        case .dev: return 5.0
        case .turbo: return 1.0
        }
    }

    public var supportsGuidance: Bool {
        switch self {
        case .dev: return true
        case .turbo: return false
        }
    }

    /// Component name in a converted QIS model directory (`MODEL-FORMAT.md`).
    public var transformerComponent: QISComponentName {
        switch self {
        case .dev: return .transformerDev
        case .turbo: return .transformerTurbo
        }
    }
}

public enum Fibo2Constants {
    public static let defaultWidth = 1024
    public static let defaultHeight = 1024
    public static let dimensionMultiple = 16
    public static let minDimension = 16
    public static let maxDimension = 512 * 16  // 8192 (512 RoPE positions * 16 px)
    public static let vaeScaleFactor = 8
    public static let latentChannels = 32
    public static let patchSize = 2
    public static let maxReferenceImages = 5
    public static let allowedQuantizationBits: Set<Int> = [8, 6, 4]
    public static let maxPromptLength = 4096
}

public struct Fibo2TransformerConfig: Sendable, Equatable {
    public let inChannels: Int
    public let patchSize: Int
    public let dim: Int
    public let nLayers: Int
    public let nRefinerLayers: Int
    public let nHeads: Int
    public let normEps: Float
    public let capFeatDim: Int
    public let injectionLayerIds: [Int]
    public let perceiverNumLayers: Int
    public let minNumGistTokens: Int
    public let maxNumGistTokens: Int
    public let gistStep: Int
    public let minTextLen: Int
    public let maxTextLen: Int
    public let ropeTheta: Double
    public let tScale: Float
    public let axesDims: [Int]
    public let axesLens: [Int]

    public var headDim: Int { dim / nHeads }
    public var ffnHiddenDim: Int { ((dim * 8) / 3) / 64 * 64 }  // 9536 for dim = 3584
    public var timeEmbDim: Int { min(dim, 256) }
    public var patchFeatureDim: Int { patchSize * patchSize * inChannels }

    public init(
        inChannels: Int = 32,
        patchSize: Int = 2,
        dim: Int = 3584,
        nLayers: Int = 44,
        nRefinerLayers: Int = 2,
        nHeads: Int = 28,
        normEps: Float = 1e-5,
        capFeatDim: Int = 7680,
        injectionLayerIds: [Int] = [6, 14, 22, 30, 38],
        perceiverNumLayers: Int = 2,
        minNumGistTokens: Int = 256,
        maxNumGistTokens: Int = 512,
        gistStep: Int = 64,
        minTextLen: Int = 256,
        maxTextLen: Int = 2048,
        ropeTheta: Double = 256.0,
        tScale: Float = 1000.0,
        axesDims: [Int] = [32, 48, 48],
        axesLens: [Int] = [2048, 512, 512]
    ) {
        self.inChannels = inChannels
        self.patchSize = patchSize
        self.dim = dim
        self.nLayers = nLayers
        self.nRefinerLayers = nRefinerLayers
        self.nHeads = nHeads
        self.normEps = normEps
        self.capFeatDim = capFeatDim
        self.injectionLayerIds = injectionLayerIds
        self.perceiverNumLayers = perceiverNumLayers
        self.minNumGistTokens = minNumGistTokens
        self.maxNumGistTokens = maxNumGistTokens
        self.gistStep = gistStep
        self.minTextLen = minTextLen
        self.maxTextLen = maxTextLen
        self.ropeTheta = ropeTheta
        self.tScale = tScale
        self.axesDims = axesDims
        self.axesLens = axesLens
    }

    public static let `default` = Fibo2TransformerConfig()
}

/// Filesystem paths for original (unconverted) Bria Fibo 2.0 Hugging Face snapshots.
/// `devRoot` holds the shared `text_encoder/`, `vae/`, `processor/`, and Dev `transformer/`.
/// `turboRoot` (optional companion) holds Edit Turbo's `transformer/` (and identical shared files).
public struct Fibo2ModelPaths: Sendable {
    public let devRoot: URL
    public let turboRoot: URL?

    public init(devRoot: URL, turboRoot: URL? = nil) {
        self.devRoot = devRoot
        self.turboRoot = turboRoot
    }

    public var textEncoderDir: URL { devRoot.appendingPathComponent("text_encoder") }
    public var vaeFile: URL { devRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors") }
    public var processorDir: URL { devRoot.appendingPathComponent("processor") }
    public var devTransformerDir: URL { devRoot.appendingPathComponent("transformer") }
    public var turboTransformerDir: URL? { turboRoot?.appendingPathComponent("transformer") }

    public func transformerDir(for variant: Fibo2Variant) -> URL {
        switch variant {
        case .dev:
            return devTransformerDir
        case .turbo:
            return turboTransformerDir ?? devTransformerDir
        }
    }
}
