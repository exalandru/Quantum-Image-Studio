import Foundation

/// Constants for FLUX 3 Image Klein (distilled) matching mflux 0.24.0 (`mflux/models/flux3/`).
public enum Flux3Constants {
    public static let defaultSteps: Int = 16
    public static let defaultAlpha: Float = 6.93
    public static let downsamplingRatio: Int = 16
    public static let imageRopeScale: Double = 0.5
    public static let latentChannels: Int = 128
    /// 1-based HF hidden_states indices tapped by `Flux3PromptEncoder.OUTPUT_LAYERS`.
    /// Index `k` corresponds to 0-based decoder layer `k - 1` (layers 3, 7, 11, 15, 19, 23, 27, 31).
    public static let textOutputHiddenIndices: [Int] = [4, 8, 12, 16, 20, 24, 28, 32]
    public static let textMaxLength: Int = 4096
    public static let textPadMultiple: Int = 80
    /// Published ceiling on edit reference images (`Flux3ReferenceImages.MAX_REFERENCES` in mflux 0.24).
    public static let maxReferenceImages: Int = 10
}

/// Configuration for `Flux3Transformer` matching `transformer/config.json` and mflux `Flux3Transformer`.
public struct Flux3TransformerConfig: Sendable, Equatable {
    public let inChannels: Int
    public let condInChannels: Int
    public let numLayers: Int
    public let numSingleLayers: Int
    public let attentionHeadDim: Int
    public let numAttentionHeads: Int
    public let jointAttentionDim: Int
    public let timestepChannels: Int
    public let mlpRatio: Float
    public let axesDimsRope: [Int]
    public let ropeTheta: Double
    public let eps: Float
    public let flowMap: Bool

    public var innerDim: Int { numAttentionHeads * attentionHeadDim }
    public var mlpHiddenDim: Int { Int(Float(innerDim) * mlpRatio) }

    public init(
        inChannels: Int = 128,
        condInChannels: Int = 128,
        numLayers: Int = 5,
        numSingleLayers: Int = 28,
        attentionHeadDim: Int = 128,
        numAttentionHeads: Int = 24,
        jointAttentionDim: Int = 20480,
        timestepChannels: Int = 256,
        mlpRatio: Float = 3.0,
        axesDimsRope: [Int] = [32, 32, 32, 32],
        ropeTheta: Double = 10_000.0,
        eps: Float = 1e-6,
        flowMap: Bool = true
    ) {
        self.inChannels = inChannels
        self.condInChannels = condInChannels
        self.numLayers = numLayers
        self.numSingleLayers = numSingleLayers
        self.attentionHeadDim = attentionHeadDim
        self.numAttentionHeads = numAttentionHeads
        self.jointAttentionDim = jointAttentionDim
        self.timestepChannels = timestepChannels
        self.mlpRatio = mlpRatio
        self.axesDimsRope = axesDimsRope
        self.ropeTheta = ropeTheta
        self.eps = eps
        self.flowMap = flowMap
    }

    public static let `default` = Flux3TransformerConfig()
}

/// Filesystem layout for a local FLUX 3 Image Klein diffusers snapshot.
public struct Flux3ModelPaths: Sendable, Equatable {
    public let snapshotRoot: URL

    public init(snapshotRoot: URL) {
        self.snapshotRoot = snapshotRoot
    }

    public var transformerDirectory: URL {
        snapshotRoot.appendingPathComponent("transformer", isDirectory: true)
    }

    public var textEncoderDirectory: URL {
        snapshotRoot.appendingPathComponent("text_encoder", isDirectory: true)
    }

    public var vaeURL: URL {
        snapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }
}
