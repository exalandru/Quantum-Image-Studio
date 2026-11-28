import Foundation

/// Architecture constants and defaults for Qwen-Image 2.1, matching `src/server/qds/qwen21/config.py`.
public enum Qwen21Constants {
    public static let defaultWidth: Int = 2048
    public static let defaultHeight: Int = 2048
    public static let dimensionStep: Int = 32
    public static let defaultSteps: Int = 40
    public static let defaultGuidance: Float = 1.0
    public static let maxReferenceImages: Int = 10
    public static let defaultOutputResolution: Int = 1024

    public static let vaeScaleFactor: Int = 16
    public static let latentChannels: Int = 64

    public static let numTrainTimesteps: Int = 1000
    public static let baseImageSeqLen: Int = 256
    public static let maxImageSeqLen: Int = 8192
    public static let baseShift: Double = 0.5
    public static let maxShift: Double = 0.9
    public static let shiftTerminal: Double = 0.02

    public static let sysPrompt: String = "Comprehend and analyze the provided prompt."
    public static let dropIdx: Int = 14
    public static let imagePadTokenId: Int32 = 151_655

    public static let latentsMean: [Float] = [
        0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
        1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
        2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
        -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
        -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
        -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
        -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
        0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
    ]

    public static let latentsStd: [Float] = [
        3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791,
        3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756,
        3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
        3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467,
        3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
        3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
        3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959,
        3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
    ]
}

/// Configuration for `Qwen21Transformer`, matching `TRANSFORMER_OVERRIDES` in `qds/qwen21/config.py`.
public struct Qwen21TransformerConfig: Sendable, Equatable {
    public let patchSize: Int
    public let inChannels: Int
    public let outChannels: Int
    public let numLayers: Int
    public let attentionHeadDim: Int
    public let numAttentionHeads: Int
    public let contextInDim: Int
    public let mlpRatio: Int
    public let axesDimsRope: [Int]
    public let eps: Float
    public let causalCondition: Bool
    public let ropeTheta: Double

    public var innerDim: Int { numAttentionHeads * attentionHeadDim }

    public init(
        patchSize: Int = 1,
        inChannels: Int = 64,
        outChannels: Int = 64,
        numLayers: Int = 32,
        attentionHeadDim: Int = 128,
        numAttentionHeads: Int = 32,
        contextInDim: Int = 4096,
        mlpRatio: Int = 3,
        axesDimsRope: [Int] = [16, 56, 56],
        eps: Float = 1e-6,
        causalCondition: Bool = true,
        ropeTheta: Double = 10_000.0
    ) {
        self.patchSize = patchSize
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.numLayers = numLayers
        self.attentionHeadDim = attentionHeadDim
        self.numAttentionHeads = numAttentionHeads
        self.contextInDim = contextInDim
        self.mlpRatio = mlpRatio
        self.axesDimsRope = axesDimsRope
        self.eps = eps
        self.causalCondition = causalCondition
        self.ropeTheta = ropeTheta
    }

    public static let `default` = Qwen21TransformerConfig()
}

/// Configuration for `QwenImage21VAE`, matching `VAE_OVERRIDES` in `qds/qwen21/config.py`.
public struct Qwen21VAEConfig: Sendable, Equatable {
    public let inChannels: Int
    public let outChannels: Int
    public let baseDim: Int
    public let decoderBaseDim: Int
    public let dimMult: [Int]
    public let numResBlocks: Int
    public let zDim: Int
    public let temporalDownsample: [Bool]
    public let latentsMean: [Float]
    public let latentsStd: [Float]

    public init(
        inChannels: Int = 4,
        outChannels: Int = 4,
        baseDim: Int = 96,
        decoderBaseDim: Int = 144,
        dimMult: [Int] = [1, 2, 4, 8, 8],
        numResBlocks: Int = 2,
        zDim: Int = 64,
        temporalDownsample: [Bool] = [false, true, true, true],
        latentsMean: [Float] = Qwen21Constants.latentsMean,
        latentsStd: [Float] = Qwen21Constants.latentsStd
    ) {
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.baseDim = baseDim
        self.decoderBaseDim = decoderBaseDim
        self.dimMult = dimMult
        self.numResBlocks = numResBlocks
        self.zDim = zDim
        self.temporalDownsample = temporalDownsample
        self.latentsMean = latentsMean
        self.latentsStd = latentsStd
    }

    public static let `default` = Qwen21VAEConfig()
}

/// Filesystem locations for a local Qwen-Image 2.1 HuggingFace snapshot.
public struct Qwen21ModelPaths: Sendable {
    public let transformerDirectory: URL
    public let textEncoderDirectory: URL
    public let processorDirectory: URL
    public let vaeURL: URL

    public init(snapshotRoot: URL) {
        self.transformerDirectory = snapshotRoot.appendingPathComponent("transformer", isDirectory: true)
        self.textEncoderDirectory = snapshotRoot.appendingPathComponent("text_encoder", isDirectory: true)
        self.processorDirectory = snapshotRoot.appendingPathComponent("processor", isDirectory: true)
        self.vaeURL = snapshotRoot.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
    }
}
