import Foundation

/// Configuration for the Qwen3 text decoder stack shared by Krea 2 (bf16) and Ideogram 4 (FP8).
public struct Qwen3TextConfig: Sendable, Equatable {
    public let vocabSize: Int
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let intermediateSize: Int
    public let ropeTheta: Float
    public let rmsNormEps: Float
    public let headDim: Int
    public let useFP8Linear: Bool

    public init(
        vocabSize: Int = 151_936,
        hiddenSize: Int = 2560,
        numHiddenLayers: Int = 36,
        numAttentionHeads: Int = 32,
        numKeyValueHeads: Int = 8,
        intermediateSize: Int = 9728,
        ropeTheta: Float = 5_000_000.0,
        rmsNormEps: Float = 1e-6,
        headDim: Int = 128,
        useFP8Linear: Bool = false
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.intermediateSize = intermediateSize
        self.ropeTheta = ropeTheta
        self.rmsNormEps = rmsNormEps
        self.headDim = headDim
        self.useFP8Linear = useFP8Linear
    }

    public static let krea2 = Qwen3TextConfig()

    public static let ideogram4 = Qwen3TextConfig(
        vocabSize: 151_936,
        hiddenSize: 4096,
        numHiddenLayers: 36,
        numAttentionHeads: 32,
        numKeyValueHeads: 8,
        intermediateSize: 12288,
        ropeTheta: 5_000_000.0,
        rmsNormEps: 1e-6,
        headDim: 128,
        useFP8Linear: true
    )
}
