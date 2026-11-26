import Foundation

/// Configuration for the Qwen3 text decoder stack used by Krea 2.
/// Defaults match `mflux/models/krea2/model/krea2_text_encoder/text_encoder.py` (`Krea2TextEncoder`).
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

    public init(
        vocabSize: Int = 151_936,
        hiddenSize: Int = 2560,
        numHiddenLayers: Int = 36,
        numAttentionHeads: Int = 32,
        numKeyValueHeads: Int = 8,
        intermediateSize: Int = 9728,
        ropeTheta: Float = 5_000_000.0,
        rmsNormEps: Float = 1e-6,
        headDim: Int = 128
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
    }

    public static let krea2 = Qwen3TextConfig()
}
