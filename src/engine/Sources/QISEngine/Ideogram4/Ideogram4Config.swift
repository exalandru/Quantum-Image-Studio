import Foundation
import MLX
import MLXNN

// MARK: - Config

/// Configuration matching `mflux/models/ideogram4/model/ideogram4_transformer/config.py`.
public struct Ideogram4Config: Sendable, Equatable {
    public let embDim: Int
    public let numLayers: Int
    public let numHeads: Int
    public let intermediateSize: Int
    public let adalnDim: Int
    public let inChannels: Int
    public let llmFeaturesDim: Int
    public let ropeTheta: Int
    public let mropeSection: [Int]
    public let normEps: Float

    public init(
        embDim: Int = 4608,
        numLayers: Int = 34,
        numHeads: Int = 18,
        intermediateSize: Int = 12288,
        adalnDim: Int = 512,
        inChannels: Int = 128,
        llmFeaturesDim: Int = 4096 * 13,
        ropeTheta: Int = 5_000_000,
        mropeSection: [Int] = [24, 20, 20],
        normEps: Float = 1e-5
    ) {
        self.embDim = embDim
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.intermediateSize = intermediateSize
        self.adalnDim = adalnDim
        self.inChannels = inChannels
        self.llmFeaturesDim = llmFeaturesDim
        self.ropeTheta = ropeTheta
        self.mropeSection = mropeSection
        self.normEps = normEps
    }

    public static let `default` = Ideogram4Config()
}
