import Foundation
import MLX

public enum Ideogram4DimensionError: Error, CustomStringConvertible {
    case outOfRange(label: String, value: Int, min: Int, max: Int)
    case notMultiple(label: String, value: Int, step: Int)

    public var description: String {
        switch self {
        case .outOfRange(let label, let value, let minVal, let maxVal):
            return "\(label) must be in [\(minVal), \(maxVal)], got \(value)"
        case .notMultiple(let label, let value, let step):
            return "\(label) must be a multiple of \(step), got \(value)"
        }
    }
}

/// Latent noise creation, dimension validation, and unpacking matching
/// `mflux/models/ideogram4/latent_creator/ideogram4_latent_creator.py`.
public enum Ideogram4LatentCreator {
    public static let minDimension: Int = 256
    public static let maxDimension: Int = 2048
    public static let dimensionStep: Int = 16

    public static var latentShift: [Float] { IdeogramLatentNorm.shift }
    public static var latentScale: [Float] { IdeogramLatentNorm.scale }

    public static func validateDimensions(width: Int, height: Int) throws {
        for (label, value) in [("width", width), ("height", height)] {
            if value < minDimension || value > maxDimension {
                throw Ideogram4DimensionError.outOfRange(label: label, value: value, min: minDimension, max: maxDimension)
            }
            if value % dimensionStep != 0 {
                throw Ideogram4DimensionError.notMultiple(label: label, value: value, step: dimensionStep)
            }
        }
    }

    public static func createNoise(seed: UInt64, height: Int, width: Int, latentDim: Int = 128) -> MLXArray {
        IdeogramLatentNorm.createNoise(seed: seed, height: height, width: width, latentDim: latentDim)
    }

    /// Denormalizes and unpatchifies `[B, gridH*gridW, 128]` into `[B, 32, gridH*2, gridW*2]` (`bfloat16`).
    public static func unpackLatents(_ latents: MLXArray, height: Int, width: Int) -> MLXArray {
        IdeogramLatentNorm.unpack(latents, gridH: height / 16, gridW: width / 16)
    }
}
