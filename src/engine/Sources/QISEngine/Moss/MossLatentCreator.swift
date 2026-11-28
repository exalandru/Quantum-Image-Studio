import Foundation
import MLX

public enum MossLatentError: Error, CustomStringConvertible {
    case invalidDimensions(width: Int, height: Int)

    public var description: String {
        switch self {
        case .invalidDimensions(let w, let h):
            return "MOSS-Image requires width and height in \(MossConstants.minImageDimension)...\(MossConstants.maxImageDimension) and divisible by \(MossConstants.spatialScale), got \(w)x\(h)."
        }
    }
}

/// Latent noise creation and dimension validation for MOSS-Image.
public enum MossLatentCreator {
    public static func validateDimensions(width: Int, height: Int) throws {
        guard width >= MossConstants.minImageDimension,
              height >= MossConstants.minImageDimension,
              width <= MossConstants.maxImageDimension,
              height <= MossConstants.maxImageDimension,
              width % MossConstants.spatialScale == 0,
              height % MossConstants.spatialScale == 0
        else {
            throw MossLatentError.invalidDimensions(width: width, height: height)
        }
    }

    /// Samples initial float32 noise `[1, 128, height/16, width/16]` matching `MOSSImageLatentCreator.create_noise`.
    public static func createNoise(seed: UInt64, width: Int, height: Int) throws -> MLXArray {
        try validateDimensions(width: width, height: height)
        let h = height / MossConstants.spatialScale
        let w = width / MossConstants.spatialScale
        let key = MLXRandom.key(seed)
        return MLXRandom.normal(
            [1, MossConstants.latentChannels, h, w],
            dtype: .float32,
            key: key
        )
    }
}
