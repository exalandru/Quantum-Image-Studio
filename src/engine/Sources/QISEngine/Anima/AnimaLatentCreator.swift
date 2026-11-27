import Foundation
import MLX

public enum AnimaDimensionError: Error, CustomStringConvertible {
    case invalidDimensions(width: Int, height: Int)

    public var description: String {
        switch self {
        case .invalidDimensions(let w, let h):
            return "Anima width and height must be in \(AnimaConstants.minDimension)...\(AnimaConstants.maxDimension) and multiples of \(AnimaConstants.dimensionMultiple), got \(w)x\(h)"
        }
    }
}

/// Anima latents: 16 channels at 1/8 image resolution, never packed (`[B, 16, H/8, W/8]`).
/// Mirrors `src/server/qds/anima/latent_creator.py`.
public enum AnimaLatentCreator {
    public static func validateDimensions(width: Int, height: Int) throws {
        guard width >= AnimaConstants.minDimension,
              height >= AnimaConstants.minDimension,
              width <= AnimaConstants.maxDimension,
              height <= AnimaConstants.maxDimension,
              width % AnimaConstants.dimensionMultiple == 0,
              height % AnimaConstants.dimensionMultiple == 0
        else {
            throw AnimaDimensionError.invalidDimensions(width: width, height: height)
        }
    }

    public static func createNoise(seed: UInt64, height: Int, width: Int) -> MLXArray {
        let key = MLXRandom.key(seed)
        return MLXRandom.normal(
            [1, AnimaConstants.latentChannels, height / AnimaConstants.vaeScaleFactor, width / AnimaConstants.vaeScaleFactor],
            dtype: .float32,
            key: key
        )
    }
}
