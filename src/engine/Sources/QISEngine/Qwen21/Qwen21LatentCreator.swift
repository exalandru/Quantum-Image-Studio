import Foundation
import MLX

public enum Qwen21DimensionError: Error, CustomStringConvertible, Equatable {
    case invalidDimensions(width: Int, height: Int)

    public var description: String {
        switch self {
        case .invalidDimensions(let width, let height):
            return "qwen21 width and height must be >= \(Qwen21Constants.dimensionStep) and multiples of \(Qwen21Constants.dimensionStep), got \(width)x\(height)"
        }
    }
}

/// Qwen-Image 2.1 latent creation and packing/unpacking, matching `qds/qwen21/latent_creator.py`.
public enum Qwen21LatentCreator {
    public static func validateDimensions(width: Int, height: Int) throws {
        let step = Qwen21Constants.dimensionStep
        guard width >= step, height >= step, width % step == 0, height % step == 0 else {
            throw Qwen21DimensionError.invalidDimensions(width: width, height: height)
        }
    }

    /// Generates seeded Gaussian noise packed as `[1, (H/16)*(W/16), 64]`.
    public static func createNoise(seed: UInt64, height: Int, width: Int) -> MLXArray {
        let latentH = height / Qwen21Constants.vaeScaleFactor
        let latentW = width / Qwen21Constants.vaeScaleFactor
        let key = MLXRandom.key(seed)
        let raw = MLXRandom.normal([1, Qwen21Constants.latentChannels, latentH, latentW], key: key)
        return packLatents(raw)
    }

    /// Flattens spatial dimensions to sequence: `[B, C, H, W] -> [B, H*W, C]`.
    public static func packLatents(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        return latents.reshaped(b, c, h * w).transposed(0, 2, 1)
    }

    /// Unflattens sequence back to `[B, C, H, W]`.
    public static func unpackLatents(_ latents: MLXArray, height: Int, width: Int) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(2)
        let latentH = height / Qwen21Constants.vaeScaleFactor
        let latentW = width / Qwen21Constants.vaeScaleFactor
        return latents.transposed(0, 2, 1).reshaped(b, c, latentH, latentW)
    }
}
