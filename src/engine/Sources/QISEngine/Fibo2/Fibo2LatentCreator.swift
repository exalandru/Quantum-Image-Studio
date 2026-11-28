import Foundation
import MLX

public enum Fibo2DimensionError: Error, CustomStringConvertible {
    case invalidDimensions(width: Int, height: Int)

    public var description: String {
        switch self {
        case .invalidDimensions(let w, let h):
            return "Fibo 2.0 width and height must be multiples of \(Fibo2Constants.dimensionMultiple) in \(Fibo2Constants.minDimension)...\(Fibo2Constants.maxDimension), got \(w)x\(h)"
        }
    }
}

/// Noise creation, 2x2 latent patchify/unpatchify, and BatchNorm-normalized Flux2VAE encode/decode
/// matching `mflux/models/fibo2/latent_creator/fibo2_latent_creator.py`.
public enum Fibo2LatentCreator {
    public static func validateDimensions(width: Int, height: Int) throws {
        guard width >= Fibo2Constants.minDimension,
              height >= Fibo2Constants.minDimension,
              width <= Fibo2Constants.maxDimension,
              height <= Fibo2Constants.maxDimension,
              width % Fibo2Constants.dimensionMultiple == 0,
              height % Fibo2Constants.dimensionMultiple == 0
        else {
            throw Fibo2DimensionError.invalidDimensions(width: width, height: height)
        }
    }

    /// Starting noise `[1, 32, H/8, W/8]` in float32 matching `mx.random.normal(shape, key=mx.random.key(seed))`.
    public static func createNoise(seed: UInt64, width: Int, height: Int) -> MLXArray {
        let shape = [
            1,
            Fibo2Constants.latentChannels,
            height / Fibo2Constants.vaeScaleFactor,
            width / Fibo2Constants.vaeScaleFactor,
        ]
        return MLXRandom.normal(shape, dtype: .float32, key: MLXRandom.key(seed))
    }

    /// `[B, C, H, W]` -> `[B, 4*C, H/2, W/2]` matching `Flux2LatentCreator.patchify_latents`.
    public static func patchify(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        return latents
            .reshaped(b, c, h / 2, 2, w / 2, 2)
            .transposed(0, 1, 3, 5, 2, 4)
            .reshaped(b, c * 4, h / 2, w / 2)
    }

    /// `[B, 4*C, H, W]` -> `[B, C, 2*H, 2*W]` matching `Flux2VAE._unpatchify_latents`.
    public static func unpatchify(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        return latents
            .reshaped(b, c / 4, 2, 2, h, w)
            .transposed(0, 1, 4, 2, 5, 3)
            .reshaped(b, c / 4, h * 2, w * 2)
    }

    /// Denormalizes `[B, 32, H/8, W/8]` latents via `Flux2VAE` BatchNorm stats and decodes to `[B, 3, H, W]` in `[-1, 1]`.
    public static func decode(vae: Flux2VAE, latents: MLXArray) -> MLXArray {
        let packed = patchify(latents)
        let bnMean = vae.bnRunningMean.reshaped(1, -1, 1, 1)
        let bnStd = sqrt(vae.bnRunningVar.reshaped(1, -1, 1, 1) + Flux2VAE.bnEps)
        let denorm = unpatchify(packed * bnStd + bnMean)
        return vae.decode(denorm)
    }

    /// Encodes a uint8 RGB image to BatchNorm-normalized `[1, 32, H/8, W/8]` bf16 latents.
    public static func encodeImage(vae: Flux2VAE, image: RGBImageU8) -> MLXArray {
        let count = image.rgb.count
        var floats = [Float](repeating: 0, count: count)
        image.rgb.withUnsafeBufferPointer { src in
            floats.withUnsafeMutableBufferPointer { dst in
                for i in 0 ..< count {
                    dst[i] = Float(src[i]) / Float(127.5) - Float(1.0)
                }
            }
        }
        let pixels = MLXArray(floats, [1, image.height, image.width, 3])
            .transposed(0, 3, 1, 2)
            .asType(.bfloat16)
        let encoded = vae.encode(pixels)
        let packed = patchify(encoded)
        let bnMean = vae.bnRunningMean.asType(.float32).reshaped(1, -1, 1, 1)
        let bnStd = sqrt(vae.bnRunningVar.asType(.float32).reshaped(1, -1, 1, 1) + Flux2VAE.bnEps)
        let normalized = unpatchify((packed.asType(.float32) - bnMean) / bnStd)
        return normalized.asType(.bfloat16)
    }
}
