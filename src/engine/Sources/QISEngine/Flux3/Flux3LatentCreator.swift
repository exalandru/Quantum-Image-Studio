import Foundation
import MLX

public enum Flux3DimensionError: Error, CustomStringConvertible {
    case nonPositive(label: String, value: Int)
    case notMultiple(label: String, value: Int, step: Int)

    public var description: String {
        switch self {
        case .nonPositive(let label, let value):
            return "\(label) must be >= \(Flux3Constants.downsamplingRatio), got \(value)"
        case .notMultiple(let label, let value, let step):
            return "\(label) must be a multiple of \(step), got \(value)"
        }
    }
}

/// Latent noise creation, RoPE grid coordinates, and Flux2VAE token encode/decode matching
/// `mflux/models/flux3/latent_creator/flux3_latent_creator.py`.
public enum Flux3LatentCreator {
    public static let downsamplingRatio = Flux3Constants.downsamplingRatio
    public static let imageRopeScale = Float(Flux3Constants.imageRopeScale)
    public static let latentChannels = Flux3Constants.latentChannels

    public static func validateDimensions(width: Int, height: Int) throws {
        for (label, value) in [("width", width), ("height", height)] {
            if value < downsamplingRatio {
                throw Flux3DimensionError.nonPositive(label: label, value: value)
            }
            if value % downsamplingRatio != 0 {
                throw Flux3DimensionError.notMultiple(label: label, value: value, step: downsamplingRatio)
            }
        }
    }

    public static func latentShape(height: Int, width: Int) throws -> (h: Int, w: Int) {
        try validateDimensions(width: width, height: height)
        return (height / downsamplingRatio, width / downsamplingRatio)
    }

    /// Creates initial latent noise `[1, h*w, 128]` in `float32` rounded through `bfloat16`,
    /// matching `Flux3LatentCreator.create_noise`.
    public static func createNoise(seed: UInt64, height: Int, width: Int) throws -> MLXArray {
        let (h, w) = try latentShape(height: height, width: width)
        let noise = MLXRandom.normal(
            [1, h * w, latentChannels],
            dtype: .float32,
            key: MLXRandom.key(seed)
        )
        return noise.asType(.bfloat16).asType(.float32)
    }

    /// Builds `(t=0, row*0.5, col*0.5, layer)` coordinates of shape `[h*w, 4]` in `float32`.
    public static func prepareIds(h: Int, w: Int, layer: Int = 0) -> MLXArray {
        let rows = broadcast(
            MLXArray(Int32(0) ..< Int32(h)).asType(.float32).expandedDimensions(axis: 1),
            to: [h, w]
        ).reshaped(-1) * imageRopeScale
        let cols = broadcast(
            MLXArray(Int32(0) ..< Int32(w)).asType(.float32).expandedDimensions(axis: 0),
            to: [h, w]
        ).reshaped(-1) * imageRopeScale
        let zeros = MLXArray.zeros(rows.shape, dtype: .float32)
        let layerCol = zeros + Float(layer)
        return stacked([zeros, rows, cols, layerCol], axis: 1)
    }

    /// Packs `[B, 128, h, w]` -> `[B, h*w, 128]`.
    public static func packLatents(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        return latents.reshaped(b, c, h * w).transposed(0, 2, 1)
    }

    /// Unpacks `[B, h*w, 128]` -> `[B, 128, h, w]`.
    public static func unpackLatents(_ latents: MLXArray, height: Int, width: Int) throws -> MLXArray {
        if latents.ndim == 4 { return latents }
        let (h, w) = try latentShape(height: height, width: width)
        let b = latents.dim(0)
        let seqLen = latents.dim(1)
        let c = latents.dim(2)
        precondition(seqLen == h * w, "Token count \(seqLen) does not match \(h)x\(w) latent grid")
        return latents.reshaped(b, h, w, c).transposed(0, 3, 1, 2)
    }

    /// Patchifies `[B, 32, H/8, W/8]` -> `[B, 128, H/16, W/16]`.
    public static func patchifyLatents(_ latents: MLXArray) -> MLXArray {
        var x = latents
        if x.ndim == 5 && x.dim(2) == 1 {
            x = x[0..., 0..., 0, 0..., 0...]
        }
        let b = x.dim(0)
        let c = x.dim(1)
        let h = x.dim(2)
        let w = x.dim(3)
        return x.reshaped(b, c, h / 2, 2, w / 2, 2)
            .transposed(0, 1, 3, 5, 2, 4)
            .reshaped(b, c * 4, h / 2, w / 2)
    }

    /// Unpatchifies `[B, 128, h, w]` -> `[B, 32, h*2, w*2]`.
    public static func unpatchifyLatents(_ latents: MLXArray) -> MLXArray {
        let b = latents.dim(0)
        let c = latents.dim(1)
        let h = latents.dim(2)
        let w = latents.dim(3)
        return latents.reshaped(b, c / 4, 2, 2, h, w)
            .transposed(0, 1, 4, 2, 5, 3)
            .reshaped(b, c / 4, h * 2, w * 2)
    }

    /// Denormalizes with `Flux2VAE` batch-norm stats, unpatchifies, casts to `bfloat16`, and decodes
    /// `[B, h*w, 128]` tokens to `[B, 3, h*16, w*16]` in `[-1, 1]`.
    public static func decodeTokens(vae: Flux2VAE, tokens: MLXArray, h: Int, w: Int) throws -> MLXArray {
        let unpacked = try unpackLatents(tokens, height: h * downsamplingRatio, width: w * downsamplingRatio)
        let bnMean = vae.bnRunningMean.reshaped(1, -1, 1, 1)
        let bnStd = sqrt(vae.bnRunningVar.reshaped(1, -1, 1, 1) + Flux2VAE.bnEps)
        let denorm = unpatchifyLatents(unpacked * bnStd + bnMean).asType(.bfloat16)
        return vae.decode(denorm)
    }

    /// Encodes `[B, 3, H, W]` image in `[-1, 1]` to normalized tokens `[B, h*w, 128]`
    /// (for future edit / reference-image conditioning).
    public static func encodeTokens(vae: Flux2VAE, image: MLXArray) -> MLXArray {
        let latents = patchifyLatents(vae.encode(image))
        let bnMean = vae.bnRunningMean.reshaped(1, -1, 1, 1).asType(latents.dtype)
        let bnStd = sqrt(vae.bnRunningVar.reshaped(1, -1, 1, 1) + Flux2VAE.bnEps).asType(latents.dtype)
        return packLatents((latents - bnMean) / bnStd)
    }
}
