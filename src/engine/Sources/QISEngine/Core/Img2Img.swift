import Foundation
import MLX

/// Image-to-image initialization parameters matching mflux `Config(image_path, image_strength)`.
public struct QISInitImage: Sendable, Equatable {
    /// Absolute path to the input image (PNG).
    public let imageURL: URL
    /// Retention strength in `[0, 1]`:
    /// - `0.0`: pure noise (full text-to-image, all `steps` run).
    /// - `(0, 1]`: starts at `max(1, Int(Double(steps) * strength))` and runs `steps - start` steps.
    /// Higher values retain more of the input image (smaller starting sigma, fewer denoising steps).
    public let strength: Double

    public init(imageURL: URL, strength: Double) {
        self.imageURL = imageURL
        self.strength = strength
    }
}

/// Shared image-to-image helpers matching mflux `Config.init_time_step`, `ImageUtil`, and `LatentCreator`.
public enum QISImg2Img {
    /// Returns the 0-based sigma schedule start index (`Config.init_time_step` in mflux 0.19).
    public static func startStepIndex(steps: Int, strength: Double) -> Int {
        guard steps > 0, strength > 0.0 else { return 0 }
        let clamped = min(1.0, max(0.0, strength))
        return max(1, Int(Double(steps) * clamped))
    }

    /// Returns the number of denoising steps actually executed for `(steps, strength)`.
    public static func actualStepCount(steps: Int, strength: Double) -> Int {
        max(0, steps - startStepIndex(steps: steps, strength: strength))
    }

    /// Loads a PNG image, resizes to `(width, height)` with separable Lanczos-3 (matching Pillow `Image.LANCZOS`)
    /// when dimensions differ, and normalizes RGB to `[-1, 1]` float32 in `(1, 3, H, W)` NCHW layout.
    public static func loadAndPreprocessImage(at url: URL, width: Int, height: Int) throws -> MLXArray {
        let src = try readPNGImage(from: url)
        let rgb: [UInt8]
        if src.width != width || src.height != height {
            rgb = lanczosResizeRGB(
                src.rgb,
                srcWidth: src.width,
                srcHeight: src.height,
                dstWidth: width,
                dstHeight: height
            )
        } else {
            rgb = src.rgb
        }

        let inv255: Float = 1.0 / 255.0
        var floats = [Float](repeating: 0, count: width * height * 3)
        rgb.withUnsafeBufferPointer { srcPtr in
            floats.withUnsafeMutableBufferPointer { dstPtr in
                for i in 0 ..< rgb.count {
                    dstPtr[i] = 2.0 * (Float(srcPtr[i]) * inv255) - 1.0
                }
            }
        }
        return MLXArray(floats, [1, height, width, 3]).transposed(0, 3, 1, 2)
    }

    /// Encodes `imageURL` through `QwenImageVAE` into `(1, 16, H/8, W/8)` clean latents.
    public static func encodeCleanLatents(
        vae: QwenImageVAE,
        imageURL: URL,
        width: Int,
        height: Int
    ) throws -> MLXArray {
        let image = try loadAndPreprocessImage(at: imageURL, width: width, height: height)
        var encoded = vae.encode(image)
        if encoded.ndim == 5, encoded.dim(2) == 1 {
            encoded = encoded.squeezed(axis: 2)
        }
        return encoded
    }

    /// Flow-matching linear noise interpolation matching `LatentCreator.add_noise_by_interpolation`:
    /// `(1 - sigma) * clean + sigma * noise`.
    public static func addNoiseByInterpolation(
        clean: MLXArray,
        noise: MLXArray,
        sigma: MLXArray
    ) -> MLXArray {
        let s = sigma.asType(.float32)
        return (Float(1.0) - s) * clean + s * noise
    }

    public static func addNoiseByInterpolation(
        clean: MLXArray,
        noise: MLXArray,
        sigma: Float
    ) -> MLXArray {
        return (Float(1.0) - sigma) * clean + sigma * noise
    }
}
