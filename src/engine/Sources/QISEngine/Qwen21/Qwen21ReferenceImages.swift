import Foundation
import MLX

public enum Qwen21ReferenceError: Error, CustomStringConvertible {
    case tooManyReferences(count: Int, max: Int)

    public var description: String {
        switch self {
        case .tooManyReferences(let count, let max):
            return "Qwen-Image 2.1 accepts at most \(max) reference images, got \(count)"
        }
    }
}

/// Prepared Qwen-Image 2.1 reference image set matching `prepare_condition_images` in `src/server/qds/qwen21/model.py`.
public struct Qwen21PreparedReferences: Sendable {
    /// Resized RGBA buffers (length `width * height * 4` each) for VAE encoding.
    public let vaeRGBAImages: [(width: Int, height: Int, rgba: [UInt8])]
    /// White-flattened RGB buffers for the Qwen3-VL vision encoder.
    public let visionRGBImages: [RGBImageU8]
    /// Resized `(width, height)` for each reference image (multiples of 32).
    public let sizes: [(width: Int, height: Int)]
}

/// Vision-processor patchified output matching `Qwen2VLImageProcessorPil._preprocess`.
public struct Qwen21VisionInputs {
    public let pixelValues: MLXArray               // [totalPatches, 1536], float32
    public let imageGridTHW: [(t: Int, h: Int, w: Int)]
}

/// Reference-image resizing, RGBA/white-flattening, and Qwen3-VL vision patchification for Qwen-Image 2.1.
public enum Qwen21ReferenceImages {
    public static let maxReferences = Qwen21Constants.maxReferenceImages
    public static let defaultOutputResolution = Qwen21Constants.defaultOutputResolution
    public static let visionPatchSize = 16
    public static let visionMergeSize = 2
    public static let visionTemporalPatchSize = 2
    public static let visionMinPixels = 65_536
    public static let visionMaxPixels = 16_777_216

    /// Matches `calculate_dimensions(target_area, ratio)` in `src/server/qds/qwen21/model.py`.
    public static func calculateDimensions(targetArea: Int, ratio: Double) -> (width: Int, height: Int) {
        let s = sqrt(Double(targetArea) * ratio)
        let width = Int((s / 32.0).rounded(.toNearestOrEven)) * 32
        let height = Int(((s / ratio) / 32.0).rounded(.toNearestOrEven)) * 32
        return (max(width, 32), max(height, 32))
    }

    /// Loads and resizes 1..10 reference PNGs once, keeping RGBA for VAE and white-flattened RGB for Qwen3-VL.
    public static func prepare(
        urls: [URL],
        outputResolution: Int = defaultOutputResolution
    ) throws -> Qwen21PreparedReferences {
        guard urls.count <= maxReferences else {
            throw Qwen21ReferenceError.tooManyReferences(count: urls.count, max: maxReferences)
        }
        let targetArea = outputResolution * outputResolution
        var vaeRGBAImages: [(width: Int, height: Int, rgba: [UInt8])] = []
        var visionRGBImages: [RGBImageU8] = []
        var sizes: [(width: Int, height: Int)] = []
        vaeRGBAImages.reserveCapacity(urls.count)
        visionRGBImages.reserveCapacity(urls.count)
        sizes.reserveCapacity(urls.count)

        for url in urls {
            let src = try readPNGImage(from: url)
            let ratio = Double(src.width) / Double(src.height)
            let (dstW, dstH) = calculateDimensions(targetArea: targetArea, ratio: ratio)

            let resizedRGB: [UInt8]
            let resizedAlpha: [UInt8]
            if let alpha = src.alpha {
                // Resize RGBA matching Pillow: premultiply RGB by alpha, Lanczos-3 resize, unpremultiply.
                if dstW == src.width && dstH == src.height {
                    resizedRGB = src.rgb
                    resizedAlpha = alpha
                } else {
                    let premul = premultiplyRGB(src.rgb, alpha: alpha)
                    let rPremul = lanczosResizeRGB(premul, srcWidth: src.width, srcHeight: src.height, dstWidth: dstW, dstHeight: dstH)
                    let rAlphaRGB = lanczosResizeSinglePlane(alpha, srcWidth: src.width, srcHeight: src.height, dstWidth: dstW, dstHeight: dstH)
                    resizedRGB = unpremultiplyRGB(rPremul, alpha: rAlphaRGB)
                    resizedAlpha = rAlphaRGB
                }
            } else {
                resizedRGB = (dstW == src.width && dstH == src.height)
                    ? src.rgb
                    : lanczosResizeRGB(src.rgb, srcWidth: src.width, srcHeight: src.height, dstWidth: dstW, dstHeight: dstH)
                resizedAlpha = [UInt8](repeating: 255, count: dstW * dstH)
            }

            // Assemble RGBA for VAE and composite onto white (255, 255, 255) for Qwen3-VL vision.
            let pxCount = dstW * dstH
            var rgba = [UInt8](repeating: 255, count: pxCount * 4)
            var whiteRGB = [UInt8](repeating: 255, count: pxCount * 3)
            for i in 0 ..< pxCount {
                let r = resizedRGB[i * 3 + 0]
                let g = resizedRGB[i * 3 + 1]
                let b = resizedRGB[i * 3 + 2]
                let a = resizedAlpha[i]
                rgba[i * 4 + 0] = r
                rgba[i * 4 + 1] = g
                rgba[i * 4 + 2] = b
                rgba[i * 4 + 3] = a
                if a == 255 {
                    whiteRGB[i * 3 + 0] = r
                    whiteRGB[i * 3 + 1] = g
                    whiteRGB[i * 3 + 2] = b
                } else if a > 0 {
                    let ai = Int(a)
                    let inv = 255 - ai
                    whiteRGB[i * 3 + 0] = UInt8((Int(r) * ai + 255 * inv + 127) / 255)
                    whiteRGB[i * 3 + 1] = UInt8((Int(g) * ai + 255 * inv + 127) / 255)
                    whiteRGB[i * 3 + 2] = UInt8((Int(b) * ai + 255 * inv + 127) / 255)
                }
            }

            vaeRGBAImages.append((width: dstW, height: dstH, rgba: rgba))
            visionRGBImages.append(RGBImageU8(width: dstW, height: dstH, rgb: whiteRGB))
            sizes.append((width: dstW, height: dstH))
        }

        return Qwen21PreparedReferences(
            vaeRGBAImages: vaeRGBAImages,
            visionRGBImages: visionRGBImages,
            sizes: sizes
        )
    }

    /// Converts a resized RGBA buffer to `(1, 4, H, W)` float32 in `[-1, 1]` for `QwenImage21VAE.encode`.
    public static func vaeInputArray(width: Int, height: Int, rgba: [UInt8]) -> MLXArray {
        let count = rgba.count
        var floats = [Float](repeating: 0, count: count)
        rgba.withUnsafeBufferPointer { src in
            floats.withUnsafeMutableBufferPointer { dst in
                for i in 0 ..< count {
                    dst[i] = Float(src[i]) / Float(127.5) - Float(1.0)
                }
            }
        }
        return MLXArray(floats, [1, height, width, 4]).transposed(0, 3, 1, 2)
    }

    /// Preprocesses RGB images for `Qwen3VLVisionModel` matching `Qwen2VLImageProcessorPil._preprocess`:
    /// rescale (`1/255`), normalize (`mean=0.5, std=0.5`), and patchify to `[sum(gh*gw), 3*2*16*16]`.
    public static func preprocessVisionImages(_ images: [RGBImageU8]) -> Qwen21VisionInputs {
        let patch = visionPatchSize
        let merge = visionMergeSize
        let temporal = visionTemporalPatchSize
        let factor = patch * merge

        var allPatches: [MLXArray] = []
        var allGrids: [(t: Int, h: Int, w: Int)] = []
        allPatches.reserveCapacity(images.count)
        allGrids.reserveCapacity(images.count)

        for img in images {
            let (targetH, targetW) = smartResize(
                height: img.height,
                width: img.width,
                factor: factor,
                minPixels: visionMinPixels,
                maxPixels: visionMaxPixels
            )
            let rgb: [UInt8]
            if targetW != img.width || targetH != img.height {
                rgb = lanczosResizeRGB(
                    img.rgb,
                    srcWidth: img.width,
                    srcHeight: img.height,
                    dstWidth: targetW,
                    dstHeight: targetH
                )
            } else {
                rgb = img.rgb
            }

            // Rescale by 1/255 then normalize (x - 0.5) / 0.5 matching Qwen2VLImageProcessorPil (float64 rescale -> float32)
            let rescaleFactor: Double = 0.00392156862745098
            var floats = [Float](repeating: 0, count: rgb.count)
            rgb.withUnsafeBufferPointer { src in
                floats.withUnsafeMutableBufferPointer { dst in
                    for i in 0 ..< rgb.count {
                        let r = Float(Double(src[i]) * rescaleFactor)
                        dst[i] = (r - 0.5) / 0.5
                    }
                }
            }

            // [H, W, 3] -> [3, H, W]
            let chw = MLXArray(floats, [targetH, targetW, 3]).transposed(2, 0, 1)
            let gridH = targetH / patch
            let gridW = targetW / patch

            // Reshape to [3, gridH/merge, merge, patch, gridW/merge, merge, patch]
            // -> transpose (1, 4, 2, 5, 0, 3, 6): [gridH/merge, gridW/merge, merge, merge, 3, patch, patch]
            var patches = chw
                .reshaped(3, gridH / merge, merge, patch, gridW / merge, merge, patch)
                .transposed(1, 4, 2, 5, 0, 3, 6)
            // Broadcast temporal_patch_size = 2 at axis 5
            patches = broadcast(
                patches.expandedDimensions(axis: 5),
                to: [gridH / merge, gridW / merge, merge, merge, 3, temporal, patch, patch]
            )
            let flat = patches.reshaped(gridH * gridW, 3 * temporal * patch * patch)
            allPatches.append(flat)
            allGrids.append((t: 1, h: gridH, w: gridW))
        }

        let pixelValues = allPatches.count == 1 ? allPatches[0] : concatenated(allPatches, axis: 0)
        return Qwen21VisionInputs(pixelValues: pixelValues, imageGridTHW: allGrids)
    }

    private static func smartResize(
        height: Int,
        width: Int,
        factor: Int,
        minPixels: Int,
        maxPixels: Int
    ) -> (height: Int, width: Int) {
        var hBar = max(factor, Int((Double(height) / Double(factor)).rounded(.toNearestOrEven)) * factor)
        var wBar = max(factor, Int((Double(width) / Double(factor)).rounded(.toNearestOrEven)) * factor)
        if hBar * wBar > maxPixels {
            let beta = sqrt(Double(height * width) / Double(maxPixels))
            hBar = max(factor, Int(floor(Double(height) / beta / Double(factor))) * factor)
            wBar = max(factor, Int(floor(Double(width) / beta / Double(factor))) * factor)
        } else if hBar * wBar < minPixels {
            let beta = sqrt(Double(minPixels) / Double(height * width))
            hBar = Int(ceil(Double(height) * beta / Double(factor))) * factor
            wBar = Int(ceil(Double(width) * beta / Double(factor))) * factor
        }
        return (hBar, wBar)
    }

    private static func premultiplyRGB(_ rgb: [UInt8], alpha: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: rgb.count)
        for i in 0 ..< alpha.count {
            let a = Int(alpha[i])
            if a == 255 {
                out[i * 3 + 0] = rgb[i * 3 + 0]
                out[i * 3 + 1] = rgb[i * 3 + 1]
                out[i * 3 + 2] = rgb[i * 3 + 2]
            } else if a > 0 {
                out[i * 3 + 0] = UInt8((Int(rgb[i * 3 + 0]) * a + 127) / 255)
                out[i * 3 + 1] = UInt8((Int(rgb[i * 3 + 1]) * a + 127) / 255)
                out[i * 3 + 2] = UInt8((Int(rgb[i * 3 + 2]) * a + 127) / 255)
            }
        }
        return out
    }

    private static func unpremultiplyRGB(_ rgb: [UInt8], alpha: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: rgb.count)
        for i in 0 ..< alpha.count {
            let a = Int(alpha[i])
            if a == 255 {
                out[i * 3 + 0] = rgb[i * 3 + 0]
                out[i * 3 + 1] = rgb[i * 3 + 1]
                out[i * 3 + 2] = rgb[i * 3 + 2]
            } else if a > 0 {
                out[i * 3 + 0] = UInt8(min(255, (Int(rgb[i * 3 + 0]) * 255 + a / 2) / a))
                out[i * 3 + 1] = UInt8(min(255, (Int(rgb[i * 3 + 1]) * 255 + a / 2) / a))
                out[i * 3 + 2] = UInt8(min(255, (Int(rgb[i * 3 + 2]) * 255 + a / 2) / a))
            }
        }
        return out
    }

    private static func lanczosResizeSinglePlane(
        _ plane: [UInt8],
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int
    ) -> [UInt8] {
        // Pack into RGB triple, run exact Pillow Lanczos-3, extract channel 0.
        var packed = [UInt8](repeating: 0, count: plane.count * 3)
        for i in 0 ..< plane.count {
            let v = plane[i]
            packed[i * 3 + 0] = v
            packed[i * 3 + 1] = v
            packed[i * 3 + 2] = v
        }
        let resized = lanczosResizeRGB(packed, srcWidth: srcWidth, srcHeight: srcHeight, dstWidth: dstWidth, dstHeight: dstHeight)
        var out = [UInt8](repeating: 0, count: dstWidth * dstHeight)
        for i in 0 ..< out.count {
            out[i] = resized[i * 3]
        }
        return out
    }
}
