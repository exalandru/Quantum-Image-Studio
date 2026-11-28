import Foundation
import MLX

public enum Fibo2ReferenceError: Error, CustomStringConvertible {
    case emptyReferences
    case tooManyReferences(count: Int, max: Int)

    public var description: String {
        switch self {
        case .emptyReferences:
            return "Fibo 2.0 references must contain at least 1 image"
        case .tooManyReferences(let count, let max):
            return "Fibo 2.0 accepts at most \(max) reference images, got \(count)"
        }
    }
}

public struct Fibo2PreparedReferences: Sendable {
    /// Cropped RGB images for VAE context-latent encoding.
    public let vaeImages: [RGBImageU8]
    /// Thumbnail-bounded (<= 768px) RGB images for Qwen3-VL vision encoding.
    public let visionImages: [RGBImageU8]
    /// Resolved output dimensions (multiples of 16).
    public let width: Int
    public let height: Int
}

public struct Fibo2VisionInputs {
    public let pixelValues: MLXArray               // [totalPatches, 1536], float32
    public let imageGridTHW: [(t: Int, h: Int, w: Int)]
}

/// Exact port of `Fibo2EditImages` (`mflux/models/fibo2/variants/edit/fibo2_edit_images.py`)
/// and Qwen2VL vision patchification with Fibo 2.0's `processor_config.json` parameters.
public enum Fibo2ReferenceImages {
    public static let maxReferences = Fibo2Constants.maxReferenceImages
    public static let trainedArea = 1024 * 1024
    public static let multiple = Fibo2Constants.dimensionMultiple
    public static let textEncoderImageSize = 768

    // From briaai/Fibo-2.0-dev/processor/processor_config.json
    public static let visionPatchSize = 16
    public static let visionMergeSize = 2
    public static let visionTemporalPatchSize = 2
    public static let visionMinPixels = 3_136
    public static let visionMaxPixels = 1_605_632

    public static func prepare(
        urls: [URL],
        width: Int,
        height: Int
    ) throws -> Fibo2PreparedReferences {
        guard !urls.isEmpty else {
            throw Fibo2ReferenceError.emptyReferences
        }
        guard urls.count <= maxReferences else {
            throw Fibo2ReferenceError.tooManyReferences(count: urls.count, max: maxReferences)
        }
        try Fibo2LatentCreator.validateDimensions(width: width, height: height)

        let rawImages = try urls.map { try loadRGBImage(from: $0) }
        let outW = 16 * (width / 16)
        let outH = 16 * (height / 16)

        let sizes: [(Int, Int)]
        if rawImages.count == 1 {
            sizes = [(outW, outH)]
        } else {
            sizes = rawImages.map { trainedSize(aspectRatio: Double($0.width) / Double($0.height)) }
        }

        var vaeImages: [RGBImageU8] = []
        var visionImages: [RGBImageU8] = []
        vaeImages.reserveCapacity(rawImages.count)
        visionImages.reserveCapacity(rawImages.count)

        for (img, (w, h)) in zip(rawImages, sizes) {
            let crop = resizeAndCrop(img, width: w, height: h)
            vaeImages.append(crop)
            visionImages.append(thumbnail(crop, maxSize: textEncoderImageSize))
        }

        return Fibo2PreparedReferences(
            vaeImages: vaeImages,
            visionImages: visionImages,
            width: outW,
            height: outH
        )
    }

    /// Exact port of `Fibo2EditImages.trained_size`.
    public static func trainedSize(aspectRatio: Double) -> (Int, Int) {
        let minSide = 4 * multiple
        var bestKey: (crop: Double, areaDiff: Int, negWidth: Int) = (Double.infinity, Int.max, 0)
        var bestSize = (1024, 1024)

        var w = minSide
        while w < (2 * trainedArea) / minSide {
            var h = minSide
            let maxH = (2 * trainedArea) / w
            while h < maxH {
                let prod = w * h
                if Double(prod) >= 0.9 * Double(trainedArea) && Double(prod) <= 1.1 * Double(trainedArea) {
                    let ratio = Double(w) / Double(h)
                    let crop = (1.0 - min(ratio / aspectRatio, aspectRatio / ratio))
                    let roundedCrop = (crop * 1e9).rounded() / 1e9
                    let key = (roundedCrop, abs(prod - trainedArea), -w)
                    if key.0 < bestKey.0
                        || (key.0 == bestKey.0 && key.1 < bestKey.1)
                        || (key.0 == bestKey.0 && key.1 == bestKey.1 && key.2 < bestKey.2)
                    {
                        bestKey = key
                        bestSize = (w, h)
                    }
                }
                h += multiple
            }
            w += multiple
        }
        return bestSize
    }

    /// Scale to cover `width x height` keeping aspect ratio (Lanczos-3), then center-crop.
    public static func resizeAndCrop(_ image: RGBImageU8, width: Int, height: Int) -> RGBImageU8 {
        let scale = max(Double(height) / Double(image.height), Double(width) / Double(image.width))
        let resizedW = Int(ceil(Double(image.width) * scale))
        let resizedH = Int(ceil(Double(image.height) * scale))
        let resizedRGB: [UInt8]
        if resizedW == image.width && resizedH == image.height {
            resizedRGB = image.rgb
        } else {
            resizedRGB = lanczosResizeRGB(
                image.rgb,
                srcWidth: image.width,
                srcHeight: image.height,
                dstWidth: resizedW,
                dstHeight: resizedH
            )
        }
        let left = (resizedW - width) / 2
        let top = (resizedH - height) / 2
        if left == 0 && top == 0 && resizedW == width && resizedH == height {
            return RGBImageU8(width: width, height: height, rgb: resizedRGB)
        }
        var cropped = [UInt8](repeating: 0, count: width * height * 3)
        for row in 0 ..< height {
            let srcOff = ((top + row) * resizedW + left) * 3
            let dstOff = row * width * 3
            cropped.replaceSubrange(dstOff ..< (dstOff + width * 3), with: resizedRGB[srcOff ..< (srcOff + width * 3)])
        }
        return RGBImageU8(width: width, height: height, rgb: cropped)
    }

    /// Exact port of Pillow `Image.thumbnail((maxSize, maxSize))` (aspect-preserving downscale with Lanczos-3).
    public static func thumbnail(_ image: RGBImageU8, maxSize: Int) -> RGBImageU8 {
        guard image.width > maxSize || image.height > maxSize else {
            return image
        }
        let aspect = Double(image.width) / Double(image.height)
        var targetW = maxSize
        var targetH = maxSize
        if Double(targetW) / Double(targetH) >= aspect {
            targetW = max(1, Int(floor(Double(targetH) * aspect + 0.5)))
        } else {
            targetH = max(1, Int(floor(Double(targetW) / aspect + 0.5)))
        }
        if targetW >= image.width && targetH >= image.height {
            return image
        }
        let rgb = lanczosResizeRGB(
            image.rgb,
            srcWidth: image.width,
            srcHeight: image.height,
            dstWidth: targetW,
            dstHeight: targetH
        )
        return RGBImageU8(width: targetW, height: targetH, rgb: rgb)
    }

    /// Patchifies RGB images for `Qwen3VLVisionModel` using Fibo 2.0's `processor_config.json` bounds.
    public static func preprocessVisionImages(_ images: [RGBImageU8]) -> Fibo2VisionInputs {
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

            let chw = MLXArray(floats, [targetH, targetW, 3]).transposed(2, 0, 1)
            let gridH = targetH / patch
            let gridW = targetW / patch

            var patches = chw
                .reshaped(3, gridH / merge, merge, patch, gridW / merge, merge, patch)
                .transposed(1, 4, 2, 5, 0, 3, 6)
            patches = broadcast(
                patches.expandedDimensions(axis: 5),
                to: [gridH / merge, gridW / merge, merge, merge, 3, temporal, patch, patch]
            )
            let flat = patches.reshaped(gridH * gridW, 3 * temporal * patch * patch)
            allPatches.append(flat)
            allGrids.append((t: 1, h: gridH, w: gridW))
        }

        let pixelValues = allPatches.count == 1 ? allPatches[0] : concatenated(allPatches, axis: 0)
        return Fibo2VisionInputs(pixelValues: pixelValues, imageGridTHW: allGrids)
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

    /// Loads a PNG (compositing alpha onto white to match `ImageUtil.load_image` default `composite_alpha=True`).
    private static func loadRGBImage(from url: URL) throws -> RGBImageU8 {
        let src = try readPNGImage(from: url)
        guard let alpha = src.alpha else {
            return RGBImageU8(width: src.width, height: src.height, rgb: src.rgb)
        }
        let pxCount = src.width * src.height
        var whiteRGB = [UInt8](repeating: 255, count: pxCount * 3)
        for i in 0 ..< pxCount {
            let a = Int(alpha[i])
            if a == 255 {
                whiteRGB[i * 3 + 0] = src.rgb[i * 3 + 0]
                whiteRGB[i * 3 + 1] = src.rgb[i * 3 + 1]
                whiteRGB[i * 3 + 2] = src.rgb[i * 3 + 2]
            } else if a > 0 {
                let inv = 255 - a
                whiteRGB[i * 3 + 0] = UInt8((Int(src.rgb[i * 3 + 0]) * a + 255 * inv + 127) / 255)
                whiteRGB[i * 3 + 1] = UInt8((Int(src.rgb[i * 3 + 1]) * a + 255 * inv + 127) / 255)
                whiteRGB[i * 3 + 2] = UInt8((Int(src.rgb[i * 3 + 2]) * a + 255 * inv + 127) / 255)
            }
        }
        return RGBImageU8(width: src.width, height: src.height, rgb: whiteRGB)
    }
}
