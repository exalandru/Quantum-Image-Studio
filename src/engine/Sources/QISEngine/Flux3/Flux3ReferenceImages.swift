import Foundation
import MLX

public enum Flux3ReferenceError: Error, CustomStringConvertible {
    case emptyReferences
    case tooManyReferences(count: Int, max: Int)
    case imageTooSmall(width: Int, height: Int, minSide: Int)

    public var description: String {
        switch self {
        case .emptyReferences:
            return "FLUX 3 edit requires at least one reference image"
        case .tooManyReferences(let count, let max):
            return "FLUX 3 supports at most \(max) reference images, got \(count)"
        case .imageTooSmall(let w, let h, let minSide):
            return "reference image (\(w)x\(h)) is too small to condition on (needs >= \(minSide)px per side)"
        }
    }
}

/// Prepared FLUX 3 reference image set matching `mflux/models/flux3/latent_creator/flux3_reference_images.py`.
public struct Flux3PreparedReferences: Sendable {
    public let images: [RGBImageU8]
    public let singleRefBox: (left: Int, top: Int, right: Int, bottom: Int)?
}

/// Reference-image resizing, padding/cropping, and VAE token encoding for FLUX 3 Image Klein Edit.
///
/// Direct port of `mflux/models/flux3/latent_creator/flux3_reference_images.py` and
/// `mflux/models/flux3/variants/edit/flux3_klein_edit.py` (mflux 0.24.0).
public enum Flux3ReferenceImages {
    public static let downsamplingRatio = Flux3Constants.downsamplingRatio
    public static let matchMaxPixels = 4 * 1024 * 1024
    public static let minSide = 64
    public static let maxSide = 4096
    public static let maxReferences = Flux3Constants.maxReferenceImages
    public static let multiReferenceMaxPixels = 1024 * 1024

    public static func prepare(
        urls: [URL],
        cropToFit: Bool = true
    ) throws -> Flux3PreparedReferences {
        guard !urls.isEmpty else {
            throw Flux3ReferenceError.emptyReferences
        }
        guard urls.count <= maxReferences else {
            throw Flux3ReferenceError.tooManyReferences(count: urls.count, max: maxReferences)
        }
        let images = try urls.map { try readPNGImage(from: $0) }
        return try prepare(images: images, cropToFit: cropToFit)
    }

    public static func prepare(
        images: [RGBImageU8],
        cropToFit: Bool = true
    ) throws -> Flux3PreparedReferences {
        guard !images.isEmpty else {
            throw Flux3ReferenceError.emptyReferences
        }
        guard images.count <= maxReferences else {
            throw Flux3ReferenceError.tooManyReferences(count: images.count, max: maxReferences)
        }
        if images.count > 1 {
            let prepped = try images.map { try prepareMultiReference($0) }
            return Flux3PreparedReferences(images: prepped, singleRefBox: nil)
        }
        let (prepped, box) = prepareReference(images[0])
        return Flux3PreparedReferences(images: [prepped], singleRefBox: cropToFit ? box : nil)
    }

    /// Computes `(fit, canvas)` for a single reference image, matching `Flux3ReferenceImages.reference_canvas`.
    public static func referenceCanvas(
        width: Int,
        height: Int
    ) -> (fit: (width: Int, height: Int), canvas: (width: Int, height: Int)) {
        var scale = min(
            1.0,
            sqrt(Double(matchMaxPixels) / Double(width * height)),
            Double(maxSide) / Double(max(width, height))
        )
        while true {
            let fitW = max(1, Int((Double(width) * scale).rounded(.toNearestOrEven)))
            let fitH = max(1, Int((Double(height) * scale).rounded(.toNearestOrEven)))
            let canvasW = min(maxSide, max(minSide, ceil16(fitW)))
            let canvasH = min(maxSide, max(minSide, ceil16(fitH)))
            if canvasW * canvasH <= matchMaxPixels {
                return ((fitW, fitH), (canvasW, canvasH))
            }
            scale *= 0.995
        }
    }

    /// Prepares a single reference image: Lanczos-3 resize to `fit`, then reflect/symmetric pad to `canvas`.
    public static func prepareReference(
        _ image: RGBImageU8
    ) -> (image: RGBImageU8, box: (left: Int, top: Int, right: Int, bottom: Int)?) {
        let (fit, canvas) = referenceCanvas(width: image.width, height: image.height)
        let resizedRGB: [UInt8]
        if fit.width != image.width || fit.height != image.height {
            resizedRGB = lanczosResizeRGB(
                image.rgb,
                srcWidth: image.width,
                srcHeight: image.height,
                dstWidth: fit.width,
                dstHeight: fit.height
            )
        } else {
            resizedRGB = image.rgb
        }
        let resized = RGBImageU8(width: fit.width, height: fit.height, rgb: resizedRGB)
        if canvas.width == fit.width && canvas.height == fit.height {
            return (resized, nil)
        }

        let left = (canvas.width - fit.width) / 2
        let top = (canvas.height - fit.height) / 2
        let useReflect = min(fit.width, fit.height) > downsamplingRatio
        let paddedRGB = padRGB(
            resizedRGB,
            srcWidth: fit.width,
            srcHeight: fit.height,
            dstWidth: canvas.width,
            dstHeight: canvas.height,
            padLeft: left,
            padTop: top,
            reflect: useReflect
        )
        let padded = RGBImageU8(width: canvas.width, height: canvas.height, rgb: paddedRGB)
        return (padded, (left, top, left + fit.width, top + fit.height))
    }

    /// Prepares one reference of a multi-reference edit: downscale to <= 1024² if larger, then center-crop to multiple of 16.
    public static func prepareMultiReference(_ image: RGBImageU8) throws -> RGBImageU8 {
        var width = image.width
        var height = image.height
        var rgb = image.rgb
        if width * height > multiReferenceMaxPixels {
            let scale = sqrt(Double(multiReferenceMaxPixels) / Double(width * height))
            let newW = Int(Double(width) * scale)
            let newH = Int(Double(height) * scale)
            rgb = lanczosResizeRGB(rgb, srcWidth: width, srcHeight: height, dstWidth: newW, dstHeight: newH)
            width = newW
            height = newH
        }
        let w = (width / downsamplingRatio) * downsamplingRatio
        let h = (height / downsamplingRatio) * downsamplingRatio
        guard w > 0, h > 0 else {
            throw Flux3ReferenceError.imageTooSmall(width: width, height: height, minSide: downsamplingRatio)
        }
        if w == width && h == height {
            return RGBImageU8(width: w, height: h, rgb: rgb)
        }
        let left = (width - w) / 2
        let top = (height - h) / 2
        var cropped = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h {
            let srcRow = ((top + y) * width + left) * 3
            let dstRow = (y * w) * 3
            cropped.replaceSubrange(dstRow ..< (dstRow + w * 3), with: rgb[srcRow ..< (srcRow + w * 3)])
        }
        return RGBImageU8(width: w, height: h, rgb: cropped)
    }

    /// Converts an `RGBImageU8` to `(1, 3, H, W)` float32 in `[-1, 1]`, matching `Flux3ReferenceImages.to_array`.
    public static func toArray(_ image: RGBImageU8) -> MLXArray {
        let count = image.rgb.count
        var floats = [Float](repeating: 0, count: count)
        image.rgb.withUnsafeBufferPointer { src in
            floats.withUnsafeMutableBufferPointer { dst in
                for i in 0 ..< count {
                    dst[i] = Float(src[i]) / Float(127.5) - Float(1.0)
                }
            }
        }
        return MLXArray(floats, [1, image.height, image.width, 3]).transposed(0, 3, 1, 2)
    }

    /// Encodes prepared reference images into `(condTokens, condIds)` matching `Flux3KleinEdit.encode_references`.
    public static func encodeReferences(
        vae: Flux2VAE,
        references: [RGBImageU8]
    ) throws -> (condTokens: MLXArray, condIds: MLXArray) {
        var tokenParts: [MLXArray] = []
        var idParts: [MLXArray] = []
        tokenParts.reserveCapacity(references.count)
        idParts.reserveCapacity(references.count)

        for (index, ref) in references.enumerated() {
            let imageArr = toArray(ref)
            let encoded = Flux3LatentCreator.encodeTokens(vae: vae, image: imageArr).asType(.bfloat16)
            let (h, w) = try Flux3LatentCreator.latentShape(height: ref.height, width: ref.width)
            let ids = Flux3LatentCreator.prepareIds(h: h, w: w, layer: -(1 + index))
            tokenParts.append(encoded)
            idParts.append(ids)
        }

        let condTokens = tokenParts.count == 1 ? tokenParts[0] : concatenated(tokenParts, axis: 1)
        let condIds = idParts.count == 1 ? idParts[0] : concatenated(idParts, axis: 0)
        return (condTokens, condIds)
    }

    private static func ceil16(_ value: Int) -> Int {
        ((value + downsamplingRatio - 1) / downsamplingRatio) * downsamplingRatio
    }

    /// Matches `numpy.pad(..., mode="reflect" | "symmetric")` for a single axis coordinate.
    private static func mapPadCoord(_ coord: Int, length: Int, reflect: Bool) -> Int {
        if length <= 1 { return 0 }
        var c = coord
        if reflect {
            // Mirror without repeating edge element: ... 2, 1, [0, 1, ..., L-1], L-2, L-3 ...
            while c < 0 || c >= length {
                if c < 0 { c = -c }
                if c >= length { c = 2 * (length - 1) - c }
            }
            return c
        } else {
            // Symmetric (repeating edge element): ... 1, 0, [0, 1, ..., L-1], L-1, L-2 ...
            while c < 0 || c >= length {
                if c < 0 { c = -c - 1 }
                if c >= length { c = 2 * length - 1 - c }
            }
            return c
        }
    }

    private static func padRGB(
        _ src: [UInt8],
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int,
        padLeft: Int,
        padTop: Int,
        reflect: Bool
    ) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: dstWidth * dstHeight * 3)
        let xMap = (0 ..< dstWidth).map { mapPadCoord($0 - padLeft, length: srcWidth, reflect: reflect) }
        let yMap = (0 ..< dstHeight).map { mapPadCoord($0 - padTop, length: srcHeight, reflect: reflect) }
        src.withUnsafeBufferPointer { sPtr in
            out.withUnsafeMutableBufferPointer { dPtr in
                for y in 0 ..< dstHeight {
                    let sy = yMap[y] * srcWidth
                    let dy = y * dstWidth
                    for x in 0 ..< dstWidth {
                        let sIdx = (sy + xMap[x]) * 3
                        let dIdx = (dy + x) * 3
                        dPtr[dIdx + 0] = sPtr[sIdx + 0]
                        dPtr[dIdx + 1] = sPtr[sIdx + 1]
                        dPtr[dIdx + 2] = sPtr[sIdx + 2]
                    }
                }
            }
        }
        return out
    }
}
