import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Non-overlapping output tile coordinates `(x0, y0, x1, y1)` in input pixel space.
public struct TileRect: Equatable, Sendable {
    public let x0: Int
    public let y0: Int
    public let x1: Int
    public let y1: Int

    public init(x0: Int, y0: Int, x1: Int, y1: Int) {
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
    }
}

/// Computes the non-overlapping row-major tile grid matching `qds.upscale.pipeline.tile_grid`.
/// `tile <= 0` returns a single tile covering the entire image.
public func tileGrid(width: Int, height: Int, tile: Int) -> [TileRect] {
    if tile <= 0 {
        return [TileRect(x0: 0, y0: 0, x1: width, y1: height)]
    }
    var tiles: [TileRect] = []
    let cols = (width + tile - 1) / tile
    let rows = (height + tile - 1) / tile
    tiles.reserveCapacity(cols * rows)
    var y = 0
    while y < height {
        let y1 = min(y + tile, height)
        var x = 0
        while x < width {
            let x1 = min(x + tile, width)
            tiles.append(TileRect(x0: x, y0: y, x1: x1, y1: y1))
            x += tile
        }
        y += tile
    }
    return tiles
}

/// Host-side 8-bit RGB image with optional separate 8-bit alpha plane (1 byte per channel).
public struct RGBImageU8: Sendable {
    public let width: Int
    public let height: Int
    /// Interleaved RGB bytes (`height * width * 3`).
    public let rgb: [UInt8]
    /// Optional alpha plane (`height * width`), present only if the source PNG had an alpha channel.
    public let alpha: [UInt8]?

    public init(width: Int, height: Int, rgb: [UInt8], alpha: [UInt8]? = nil) {
        precondition(rgb.count == width * height * 3, "RGB buffer count mismatch")
        if let alpha {
            precondition(alpha.count == width * height, "alpha buffer count mismatch")
        }
        self.width = width
        self.height = height
        self.rgb = rgb
        self.alpha = alpha
    }
}

/// Reads a PNG file into an `RGBImageU8` (non-premultiplied RGB + optional alpha plane).
public func readPNGImage(from url: URL) throws -> RGBImageU8 {
    guard FileManager.default.fileExists(atPath: url.path) else {
        throw UpscaleError.imageReadFailed("file not found: \(url.path)")
    }
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else {
        throw UpscaleError.imageReadFailed("could not decode PNG at \(url.path)")
    }

    let width = cgImage.width
    let height = cgImage.height
    guard width > 0, height > 0 else {
        throw UpscaleError.imageReadFailed("empty image dimensions \(width)x\(height)")
    }

    let alphaInfo = cgImage.alphaInfo
    let hasAlpha = alphaInfo != .none && alphaInfo != .noneSkipFirst && alphaInfo != .noneSkipLast
    let colorSpace = CGColorSpaceCreateDeviceRGB()

    // Fast path for standard 8-bit sRGB/DeviceRGB non-premultiplied RGBA/RGB PNGs:
    // draw into an RGBA context; if alpha is present, unpremultiply RGB so colour values match PIL.
    var rgba = [UInt8](repeating: 0, count: width * height * 4)
    let bitmapInfo: CGBitmapInfo = hasAlpha
        ? CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        : CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)

    let rendered = rgba.withUnsafeMutableBytes { buf -> Bool in
        guard let base = buf.baseAddress,
              let ctx = CGContext(
                data: base,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo.rawValue
              )
        else {
            return false
        }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return true
    }
    guard rendered else {
        throw UpscaleError.imageReadFailed("failed to rasterize CGImage at \(url.path)")
    }

    let pixelCount = width * height
    var rgb = [UInt8](repeating: 0, count: pixelCount * 3)
    var alpha: [UInt8]? = hasAlpha ? [UInt8](repeating: 255, count: pixelCount) : nil

    if hasAlpha {
        for i in 0 ..< pixelCount {
            let a = rgba[i * 4 + 3]
            alpha![i] = a
            if a == 255 || a == 0 {
                rgb[i * 3 + 0] = rgba[i * 4 + 0]
                rgb[i * 3 + 1] = rgba[i * 4 + 1]
                rgb[i * 3 + 2] = rgba[i * 4 + 2]
            } else {
                let inv = 255.0 / Double(a)
                rgb[i * 3 + 0] = UInt8(min(255, Int((Double(rgba[i * 4 + 0]) * inv + 0.5).rounded(.towardZero))))
                rgb[i * 3 + 1] = UInt8(min(255, Int((Double(rgba[i * 4 + 1]) * inv + 0.5).rounded(.towardZero))))
                rgb[i * 3 + 2] = UInt8(min(255, Int((Double(rgba[i * 4 + 2]) * inv + 0.5).rounded(.towardZero))))
            }
        }
    } else {
        for i in 0 ..< pixelCount {
            rgb[i * 3 + 0] = rgba[i * 4 + 0]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
    }

    return RGBImageU8(width: width, height: height, rgb: rgb, alpha: alpha)
}

/// Writes an `RGBImageU8` to a PNG file (RGB if `alpha == nil`, RGBA otherwise).
public func writePNGImage(_ image: RGBImageU8, to url: URL) throws {
    let width = image.width
    let height = image.height
    let colorSpace = CGColorSpaceCreateDeviceRGB()

    let cgImage: CGImage?
    if let alpha = image.alpha {
        let pixelCount = width * height
        var rgba = [UInt8](repeating: 0, count: pixelCount * 4)
        for i in 0 ..< pixelCount {
            rgba[i * 4 + 0] = image.rgb[i * 3 + 0]
            rgba[i * 4 + 1] = image.rgb[i * 3 + 1]
            rgba[i * 4 + 2] = image.rgb[i * 3 + 2]
            rgba[i * 4 + 3] = alpha[i]
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw UpscaleError.imageWriteFailed("CGDataProvider creation failed")
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
        cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    } else {
        let data = Data(image.rgb)
        guard let provider = CGDataProvider(data: data as CFData) else {
            throw UpscaleError.imageWriteFailed("CGDataProvider creation failed")
        }
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
        cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 24,
            bytesPerRow: width * 3,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }

    guard let cgImage else {
        throw UpscaleError.imageWriteFailed("CGImage creation failed")
    }

    let parent = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw UpscaleError.imageWriteFailed("CGImageDestination creation failed for \(url.path)")
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw UpscaleError.imageWriteFailed("CGImageDestinationFinalize failed for \(url.path)")
    }
}

// MARK: - Separable Resamplers (matching Pillow Image.LANCZOS & Image.BICUBIC)

private struct ResampleCoeffs {
    let ksize: Int
    let precisionBits: Int
    let bounds: [(xmin: Int, count: Int)]
    let weightsFP: [Int32]
}

@inline(__always)
private func sinc(_ x: Double) -> Double {
    if x == 0.0 { return 1.0 }
    let px = x * Double.pi
    return sin(px) / px
}

@inline(__always)
private func lanczos3Filter(_ x: Double) -> Double {
    let ax = abs(x)
    if ax < 3.0 {
        return sinc(ax) * sinc(ax / 3.0)
    }
    return 0.0
}

@inline(__always)
private func bicubicFilter(_ x: Double) -> Double {
    // Pillow's Catmull-Rom bicubic (a = -0.5, support = 2.0)
    let ax = abs(x)
    if ax < 1.0 {
        return ((1.5 * ax - 2.5) * ax) * ax + 1.0
    } else if ax < 2.0 {
        return (((-0.5 * ax + 2.5) * ax) - 4.0) * ax + 2.0
    }
    return 0.0
}

private func buildResampleCoeffs(
    srcSize: Int,
    dstSize: Int,
    support: Double,
    filter: (Double) -> Double
) -> ResampleCoeffs {
    let scale = Double(srcSize) / Double(dstSize)
    let filterScale = max(1.0, scale)
    let scaledSupport = support * filterScale
    let ksize = Int(ceil(scaledSupport)) * 2 + 1

    var bounds: [(Int, Int)] = []
    bounds.reserveCapacity(dstSize)
    var weights = [Double](repeating: 0.0, count: dstSize * ksize)

    for xx in 0 ..< dstSize {
        let center = (Double(xx) + 0.5) * scale
        var xmin = Int(floor(center - scaledSupport + 0.5))
        if xmin < 0 { xmin = 0 }
        var xmax = Int(floor(center + scaledSupport + 0.5))
        if xmax > srcSize { xmax = srcSize }
        let count = max(0, xmax - xmin)
        bounds.append((xmin, count))

        let rowOffset = xx * ksize
        var ww = 0.0
        for j in 0 ..< count {
            let u = (Double(j + xmin) - center + 0.5) / filterScale
            let w = filter(u)
            weights[rowOffset + j] = w
            ww += w
        }
        if ww != 0.0 {
            let inv = 1.0 / ww
            for j in 0 ..< count {
                weights[rowOffset + j] *= inv
            }
        }
    }

    // Pillow normalize_coeffs_8bpc: 22-bit fixed point (32 - 8 - 2 = 22).
    let precisionBits = 22
    let fpScale = Double(1 << precisionBits)
    var weightsFP = [Int32](repeating: 0, count: dstSize * ksize)
    for i in 0 ..< weights.count {
        let v = weights[i]
        if v < 0.0 {
            weightsFP[i] = Int32((-0.5 + v * fpScale).rounded(.towardZero))
        } else {
            weightsFP[i] = Int32((0.5 + v * fpScale).rounded(.towardZero))
        }
    }

    return ResampleCoeffs(ksize: ksize, precisionBits: precisionBits, bounds: bounds, weightsFP: weightsFP)
}

@inline(__always)
private func clip8FP(_ ss: Int64, shift: Int) -> UInt8 {
    let v = ss >> shift
    if v <= 0 { return 0 }
    if v >= 255 { return 255 }
    return UInt8(v)
}

/// Separable Lanczos-3 (a=3) RGB resampler matching Pillow `Image.LANCZOS`.
/// Uses Pillow's exact 2-pass uint8 intermediate and 22-bit fixed-point kernel arithmetic.
public func lanczosResizeRGB(
    _ src: [UInt8],
    srcWidth: Int,
    srcHeight: Int,
    dstWidth: Int,
    dstHeight: Int
) -> [UInt8] {
    if srcWidth == dstWidth && srcHeight == dstHeight {
        return src
    }

    let hCoeffs = buildResampleCoeffs(srcSize: srcWidth, dstSize: dstWidth, support: 3.0, filter: lanczos3Filter)
    let vCoeffs = buildResampleCoeffs(srcSize: srcHeight, dstSize: dstHeight, support: 3.0, filter: lanczos3Filter)
    let hShift = hCoeffs.precisionBits
    let hHalf: Int64 = 1 << (hShift - 1)
    let vShift = vCoeffs.precisionBits
    let vHalf: Int64 = 1 << (vShift - 1)

    // Pass 1: horizontal (srcWidth x srcHeight -> dstWidth x srcHeight)
    var mid = [UInt8](repeating: 0, count: srcHeight * dstWidth * 3)
    src.withUnsafeBufferPointer { srcPtr in
        mid.withUnsafeMutableBufferPointer { midPtr in
            hCoeffs.weightsFP.withUnsafeBufferPointer { wPtr in
                let ksize = hCoeffs.ksize
                for y in 0 ..< srcHeight {
                    let srcRow = y * srcWidth * 3
                    let midRow = y * dstWidth * 3
                    for x in 0 ..< dstWidth {
                        let (xmin, count) = hCoeffs.bounds[x]
                        let wBase = x * ksize
                        var r = hHalf
                        var g = hHalf
                        var b = hHalf
                        for j in 0 ..< count {
                            let w = Int64(wPtr[wBase + j])
                            let idx = srcRow + (xmin + j) * 3
                            r &+= Int64(srcPtr[idx + 0]) &* w
                            g &+= Int64(srcPtr[idx + 1]) &* w
                            b &+= Int64(srcPtr[idx + 2]) &* w
                        }
                        let dstIdx = midRow + x * 3
                        midPtr[dstIdx + 0] = clip8FP(r, shift: hShift)
                        midPtr[dstIdx + 1] = clip8FP(g, shift: hShift)
                        midPtr[dstIdx + 2] = clip8FP(b, shift: hShift)
                    }
                }
            }
        }
    }

    // Pass 2: vertical (dstWidth x srcHeight -> dstWidth x dstHeight)
    var out = [UInt8](repeating: 0, count: dstHeight * dstWidth * 3)
    mid.withUnsafeBufferPointer { midPtr in
        out.withUnsafeMutableBufferPointer { outPtr in
            vCoeffs.weightsFP.withUnsafeBufferPointer { wPtr in
                let ksize = vCoeffs.ksize
                let rowStride = dstWidth * 3
                for y in 0 ..< dstHeight {
                    let (ymin, count) = vCoeffs.bounds[y]
                    let wBase = y * ksize
                    let outRow = y * rowStride
                    for x in 0 ..< dstWidth {
                        var r = vHalf
                        var g = vHalf
                        var b = vHalf
                        let xOff = x * 3
                        for j in 0 ..< count {
                            let w = Int64(wPtr[wBase + j])
                            let idx = (ymin + j) * rowStride + xOff
                            r &+= Int64(midPtr[idx + 0]) &* w
                            g &+= Int64(midPtr[idx + 1]) &* w
                            b &+= Int64(midPtr[idx + 2]) &* w
                        }
                        let dstIdx = outRow + xOff
                        outPtr[dstIdx + 0] = clip8FP(r, shift: vShift)
                        outPtr[dstIdx + 1] = clip8FP(g, shift: vShift)
                        outPtr[dstIdx + 2] = clip8FP(b, shift: vShift)
                    }
                }
            }
        }
    }

    return out
}

/// Separable bicubic single-plane resampler (for alpha channel and reference images, matching Pillow `Image.BICUBIC`).
///
/// Pillow runs the vertical pass first when the image shrinks vertically by more than twice what it shrinks horizontally (the
/// 8-bit intermediate image makes the pass order visible in the output); otherwise the horizontal pass first.
// ref: Pillow src/libImaging/Resample.c `ImagingResampleInner` (`horizontal_first`)
public func bicubicResizePlane(
    _ src: [UInt8],
    srcWidth: Int,
    srcHeight: Int,
    dstWidth: Int,
    dstHeight: Int
) -> [UInt8] {
    if srcWidth == dstWidth && srcHeight == dstHeight {
        return src
    }

    let hCoeffs = buildResampleCoeffs(srcSize: srcWidth, dstSize: dstWidth, support: 2.0, filter: bicubicFilter)
    let vCoeffs = buildResampleCoeffs(srcSize: srcHeight, dstSize: dstHeight, support: 2.0, filter: bicubicFilter)

    /// One horizontal pass over `rows` rows of width `inWidth`, producing rows of `dstWidth`.
    func horizontalPass(_ input: [UInt8], inWidth: Int, rows: Int) -> [UInt8] {
        let shift = hCoeffs.precisionBits
        let half: Int64 = 1 << (shift - 1)
        var out = [UInt8](repeating: 0, count: rows * dstWidth)
        for y in 0 ..< rows {
            let inRow = y * inWidth
            let outRow = y * dstWidth
            for x in 0 ..< dstWidth {
                let (xmin, count) = hCoeffs.bounds[x]
                let wBase = x * hCoeffs.ksize
                var acc = half
                for j in 0 ..< count {
                    acc &+= Int64(input[inRow + xmin + j]) &* Int64(hCoeffs.weightsFP[wBase + j])
                }
                out[outRow + x] = clip8FP(acc, shift: shift)
            }
        }
        return out
    }

    /// One vertical pass over a plane of `width` columns, producing `dstHeight` rows.
    func verticalPass(_ input: [UInt8], width: Int) -> [UInt8] {
        let shift = vCoeffs.precisionBits
        let half: Int64 = 1 << (shift - 1)
        var out = [UInt8](repeating: 0, count: dstHeight * width)
        for y in 0 ..< dstHeight {
            let (ymin, count) = vCoeffs.bounds[y]
            let wBase = y * vCoeffs.ksize
            let outRow = y * width
            for x in 0 ..< width {
                var acc = half
                for j in 0 ..< count {
                    acc &+= Int64(input[(ymin + j) * width + x]) &* Int64(vCoeffs.weightsFP[wBase + j])
                }
                out[outRow + x] = clip8FP(acc, shift: shift)
            }
        }
        return out
    }

    let horizontalFirst = !((srcHeight - dstHeight) > 0 && (srcHeight - dstHeight) > (srcWidth - dstWidth) * 2)
    if horizontalFirst {
        return verticalPass(horizontalPass(src, inWidth: srcWidth, rows: srcHeight), width: dstWidth)
    }
    return horizontalPass(verticalPass(src, width: srcWidth), inWidth: srcWidth, rows: dstHeight)
}

// MARK: - Tiled Upscale Pipeline

/// Telemetry from a Real-ESRGAN upscale run.
public struct UpscaleMetrics: Sendable {
    public let loadSeconds: Double
    public let upscaleSeconds: Double
    public let resampleSeconds: Double
    public let totalSeconds: Double
    public let tiles: Int
    public let inputWidth: Int
    public let inputHeight: Int
    public let outputWidth: Int
    public let outputHeight: Int
    public let peakMemoryBytes: Int
}

/// Tiled Real-ESRGAN upscaler matching `src/server/qds/upscale/pipeline.py`.
public enum UpscalePipeline {
    /// Runs `model` over a host RGB uint8 buffer (`height * width * 3`), quantising each tile
    /// to uint8 as it lands so host memory stays 1 byte per channel.
    public static func upscaleRGB(
        model: RRDBNet,
        rgb: [UInt8],
        width: Int,
        height: Int,
        tile: Int = 192,
        tilePad: Int = 10,
        nativeScale: Int = 4,
        shouldCancel: (() -> Bool)? = nil,
        onTile: ((Int, Int) -> Void)? = nil
    ) throws -> [UInt8] {
        precondition(rgb.count == width * height * 3, "RGB buffer size mismatch")

        let tiles = tileGrid(width: width, height: height, tile: tile)
        let outW = width * nativeScale
        let outH = height * nativeScale
        var out = [UInt8](repeating: 0, count: outH * outW * 3)
        let computeDType = model.dtype
        let inv255: Float = 1.0 / 255.0

        for (index, rect) in tiles.enumerated() {
            if shouldCancel?() == true {
                throw QISCancelled()
            }

            let px0 = max(rect.x0 - tilePad, 0)
            let py0 = max(rect.y0 - tilePad, 0)
            let px1 = min(rect.x1 + tilePad, width)
            let py1 = min(rect.y1 + tilePad, height)
            let pw = px1 - px0
            let ph = py1 - py0

            // Extract padded patch as float32 in [0, 1], then cast to model dtype.
            var patchF32 = [Float](repeating: 0, count: ph * pw * 3)
            rgb.withUnsafeBufferPointer { srcPtr in
                patchF32.withUnsafeMutableBufferPointer { dstPtr in
                    for row in 0 ..< ph {
                        let srcRowBase = ((py0 + row) * width + px0) * 3
                        let dstRowBase = row * pw * 3
                        let count = pw * 3
                        for i in 0 ..< count {
                            dstPtr[dstRowBase + i] = Float(srcPtr[srcRowBase + i]) * inv255
                        }
                    }
                }
            }

            let renderedF32: [Float] = autoreleasepool {
                let patch = MLXArray(patchF32, [1, ph, pw, 3]).asType(computeDType)
                let result = model(patch).asType(.float32)
                eval(result)
                return result.asArray(Float.self)
            }

            // Check finiteness over the full padded tile (matching QDS pipeline.py).
            for v in renderedF32 {
                if !v.isFinite {
                    throw UpscaleError.nonFiniteOutput(tile: index + 1, tiles: tiles.count)
                }
            }

            // Crop context padding and quantise directly into the uint8 output buffer.
            let renderedW = pw * nativeScale
            let cx0 = (rect.x0 - px0) * nativeScale
            let cy0 = (rect.y0 - py0) * nativeScale
            let tileOutW = (rect.x1 - rect.x0) * nativeScale
            let tileOutH = (rect.y1 - rect.y0) * nativeScale
            let dstX0 = rect.x0 * nativeScale
            let dstY0 = rect.y0 * nativeScale

            renderedF32.withUnsafeBufferPointer { srcPtr in
                out.withUnsafeMutableBufferPointer { outPtr in
                    for row in 0 ..< tileOutH {
                        let srcRowBase = ((cy0 + row) * renderedW + cx0) * 3
                        let dstRowBase = ((dstY0 + row) * outW + dstX0) * 3
                        let count = tileOutW * 3
                        for i in 0 ..< count {
                            let v = srcPtr[srcRowBase + i]
                            let clipped = v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v)
                            outPtr[dstRowBase + i] = UInt8(clipped * 255.0 + 0.5)
                        }
                    }
                }
            }

            onTile?(index + 1, tiles.count)
        }

        return out
    }

    /// End-to-end PNG upscale: reads `inputURL`, validates `MAX_RENDER_PIXELS`, runs tiled RRDBNet
    /// at native x4, resamples down with Lanczos if `scale == 2`, and writes `outputURL`.
    public static func upscalePNG(
        model: RRDBNet,
        spec: UpscalerSpec,
        inputURL: URL,
        outputURL: URL,
        scale: Int,
        loadSeconds: Double = 0.0,
        shouldCancel: (() -> Bool)? = nil,
        onTile: ((Int, Int) -> Void)? = nil
    ) throws -> UpscaleMetrics {
        guard UpscalerSpec.supportedScales.contains(scale) else {
            throw UpscaleError.invalidScale(scale)
        }

        let totalStart = CFAbsoluteTimeGetCurrent()
        let src = try readPNGImage(from: inputURL)
        try spec.validateInputSize(width: src.width, height: src.height)

        let tiles = tileGrid(width: src.width, height: src.height, tile: spec.tile)
        let upscaleStart = CFAbsoluteTimeGetCurrent()
        let renderedRGB = try upscaleRGB(
            model: model,
            rgb: src.rgb,
            width: src.width,
            height: src.height,
            tile: spec.tile,
            tilePad: spec.tilePad,
            nativeScale: spec.nativeScale,
            shouldCancel: shouldCancel,
            onTile: onTile
        )
        let upscaleSeconds = CFAbsoluteTimeGetCurrent() - upscaleStart

        if shouldCancel?() == true {
            throw QISCancelled()
        }

        let nativeW = src.width * spec.nativeScale
        let nativeH = src.height * spec.nativeScale
        let targetW = src.width * scale
        let targetH = src.height * scale

        let resampleStart = CFAbsoluteTimeGetCurrent()
        let finalRGB: [UInt8]
        if targetW != nativeW || targetH != nativeH {
            finalRGB = lanczosResizeRGB(
                renderedRGB,
                srcWidth: nativeW,
                srcHeight: nativeH,
                dstWidth: targetW,
                dstHeight: targetH
            )
        } else {
            finalRGB = renderedRGB
        }

        let finalAlpha: [UInt8]?
        if let srcAlpha = src.alpha {
            finalAlpha = bicubicResizePlane(
                srcAlpha,
                srcWidth: src.width,
                srcHeight: src.height,
                dstWidth: targetW,
                dstHeight: targetH
            )
        } else {
            finalAlpha = nil
        }
        let resampleSeconds = CFAbsoluteTimeGetCurrent() - resampleStart

        if shouldCancel?() == true {
            throw QISCancelled()
        }

        let outImage = RGBImageU8(width: targetW, height: targetH, rgb: finalRGB, alpha: finalAlpha)
        try writePNGImage(outImage, to: outputURL)

        let totalSeconds = CFAbsoluteTimeGetCurrent() - totalStart
        return UpscaleMetrics(
            loadSeconds: loadSeconds,
            upscaleSeconds: upscaleSeconds,
            resampleSeconds: resampleSeconds,
            totalSeconds: totalSeconds,
            tiles: tiles.count,
            inputWidth: src.width,
            inputHeight: src.height,
            outputWidth: targetW,
            outputHeight: targetH,
            peakMemoryBytes: Memory.peakMemory
        )
    }
}
