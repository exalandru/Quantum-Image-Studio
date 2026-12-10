import Foundation

// MARK: - Separable Resamplers (matching Pillow Image.LANCZOS & Image.BICUBIC)

private struct ResampleCoeffs {
    let ksize: Int
    let precisionBits: Int
    let bounds: [(xmin: Int, count: Int)]
    let weightsFP: [Int32]
}

@inline(__always)
fileprivate func sinc(_ x: Double) -> Double {
    if x == 0.0 { return 1.0 }
    let px = x * Double.pi
    return sin(px) / px
}

@inline(__always)
fileprivate func lanczos3Filter(_ x: Double) -> Double {
    let ax = abs(x)
    if ax < 3.0 {
        return sinc(ax) * sinc(ax / 3.0)
    }
    return 0.0
}

@inline(__always)
fileprivate func bicubicFilter(_ x: Double) -> Double {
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

/// The two filters the engine uses, with Pillow's support radius.
enum ResampleKernel {
    case lanczos3
    case bicubic

    fileprivate var support: Double { self == .lanczos3 ? 3.0 : 2.0 }
    fileprivate var filter: (Double) -> Double { self == .lanczos3 ? lanczos3Filter : bicubicFilter }
}

/// Pillow's pass order: the vertical pass runs first only when the image shrinks vertically by more than twice what it
/// shrinks horizontally. The 8-bit intermediate image makes the order visible in the output.
// ref: Pillow src/libImaging/Resample.c `ImagingResampleInner` (`horizontal_first`)
func resampleHorizontalFirst(srcWidth: Int, srcHeight: Int, dstWidth: Int, dstHeight: Int) -> Bool {
    !((srcHeight - dstHeight) > 0 && (srcHeight - dstHeight) > (srcWidth - dstWidth) * 2)
}

/// Separable resampler over interleaved 8-bit pixels (`channels` bytes per pixel), matching Pillow `Image.resize`:
/// 22-bit fixed-point kernel weights, an 8-bit intermediate image, and Pillow's pass order.
func resampleInterleaved(
    _ src: [UInt8],
    channels: Int,
    srcWidth: Int,
    srcHeight: Int,
    dstWidth: Int,
    dstHeight: Int,
    kernel: ResampleKernel
) -> [UInt8] {
    if srcWidth == dstWidth && srcHeight == dstHeight {
        return src
    }

    let hCoeffs = buildResampleCoeffs(srcSize: srcWidth, dstSize: dstWidth, support: kernel.support, filter: kernel.filter)
    let vCoeffs = buildResampleCoeffs(srcSize: srcHeight, dstSize: dstHeight, support: kernel.support, filter: kernel.filter)

    /// One horizontal pass over `rows` rows of `inWidth` pixels, producing rows of `dstWidth` pixels.
    func horizontalPass(_ input: [UInt8], inWidth: Int, rows: Int) -> [UInt8] {
        let shift = hCoeffs.precisionBits
        let half: Int64 = 1 << (shift - 1)
        var out = [UInt8](repeating: 0, count: rows * dstWidth * channels)
        for y in 0 ..< rows {
            let inRow = y * inWidth * channels
            let outRow = y * dstWidth * channels
            for x in 0 ..< dstWidth {
                let (xmin, count) = hCoeffs.bounds[x]
                let wBase = x * hCoeffs.ksize
                for c in 0 ..< channels {
                    var acc = half
                    for j in 0 ..< count {
                        acc &+= Int64(input[inRow + (xmin + j) * channels + c]) &* Int64(hCoeffs.weightsFP[wBase + j])
                    }
                    out[outRow + x * channels + c] = clip8FP(acc, shift: shift)
                }
            }
        }
        return out
    }

    /// One vertical pass over an image of `width` pixels per row, producing `dstHeight` rows.
    func verticalPass(_ input: [UInt8], width: Int) -> [UInt8] {
        let shift = vCoeffs.precisionBits
        let half: Int64 = 1 << (shift - 1)
        let rowStride = width * channels
        var out = [UInt8](repeating: 0, count: dstHeight * rowStride)
        for y in 0 ..< dstHeight {
            let (ymin, count) = vCoeffs.bounds[y]
            let wBase = y * vCoeffs.ksize
            let outRow = y * rowStride
            for i in 0 ..< rowStride {
                var acc = half
                for j in 0 ..< count {
                    acc &+= Int64(input[(ymin + j) * rowStride + i]) &* Int64(vCoeffs.weightsFP[wBase + j])
                }
                out[outRow + i] = clip8FP(acc, shift: shift)
            }
        }
        return out
    }

    if resampleHorizontalFirst(srcWidth: srcWidth, srcHeight: srcHeight, dstWidth: dstWidth, dstHeight: dstHeight) {
        return verticalPass(horizontalPass(src, inWidth: srcWidth, rows: srcHeight), width: dstWidth)
    }
    return horizontalPass(verticalPass(src, width: srcWidth), inWidth: srcWidth, rows: dstHeight)
}

/// Separable Lanczos-3 RGB resampler matching Pillow `Image.LANCZOS` (interleaved RGB, 3 bytes per pixel).
public func lanczosResizeRGB(
    _ src: [UInt8],
    srcWidth: Int,
    srcHeight: Int,
    dstWidth: Int,
    dstHeight: Int
) -> [UInt8] {
    resampleInterleaved(src, channels: 3, srcWidth: srcWidth, srcHeight: srcHeight, dstWidth: dstWidth, dstHeight: dstHeight, kernel: .lanczos3)
}

/// Separable bicubic single-plane resampler (for alpha channel and reference images), matching Pillow `Image.BICUBIC`.
public func bicubicResizePlane(
    _ src: [UInt8],
    srcWidth: Int,
    srcHeight: Int,
    dstWidth: Int,
    dstHeight: Int
) -> [UInt8] {
    resampleInterleaved(src, channels: 1, srcWidth: srcWidth, srcHeight: srcHeight, dstWidth: dstWidth, dstHeight: dstHeight, kernel: .bicubic)
}
