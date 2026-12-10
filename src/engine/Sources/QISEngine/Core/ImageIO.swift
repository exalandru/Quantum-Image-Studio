import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Failures of the PNG reader and writer.
public enum ImageIOError: Error, CustomStringConvertible, Equatable {
    case imageReadFailed(String)
    case imageWriteFailed(String)

    public var description: String {
        switch self {
        case .imageReadFailed(let msg):
            return "failed to read input PNG: \(msg)"
        case .imageWriteFailed(let msg):
            return "failed to write output PNG: \(msg)"
        }
    }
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
        throw ImageIOError.imageReadFailed("file not found: \(url.path)")
    }
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else {
        throw ImageIOError.imageReadFailed("could not decode PNG at \(url.path)")
    }

    let width = cgImage.width
    let height = cgImage.height
    guard width > 0, height > 0 else {
        throw ImageIOError.imageReadFailed("empty image dimensions \(width)x\(height)")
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
        throw ImageIOError.imageReadFailed("failed to rasterize CGImage at \(url.path)")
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
            throw ImageIOError.imageWriteFailed("CGDataProvider creation failed")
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
            throw ImageIOError.imageWriteFailed("CGDataProvider creation failed")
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
        throw ImageIOError.imageWriteFailed("CGImage creation failed")
    }

    let parent = url.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL,
        UTType.png.identifier as CFString,
        1,
        nil
    ) else {
        throw ImageIOError.imageWriteFailed("CGImageDestination creation failed for \(url.path)")
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    guard CGImageDestinationFinalize(dest) else {
        throw ImageIOError.imageWriteFailed("CGImageDestinationFinalize failed for \(url.path)")
    }
}
