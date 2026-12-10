import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// JPEG files written from raw 8-bit RGB (h x w x 3): the live preview (latent-resolution map enlarged x8) and the clip poster
/// (frame 0 of the clip, long edge at most 640 px). ImageIO only, CPU.
public enum LTXJPEG {
    /// Enlarged `scale` times (high-quality interpolation), quality 0.8. Returns false when the file could not be written.
    @discardableResult
    public static func write(rgb: [UInt8], width: Int, height: Int, to url: URL, scale: Int = 8, quality: Double = 0.8) -> Bool {
        guard width > 0, height > 0, rgb.count >= width * height * 3, scale >= 1,
              let provider = CGDataProvider(data: Data(rgb[0 ..< (width * height * 3)]) as CFData),
              let cg = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                               space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return false }
        let (w, h) = (width * scale, height * scale)
        guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let big = ctx.makeImage(), let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return false }
        CGImageDestinationAddImage(dest, big, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(dest)
    }

    /// The first frame of `rgb` (frames x h x w x 3) as a JPEG poster, written atomically (`<url>.part`, then rename).
    public static func writePoster(rgb: [UInt8], width: Int, height: Int, to url: URL, maxEdge: Int = 640) throws {
        let part = URL(fileURLWithPath: url.path + ".part")
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: part)
        let frame = Array(rgb[0 ..< min(rgb.count, width * height * 3)])
        // scale down (never up) so the long edge is at most maxEdge: draw the frame into a smaller context
        let factor = min(1.0, Double(maxEdge) / Double(max(width, height)))
        let (w, h) = (max(1, Int((Double(width) * factor).rounded())), max(1, Int((Double(height) * factor).rounded())))
        guard frame.count == width * height * 3,
              let provider = CGDataProvider(data: Data(frame) as CFData),
              let cg = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                               space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent),
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw LTXError.message("cannot make the poster image for \(url.lastPathComponent)") }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let img = ctx.makeImage(), let dest = CGImageDestinationCreateWithURL(part as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw LTXError.message("cannot write the poster \(url.lastPathComponent)")
        }
        CGImageDestinationAddImage(dest, img, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { throw LTXError.message("cannot encode the poster \(url.lastPathComponent)") }
        try? FileManager.default.removeItem(at: url)
        try FileManager.default.moveItem(at: part, to: url)
    }
}
