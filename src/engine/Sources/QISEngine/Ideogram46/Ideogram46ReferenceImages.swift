import Foundation
import ImageIO
import MLX

/// One encoded reference image of an edit prompt.
public struct Ideogram46Reference {
    /// `(gridH * gridW, 512)` float32 reference tokens (4 x 4 latent patches of 32 channels).
    public let tokens: MLXArray
    public let grid: (h: Int, w: Int)
    /// The image as given (RGB, before snapping), kept for snapback and the output size.
    public let original: RGBImageU8
}

/// Reference-image path: size snapping, VAE encode, latent normalization and 4 x 4 grouping.
// ref: pipeline_ideogram4_6.py:536-593 (`_encode_reference_image`, `_encode_reference_images`)
public enum Ideogram46ReferenceImages {
    /// Loads a PNG as RGB. `Image.convert("RGB")` drops the alpha plane without compositing; `readPNGImage` returns non-premultiplied RGB.
    // ref: pipeline_ideogram4_6.py:538 (`image.convert("RGB")`)
    public static func load(from url: URL) throws -> RGBImageU8 {
        let src = try readPNGImage(from: url)
        return RGBImageU8(width: src.width, height: src.height, rgb: src.rgb)
    }

    /// Pixel size of a PNG from its header (no decode), for request validation.
    public static func pixelSize(of url: URL) throws -> (width: Int, height: Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int, w > 0, h > 0
        else {
            throw UpscaleError.imageReadFailed("could not read the size of the image at \(url.path)")
        }
        return (w, h)
    }

    /// `image.resize(target_size, Image.Resampling.BICUBIC)` (Pillow: per-channel separable, 8-bit intermediate).
    // ref: pipeline_ideogram4_6.py:547
    public static func resizeBicubic(_ image: RGBImageU8, width: Int, height: Int) -> RGBImageU8 {
        if image.width == width && image.height == height { return image }
        let n = image.width * image.height
        var planes: [[UInt8]] = []
        for c in 0 ..< 3 {
            var plane = [UInt8](repeating: 0, count: n)
            for i in 0 ..< n { plane[i] = image.rgb[i * 3 + c] }
            planes.append(
                bicubicResizePlane(plane, srcWidth: image.width, srcHeight: image.height, dstWidth: width, dstHeight: height)
            )
        }
        var out = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0 ..< width * height {
            out[i * 3] = planes[0][i]
            out[i * 3 + 1] = planes[1][i]
            out[i * 3 + 2] = planes[2][i]
        }
        return RGBImageU8(width: width, height: height, rgb: out)
    }

    /// `(32, H, W)` latent mean to normalized reference tokens `(gh * gw, 512)`.
    ///
    /// The latent statistics are per `(patch 2, patch 2, 32)` slot, tiled over the latent grid: `(z - shift) / scale`; then 4 x 4
    /// latent patches become one token, ordered `(patch row, patch col, channel)` fastest-last.
    // ref: pipeline_ideogram4_6.py:559-576
    public static func normalizeAndGroup(_ z: MLXArray, limits: Ideogram46Limits = .default) -> (tokens: MLXArray, grid: (h: Int, w: Int)) {
        let ae = 32
        let p = limits.patchSize
        let rp = limits.referencePatchSize
        let lh = z.dim(z.ndim - 2)
        let lw = z.dim(z.ndim - 1)
        precondition(lh % rp == 0 && lw % rp == 0 && lh % p == 0 && lw % p == 0, "latent \(lh)x\(lw) is not a multiple of the reference patch")
        // shift.view(p, p, ae).permute(2, 0, 1)  -> (ae, p, p)
        let shift = MLXArray(IdeogramLatentNorm.shift).reshaped(p, p, ae).transposed(2, 0, 1).reshaped(ae, 1, p, 1, p)
        let scale = MLXArray(IdeogramLatentNorm.scale).reshaped(p, p, ae).transposed(2, 0, 1).reshaped(ae, 1, p, 1, p)
        var x = z.reshaped(ae, lh / p, p, lw / p, p).asType(.float32)
        x = ((x - shift) / scale).reshaped(ae, lh, lw)
        let gh = lh / rp
        let gw = lw / rp
        // view(1, ae, gh, rp, gw, rp).permute(0, 2, 4, 3, 5, 1).reshape(gh * gw, ae * rp * rp)
        let tokens = x.reshaped(ae, gh, rp, gw, rp).transposed(1, 3, 2, 4, 0).reshaped(gh * gw, ae * rp * rp)
        return (tokens, (gh, gw))
    }

    /// Encodes one reference: snap to the 32-pixel grid (bicubic resize when needed), `x = pixels / 127.5 - 1`, VAE encoder in the VAE's compute dtype (bfloat16 in production),
    /// first 32 channels (mean) as float32, then `normalizeAndGroup`.
    // ref: pipeline_ideogram4_6.py:536-577
    public static func encode(_ image: RGBImageU8, vae: Flux2VAE, limits: Ideogram46Limits = .default) -> Ideogram46Reference {
        let target = Ideogram46Sizes.snapReferenceSize(width: image.width, height: image.height, limits: limits)
        var work = image
        if target.width != image.width || target.height != image.height {
            fputs(
                "Warning: reference image (\(image.width), \(image.height)) resized to (\(target.width), \(target.height)): sides must be multiples of "
                    + "\(limits.referencePixelsPerToken) and cover at most max_reference_pixels=\(limits.maxReferencePixels)\n",
                stderr
            )
            work = resizeBicubic(image, width: target.width, height: target.height)
        }
        var floats = [Float](repeating: 0, count: work.width * work.height * 3)
        for i in 0 ..< floats.count {
            floats[i] = Float(work.rgb[i]) / 127.5 - 1.0  // ref: :555 (`x / 127.5 - 1.0`)
        }
        let x = MLXArray(floats, [1, work.height, work.width, 3]).transposed(0, 3, 1, 2).asType(vae.computeDType)
        let moments = vae.encode(x)  // (1, 32, h/8, w/8): the mean half of the moments
        let z = moments[0].asType(.float32)
        let (tokens, grid) = normalizeAndGroup(z, limits: limits)
        eval(tokens)
        return Ideogram46Reference(tokens: tokens, grid: grid, original: image)
    }
}
