import CoreGraphics
import Foundation
import ImageIO
import MLX

/// A conditioning still: oriented, sRGB, three-channel 8-bit pixels (`decode_image` of the reference).
public struct StillImage {
    public let pixels: [UInt8]  // (H, W, 3)
    public let height: Int, width: Int

    public init(pixels: [UInt8], height: Int, width: Int) {
        precondition(pixels.count == height * width * 3)
        self.pixels = pixels; self.height = height; self.width = width
    }

    /// PNG/JPEG/anything ImageIO reads. EXIF orientation is applied, the colour space is converted to sRGB, alpha is
    /// dropped (PIL `convert("RGB")` keeps the straight colour values).
    public static func load(url: URL) throws -> StillImage {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), CGImageSourceGetCount(src) > 0 else {
            throw LTXError.message("Cannot decode image file '\(url.path)'.")
        }
        var maxSide = 16384
        if let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
           let w = props[kCGImagePropertyPixelWidth] as? Int, let h = props[kCGImagePropertyPixelHeight] as? Int {
            maxSide = max(w, h)
        }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxSide, kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
            throw LTXError.message("Cannot decode image file '\(url.path)'.")
        }
        let (w, h) = (cg.width, cg.height)
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ok = rgba.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
            else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { throw LTXError.message("Cannot decode image file '\(url.path)'.") }
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0 ..< w * h {
            let a = Int(rgba[i * 4 + 3])
            for c in 0 ..< 3 {
                let v = Int(rgba[i * 4 + c])
                rgb[i * 3 + c] = a == 255 || a == 0 ? UInt8(v) : UInt8(min(255, (v * 255 + a / 2) / a))
            }
        }
        return StillImage(pixels: rgb, height: h, width: w)
    }

    /// `resize_and_center_crop` + `normalize_images`: bilinear (torch `interpolate`, align_corners=False, no
    /// antialias) so the short side covers the target, centre crop, `x / 127.5 - 1`. Returns (1, 3, 1, H, W) float32.
    public func tensor(height th: Int, width tw: Int) -> MLXArray {
        let scale = max(Float(th) / Float(height), Float(tw) / Float(width))
        let newH = Int((Float(height) * scale).rounded(.up)), newW = Int((Float(width) * scale).rounded(.up))
        // torch computes the source index of every output row/column in fp32 with scale = in / out
        func axis(_ inSize: Int, _ outSize: Int) -> [(Int, Int, Float)] {
            let s = Float(inSize) / Float(outSize)
            return (0 ..< outSize).map { d in
                let src = max(s * (Float(d) + 0.5) - 0.5, 0)
                let i0 = min(Int(src), inSize - 1)
                let i1 = min(i0 + 1, inSize - 1)
                return (i0, i1, src - Float(i0))
            }
        }
        let rows = axis(height, newH), cols = axis(width, newW)
        let top = (newH - th) / 2, left = (newW - tw) / 2
        var out = [Float](repeating: 0, count: 3 * th * tw)  // (C, H, W)
        pixels.withUnsafeBufferPointer { px in
            out.withUnsafeMutableBufferPointer { o in
                let op = o.baseAddress!
                DispatchQueue.concurrentPerform(iterations: th) { y in
                    let (r0, r1, ry) = rows[y + top]
                    for x in 0 ..< tw {
                        let (c0, c1, cx) = cols[x + left]
                        for c in 0 ..< 3 {
                            let p00 = Float(px[(r0 * width + c0) * 3 + c]), p01 = Float(px[(r0 * width + c1) * 3 + c])
                            let p10 = Float(px[(r1 * width + c0) * 3 + c]), p11 = Float(px[(r1 * width + c1) * 3 + c])
                            let t = p00 * (1 - cx) + p01 * cx
                            let b = p10 * (1 - cx) + p11 * cx
                            op[(c * th + y) * tw + x] = (t * (1 - ry) + b * ry) / 127.5 - 1.0
                        }
                    }
                }
            }
        }
        return MLXArray(out, [1, 3, 1, th, tw])
    }
}

/// One still bound to the clip: `replace` pins the latent frame that starts at `frameIdx` (0 or 1 + 8k), otherwise the
/// still is a keyframe guide appended as extra tokens (`VideoConditionByKeyframeIndex`).
public struct ImageBinding {
    public var url: URL
    public var frameIdx: Int
    public var strength: Float = 1
    public var replace: Bool { frameIdx == 0 }
    public init(url: URL, frameIdx: Int, strength: Float = 1) { self.url = url; self.frameIdx = frameIdx; self.strength = strength }
}

/// An encoded still at one spatial resolution: latent (1, 128, 1, h, w).
public struct EncodedImage {
    public var latent: MLXArray
    public var frameIdx: Int
    public var strength: Float
    public init(latent: MLXArray, frameIdx: Int, strength: Float = 1) { self.latent = latent; self.frameIdx = frameIdx; self.strength = strength }
}

/// A video latent state with conditioning applied (patchified (1, N, 128)): N = base tokens + appended keyframe tokens.
public struct ConditionedVideo {
    public var state: LatentState
    /// Token positions (t seconds, h, w pixels) of ALL tokens, appended keyframes included.
    public var mids: [[Float]]
    public var baseTokens: Int
    /// Distinct mask values (ascending) and each token's index into them — the compact timestep table.
    public var maskValues: [Float]
    public var maskIndices: MLXArray?
    public var cacheKey: String

    /// `modality_from_latent_state`: timesteps = sigma * mask over the compact table.
    public func timesteps(sigma: Float) -> TokenTimesteps {
        TokenTimesteps(values: MLXArray(maskValues.map { $0 * sigma }), indices: maskIndices)
    }
}

public enum ImageConditioning {
    /// Latent frame a replacement lands on: 0 for pixel frame 0, else `1 + (frame - 1) / 8`.
    static func latentIndex(frame: Int) -> Int { frame == 0 ? 0 : 1 + (frame - 1) / 8 }

    /// Positions of one keyframe latent (1 latent frame, h x w) placed at pixel frame `frameIdx`
    /// (`VideoConditionByKeyframeIndex.apply_to`, `num_pixel_frames == 1`): time [fi, fi + 1) / fps, mid of the bounds.
    static func keyframeMids(frameIdx: Int, height: Int, width: Int, fps: Float) -> [[Float]] {
        let n = height * width
        var t = [Float](repeating: 0, count: n), h = t, w = t
        let ts = Float(frameIdx) / fps, te = Float(frameIdx + 1) / fps
        let tm = (ts + te) / 2.0
        var i = 0
        for hi in 0 ..< height {
            let hm = (Float(hi * 32) + Float((hi + 1) * 32)) / 2.0
            for wi in 0 ..< width {
                let wm = (Float(wi * 32) + Float((wi + 1) * 32)) / 2.0
                t[i] = tm; h[i] = hm; w[i] = wm
                i += 1
            }
        }
        return [t, h, w]
    }

    /// `create_initial_state` + the conditioning items + the noiser, for a grid of `grid` latent frames/rows/columns.
    /// `initial`: patchified (1, N0, 128) latent to start from (stage 2: the upsampled stage-1 result) or nil (zeros).
    /// `noise` draws a tensor of the full state shape (appended keyframe tokens included).
    public static func build(
        grid: (f: Int, h: Int, w: Int), fps: Float, images: [EncodedImage], initial: MLXArray?, dtype: DType,
        noiseScale: Float, noise: (_ shape: [Int]) -> MLXArray) -> ConditionedVideo {
        let n0 = grid.f * grid.h * grid.w
        let tpf = grid.h * grid.w
        var latent = initial?.asType(dtype) ?? MLXArray.zeros([1, n0, 128], dtype: dtype)
        var clean = latent
        var mask = [Float](repeating: 1, count: n0)
        var mids = LTXRoPE.videoMids(frames: grid.f, height: grid.h, width: grid.w, fps: fps)
        var appended: [MLXArray] = []
        var keys: [String] = []
        for img in images {
            let tokens = LTXLatents.patchifyVideo(img.latent).asType(dtype)  // (1, tpf, 128)
            if img.frameIdx == 0 {  // `ImageConditioningInput.at`: frame 0 replaces, every later frame guides
                let li = latentIndex(frame: img.frameIdx)
                let start = li * tpf
                clean = concatenated([clean[0..., 0 ..< start], tokens, clean[0..., (start + tpf)...]], axis: 1)
                for i in start ..< start + tpf { mask[i] = 1 - img.strength }
                keys.append("r\(img.frameIdx)")
            } else {
                appended.append(tokens)
                let km = keyframeMids(frameIdx: img.frameIdx, height: grid.h, width: grid.w, fps: fps)
                for d in 0 ..< 3 { mids[d].append(contentsOf: km[d]) }
                mask.append(contentsOf: [Float](repeating: 1 - img.strength, count: tpf))
                keys.append("g\(img.frameIdx)")
            }
        }
        if !appended.isEmpty {
            let extra = concatenated(appended, axis: 1)
            latent = concatenated([latent, MLXArray.zeros(extra.shape, dtype: dtype)], axis: 1)
            clean = concatenated([clean, extra], axis: 1)
        }
        let maskArr = MLXArray(mask).reshaped(1, -1, 1)
        let state = LTXSampler.addNoise(
            LatentState(latent: latent, denoiseMask: maskArr, clean: clean), noise: noise(latent.shape), scale: noiseScale)
        let values = Array(Set(mask)).sorted()
        var indices: MLXArray?
        if values.count > 1 { indices = MLXArray(mask.map { m in Int32(values.firstIndex(of: m)!) }) }
        return ConditionedVideo(
            state: state, mids: mids, baseTokens: n0, maskValues: values, maskIndices: indices,
            cacheKey: "v-\(grid.f)x\(grid.h)x\(grid.w)" + keys.map { "-" + $0 }.joined())
    }
}
