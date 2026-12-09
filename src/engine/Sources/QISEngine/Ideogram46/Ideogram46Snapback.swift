import Foundation

/// Snapback: restores the pixels an edit did not change from the first reference image (plan I-D5; default on in the reference when the
/// output has the size of the prompt's first reference). CPU only, no OpenCV: the OpenCV calls of the reference are ported by hand
/// (Gaussian blur, 5 x 5 chamfer distance transform, elliptical dilate, float RGB <-> Lab).
// ref: snapback.py:15-83 (`diff_snapback`; defaults `CHANGE_THRESHOLD = 15.0`, `BLUR = 8.0`, `FEATHER = 60.0`, `shade_match=True`,
// no mask, `change_reference=None`)
public enum Ideogram46Snapback {
    public static let changeThreshold: Float = 15.0  // ref: snapback.py:10
    public static let blur: Double = 8.0  // ref: snapback.py:11
    public static let feather: Double = 60.0  // ref: snapback.py:12

    /// Applies snapback of `reference` onto `output` (same size).
    public static func apply(output: RGBImageU8, reference: RGBImageU8) -> RGBImageU8 {
        precondition(output.width == reference.width && output.height == reference.height, "snapback needs equal sizes")
        let w = output.width
        let h = output.height
        let n = w * h
        var out = output.rgb.map { Float($0) }
        let ref = reference.rgb.map { Float($0) }

        // d = np.abs(out - cref).mean(-1)   ref: snapback.py:38
        var d = [Float](repeating: 0, count: n)
        for i in 0 ..< n {
            let s = abs(out[i * 3] - ref[i * 3]) + abs(out[i * 3 + 1] - ref[i * 3 + 1]) + abs(out[i * 3 + 2] - ref[i * 3 + 2])
            d[i] = s / 3
        }
        // cv2.GaussianBlur(d, (0, 0), blur)   ref: snapback.py:39-40
        d = gaussianBlur(d, width: w, height: h, sigma: blur)
        // core = d >= change_thr   ref: snapback.py:41
        var core = [UInt8](repeating: 0, count: n)
        var anyCore = false
        for i in 0 ..< n where d[i] >= changeThreshold {
            core[i] = 1
            anyCore = true
        }

        // dist = cv2.distanceTransform(1 - core, DIST_L2, 5); a = smoothstep(clip(1 - dist / feather))   ref: snapback.py:49-52
        var a = [Float](repeating: 0, count: n)
        let dist = distanceTransformL2Mask5(zeroWhere: core, width: w, height: h)
        let featherF = Float(feather)
        for i in 0 ..< n {
            let t = min(max(1.0 - dist[i] / featherF, 0.0), 1.0)
            a[i] = t * t * (3 - 2 * t)
        }

        // shade match   ref: snapback.py:56-68
        if anyCore {
            let radius = max(Int(feather.rounded(.toNearestOrEven)), 1)
            let ring = ringMask(core: core, width: w, height: h, radius: radius)
            let ringCount = ring.reduce(0) { $0 + ($1 ? 1 : 0) }
            if ringCount > 50 {
                var loLab = toLab(out.map { UInt8(clamping: Int($0)) })  // `out.astype(np.uint8)`
                let lrLab = toLab(ref.map { UInt8(clamping: Int($0)) })
                for c in 0 ..< 3 {
                    var sumRef = 0.0
                    var sumLo = 0.0
                    for i in 0 ..< n where ring[i] {
                        sumRef += Double(lrLab[i * 3 + c])
                        sumLo += Double(loLab[i * 3 + c])
                    }
                    let shift = Float(sumRef / Double(ringCount) - sumLo / Double(ringCount))
                    for i in 0 ..< n { loLab[i * 3 + c] += shift }
                }
                out = fromLab(loLab).map { Float($0) }
            }
        }

        // res = ref * (1 - a) + out * a; clip; astype(uint8)   ref: snapback.py:70-72
        var res = [UInt8](repeating: 0, count: n * 3)
        for i in 0 ..< n {
            let ai = a[i]
            for c in 0 ..< 3 {
                let v = ref[i * 3 + c] * (1 - ai) + out[i * 3 + c] * ai
                res[i * 3 + c] = UInt8(max(0, min(255, v)))  // astype(uint8) truncates
            }
        }
        return RGBImageU8(width: w, height: h, rgb: res)
    }

    // MARK: - OpenCV equivalents

    /// `cv2.GaussianBlur(src, (0, 0), sigma)` on float32: kernel size `round(sigma * 4 * 2 + 1) | 1` (depth > 8 bit), normalized
    /// Gaussian, separable, BORDER_REFLECT_101.
    static func gaussianBlur(_ src: [Float], width w: Int, height h: Int, sigma: Double) -> [Float] {
        var ksize = Int((sigma * 4 * 2 + 1).rounded(.toNearestOrAwayFromZero)) | 1
        if ksize < 1 { ksize = 1 }
        let r = ksize / 2
        var kernel = [Double](repeating: 0, count: ksize)
        var sum = 0.0
        for i in 0 ..< ksize {
            let x = Double(i - r)
            kernel[i] = exp(-(x * x) / (2 * sigma * sigma))
            sum += kernel[i]
        }
        let k = kernel.map { Float($0 / sum) }
        @inline(__always) func reflect(_ p: Int, _ len: Int) -> Int {
            if len == 1 { return 0 }
            var q = p
            while q < 0 || q >= len {
                if q < 0 { q = -q }
                if q >= len { q = 2 * (len - 1) - q }
            }
            return q
        }
        var tmp = [Float](repeating: 0, count: w * h)
        for y in 0 ..< h {
            let row = y * w
            for x in 0 ..< w {
                var acc: Float = 0
                for j in 0 ..< ksize {
                    acc += src[row + reflect(x + j - r, w)] * k[j]
                }
                tmp[row + x] = acc
            }
        }
        var dst = [Float](repeating: 0, count: w * h)
        for y in 0 ..< h {
            for x in 0 ..< w {
                var acc: Float = 0
                for j in 0 ..< ksize {
                    acc += tmp[reflect(y + j - r, h) * w + x] * k[j]
                }
                dst[y * w + x] = acc
            }
        }
        return dst
    }

    /// `cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)`: distance of every unchanged pixel to the nearest core pixel with OpenCV's
    /// two-pass 5 x 5 chamfer mask (a = 1, b = 1.4, c = 2.1969).
    static func distanceTransformL2Mask5(zeroWhere core: [UInt8], width w: Int, height h: Int) -> [Float] {
        let a: Float = 1.0
        let b: Float = 1.4
        let c: Float = 2.1969
        let inf: Float = 1e6
        let pw = w + 4
        let ph = h + 4
        var t = [Float](repeating: inf, count: pw * ph)
        for y in 0 ..< h {
            for x in 0 ..< w {
                t[(y + 2) * pw + x + 2] = core[y * w + x] != 0 ? 0 : inf
            }
        }
        // forward pass
        for y in 2 ..< (h + 2) {
            for x in 2 ..< (w + 2) {
                let i = y * pw + x
                var v = t[i]
                v = min(v, t[i - 2 * pw - 1] + c)
                v = min(v, t[i - 2 * pw + 1] + c)
                v = min(v, t[i - pw - 2] + c)
                v = min(v, t[i - pw - 1] + b)
                v = min(v, t[i - pw] + a)
                v = min(v, t[i - pw + 1] + b)
                v = min(v, t[i - pw + 2] + c)
                v = min(v, t[i - 1] + a)
                t[i] = v
            }
        }
        // backward pass
        for y in stride(from: h + 1, through: 2, by: -1) {
            for x in stride(from: w + 1, through: 2, by: -1) {
                let i = y * pw + x
                var v = t[i]
                v = min(v, t[i + 2 * pw + 1] + c)
                v = min(v, t[i + 2 * pw - 1] + c)
                v = min(v, t[i + pw + 2] + c)
                v = min(v, t[i + pw + 1] + b)
                v = min(v, t[i + pw] + a)
                v = min(v, t[i + pw - 1] + b)
                v = min(v, t[i + pw - 2] + c)
                v = min(v, t[i + 1] + a)
                t[i] = v
            }
        }
        var out = [Float](repeating: 0, count: w * h)
        for y in 0 ..< h {
            for x in 0 ..< w { out[y * w + x] = t[(y + 2) * pw + x + 2] }
        }
        return out
    }

    /// `cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))) & ~core` with `ksz = 2 * radius + 1`.
    /// The ellipse is OpenCV's: row `dy` spans `dx = round(r * sqrt((r^2 - dy^2) / r^2))` columns either side.
    static func ringMask(core: [UInt8], width w: Int, height h: Int, radius r: Int) -> [Bool] {
        let n = w * h
        // half width per vertical offset
        var halfWidth = [Int](repeating: 0, count: 2 * r + 1)
        let invR2 = r > 0 ? 1.0 / Double(r * r) : 0.0
        for i in 0 ..< (2 * r + 1) {
            let dy = i - r
            halfWidth[i] = Int((Double(r) * (Double((r * r) - dy * dy) * invR2).squareRoot()).rounded(.toNearestOrAwayFromZero))
        }
        var dilated = [Bool](repeating: false, count: n)
        // Group the vertical offsets by half width; for one width, horizontally dilate once, then OR the shifted rows.
        var byWidth: [Int: [Int]] = [:]
        for i in 0 ..< (2 * r + 1) { byWidth[halfWidth[i], default: []].append(i - r) }
        var prefix = [Int32](repeating: 0, count: w + 1)
        var hd = [Bool](repeating: false, count: n)
        for (hw, dys) in byWidth {
            for y in 0 ..< h {
                let row = y * w
                prefix[0] = 0
                for x in 0 ..< w { prefix[x + 1] = prefix[x] + (core[row + x] != 0 ? 1 : 0) }
                for x in 0 ..< w {
                    let lo = max(0, x - hw)
                    let hi = min(w - 1, x + hw)
                    hd[row + x] = prefix[hi + 1] - prefix[lo] > 0
                }
            }
            for dy in dys {
                // dilated[y] |= hd[y + dy] (the structuring element is symmetric, so the sign does not matter)
                for y in 0 ..< h {
                    let sy = y + dy
                    if sy < 0 || sy >= h { continue }
                    let dst = y * w
                    let src = sy * w
                    for x in 0 ..< w where hd[src + x] { dilated[dst + x] = true }
                }
            }
        }
        var ring = [Bool](repeating: false, count: n)
        for i in 0 ..< n { ring[i] = dilated[i] && core[i] == 0 }
        return ring
    }

    // MARK: - Lab (cv2.cvtColor float32, sRGB D65)

    private static let whiteX: Float = 0.950456
    private static let whiteZ: Float = 1.088754

    private static func gammaDecode(_ v: Float) -> Float { v <= 0.04045 ? v / 12.92 : powf((v + 0.055) / 1.055, 2.4) }
    private static func gammaEncode(_ v: Float) -> Float { v <= 0.0031308 ? 12.92 * v : 1.055 * powf(v, 1.0 / 2.4) - 0.055 }

    /// `cv2.cvtColor(rgb_uint8.astype(float32) / 255, cv2.COLOR_RGB2LAB)`: L in [0, 100], a/b around 0.
    static func toLab(_ rgb: [UInt8]) -> [Float] {
        var out = [Float](repeating: 0, count: rgb.count)
        let eps: Float = 0.008856
        func f(_ t: Float) -> Float { t > eps ? cbrtf(t) : 7.787 * t + 16.0 / 116.0 }
        for i in 0 ..< rgb.count / 3 {
            let r = gammaDecode(Float(rgb[i * 3]) / 255)
            let g = gammaDecode(Float(rgb[i * 3 + 1]) / 255)
            let b = gammaDecode(Float(rgb[i * 3 + 2]) / 255)
            let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / whiteX
            let y = 0.212671 * r + 0.715160 * g + 0.072169 * b
            let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / whiteZ
            let fx = f(x), fy = f(y), fz = f(z)
            out[i * 3] = y > eps ? 116 * fy - 16 : 903.3 * y
            out[i * 3 + 1] = 500 * (fx - fy)
            out[i * 3 + 2] = 200 * (fy - fz)
        }
        return out
    }

    /// `cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)` then `(rgb.clip(0, 1) * 255).round().astype(uint8)`.
    static func fromLab(_ lab: [Float]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: lab.count)
        for i in 0 ..< lab.count / 3 {
            let l = lab[i * 3], a = lab[i * 3 + 1], b = lab[i * 3 + 2]
            let fy = (l + 16) / 116
            let fx = a / 500 + fy
            let fz = fy - b / 200
            func inv(_ t: Float) -> Float { t > 0.206893 ? t * t * t : (t - 16.0 / 116.0) / 7.787 }
            let y = l > 7.9996 ? fy * fy * fy : l / 903.3
            let x = inv(fx) * whiteX
            let z = inv(fz) * whiteZ
            var r = 3.240479 * x - 1.53715 * y - 0.498535 * z
            var g = -0.969256 * x + 1.875991 * y + 0.041556 * z
            var bl = 0.055648 * x - 0.204043 * y + 1.057311 * z
            r = min(max(r, 0), 1); g = min(max(g, 0), 1); bl = min(max(bl, 0), 1)
            let rgb = [gammaEncode(r), gammaEncode(g), gammaEncode(bl)]
            for c in 0 ..< 3 {
                let v = min(max(rgb[c], 0), 1) * 255
                out[i * 3 + c] = UInt8(v.rounded(.toNearestOrEven))
            }
        }
        return out
    }
}
