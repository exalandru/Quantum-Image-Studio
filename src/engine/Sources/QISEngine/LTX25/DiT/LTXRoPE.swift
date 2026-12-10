import Foundation
import MLX

/// LTX split-RoPE tables, built entirely on the host (positions, frequency grid, cos/sin) so that the result does
/// not depend on GPU transcendental rounding. Mirrors `ltx_core/model/transformer/rope.py` with
/// `frequencies_precision = float64` (`generate_freq_grid_np`) as shipped in the LTX-2.5 checkpoint config.
public enum LTXRoPE {
    /// `generate_freq_grid_np`: theta ** linspace(0, 1, dim / (2 * posDims)) * pi / 2, built in Double, rounded to Float.
    public static func freqGrid(theta: Double, posDims: Int, innerDim: Int) -> [Float] {
        let steps = innerDim / (2 * posDims)
        let step = steps > 1 ? 1.0 / Double(steps - 1) : 0.0
        return (0 ..< steps).map { i in
            let x = (i == steps - 1 && steps > 1) ? 1.0 : Double(i) * step
            return Float(Foundation.pow(theta, x) * Double.pi / 2.0)
        }
    }

    /// `mids[d][n]`: Float position of token n along axis d (already the middle of the start/end bounds, already / fps).
    /// Returns (cos, sin), each (1, heads, N, headDim / 2), in `dtype`.
    public static func tables(
        mids: [[Float]], maxPos: [Float], innerDim: Int, heads: Int, theta: Double = 10000.0, dtype: DType
    ) -> (cos: MLXArray, sin: MLXArray) {
        let nd = mids.count
        let n = mids[0].count
        let grid = freqGrid(theta: theta, posDims: nd, innerDim: innerDim)
        let nf = grid.count
        let expected = innerDim / 2
        let used = nf * nd
        let pad = expected - used
        precondition(pad >= 0 && expected % heads == 0)
        var cosv = [Float](repeating: 1, count: n * expected)
        var sinv = [Float](repeating: 0, count: n * expected)
        cosv.withUnsafeMutableBufferPointer { cp in
            sinv.withUnsafeMutableBufferPointer { sp in
                let cpp = cp.baseAddress!, spp = sp.baseAddress!
                DispatchQueue.concurrentPerform(iterations: n) { t in
                    var frac = [Float](repeating: 0, count: nd)
                    for d in 0 ..< nd { frac[d] = mids[d][t] / maxPos[d] }
                    let base = t * expected + pad
                    for f in 0 ..< nf {
                        for d in 0 ..< nd {
                            let a = grid[f] * (frac[d] * 2 - 1)
                            cpp[base + f * nd + d] = Foundation.cos(a)
                            spp[base + f * nd + d] = Foundation.sin(a)
                        }
                    }
                }
            }
        }
        let half = expected / heads
        var c = MLXArray(cosv, [1, n, heads, half]).transposed(0, 2, 1, 3)
        var s = MLXArray(sinv, [1, n, heads, half]).transposed(0, 2, 1, 3)
        if dtype != .float32 { c = c.asType(dtype); s = s.asType(dtype) }
        return (c, s)
    }

    /// Video token positions (f-major, then h, then w) of a latent grid: per-axis mids in pixel units, time in seconds.
    /// Causal fix on the time axis: `(x + 1 - 8).clamp(min 0)` on both bounds, then `/ fps`.
    public static func videoMids(frames: Int, height: Int, width: Int, fps: Float) -> [[Float]] {
        let n = frames * height * width
        var t = [Float](repeating: 0, count: n), h = t, w = t
        var i = 0
        for fi in 0 ..< frames {
            let ts = Float(max(fi * 8 + 1 - 8, 0)) / fps
            let te = Float(max((fi + 1) * 8 + 1 - 8, 0)) / fps
            let tm = (ts + te) / 2.0
            for hi in 0 ..< height {
                let hm = (Float(hi * 32) + Float((hi + 1) * 32)) / 2.0
                for wi in 0 ..< width {
                    let wm = (Float(wi * 32) + Float((wi + 1) * 32)) / 2.0
                    t[i] = tm; h[i] = hm; w[i] = wm
                    i += 1
                }
            }
        }
        return [t, h, w]
    }

    /// Audio token positions in seconds (causal): mel frame = latent * 4, `(frame + 1 - 4).clip(0) * 160 / 16000`.
    public static func audioMids(tokens: Int) -> [[Float]] {
        func sec(_ j: Int) -> Float { Float(max(j * 4 + 1 - 4, 0)) * 160 / 16000 }
        return [(0 ..< tokens).map { (sec($0) + sec($0 + 1)) / 2.0 }]
    }
}

/// `apply_split_rotary_emb`: x is (B, H, T, Dh); cos/sin are (1|B, H, T, Dh/2). The first half rotates against the
/// second half: `[x1 c - x2 s, x2 c + x1 s]`.
func applySplitRotary(_ x: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    let x1 = x[.ellipsis, 0 ..< half]
    let x2 = x[.ellipsis, half ..< 2 * half]
    if x.dtype == .float32 { return concatenated([x1 * c - x2 * s, x2 * c + x1 * s], axis: -1) }
    // Reference rounding order (torch): `x * cos` rounds to the input dtype, then `addcmul` (a + (+-sin) * b) is
    // evaluated in fp32 and rounded once.
    let a1 = (x1 * c).asType(.float32), a2 = (x2 * c).asType(.float32)
    let s32 = s.asType(.float32)
    let o1 = a1 - s32 * x2.asType(.float32), o2 = a2 + s32 * x1.asType(.float32)
    return concatenated([o1.asType(x.dtype), o2.asType(x.dtype)], axis: -1)
}
