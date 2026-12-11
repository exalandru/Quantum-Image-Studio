import Foundation
import MLX

/// Wan's 3-axis rotary embedding (`model.py:28 rope_params`, `:39 rope_apply`): per token (f, h, w) the head dimension holds
/// `c - 2*(c//3)` frame frequencies, then `c//3` height and `c//3` width frequencies (c = head_dim / 2), each axis with its own base
/// (`1 / 10000^(2j / dim_axis)`). Official evaluation is complex128; the tables here are built in Double on the host and rounded to Float32 once.
public enum WanRoPE {
    /// `(cos, sin)`, each `(F*H*W, headDim/2)` float32, token order f-major then h then w.
    public static func tables(grid: (f: Int, h: Int, w: Int), headDim d: Int, theta: Double = 10_000) -> (cos: MLXArray, sin: MLXArray) {
        let c = d / 2
        let nF = c - 2 * (c / 3), nH = c / 3, nW = c / 3
        // axis dims as in the official `rope_params(1024, dim)`: d - 4*(d//6), 2*(d//6), 2*(d//6)
        let dimF = d - 4 * (d / 6), dimH = 2 * (d / 6), dimW = 2 * (d / 6)
        func inv(_ dimAxis: Int, _ n: Int) -> [Double] { (0..<n).map { 1.0 / pow(theta, Double(2 * $0) / Double(dimAxis)) } }
        let iF = inv(dimF, nF), iH = inv(dimH, nH), iW = inv(dimW, nW)
        let seq = grid.f * grid.h * grid.w
        var cosv = [Float](repeating: 0, count: seq * c), sinv = [Float](repeating: 0, count: seq * c)
        var t = 0
        for f in 0..<grid.f {
            for h in 0..<grid.h {
                for w in 0..<grid.w {
                    let base = t * c
                    for j in 0..<nF { let a = Double(f) * iF[j]; cosv[base + j] = Float(cos(a)); sinv[base + j] = Float(sin(a)) }
                    for j in 0..<nH { let a = Double(h) * iH[j]; cosv[base + nF + j] = Float(cos(a)); sinv[base + nF + j] = Float(sin(a)) }
                    for j in 0..<nW { let a = Double(w) * iW[j]; cosv[base + nF + nH + j] = Float(cos(a)); sinv[base + nF + nH + j] = Float(sin(a)) }
                    t += 1
                }
            }
        }
        return (MLXArray(cosv, [seq, c]), MLXArray(sinv, [seq, c]))
    }

    /// `x`: `(1, S, heads, headDim)`; rotates adjacent pairs (x[2j], x[2j+1]) as complex numbers. Returns float32.
    public static func apply(_ x: MLXArray, cos c0: MLXArray, sin s0: MLXArray, dtype: DType = .float32) -> MLXArray {
        let c = c0.asType(dtype), s = s0.asType(dtype)
        let S = x.dim(1), n = x.dim(2), half = x.dim(3) / 2
        let xr = x.asType(dtype).reshaped(1, S, n, half, 2)
        let x0 = xr[0..., 0..., 0..., 0..., 0], x1 = xr[0..., 0..., 0..., 0..., 1]
        let cc = c.reshaped(1, S, 1, half), ss = s.reshaped(1, S, 1, half)
        let o0 = x0 * cc - x1 * ss, o1 = x0 * ss + x1 * cc
        return stacked([o0, o1], axis: -1).reshaped(1, S, n, half * 2)
    }

    /// Sinusoidal embedding of the official model (`model.py:14`): float64 on the host, `[cos | sin]`, returned as float32 `(1, dim)`.
    public static func sinusoid(_ t: Float, dim: Int = 256) -> MLXArray {
        let half = dim / 2
        let pos = Double(t)
        var v = [Float](repeating: 0, count: dim)
        for j in 0..<half {
            let a = pos * pow(10_000.0, -Double(j) / Double(half))
            v[j] = Float(cos(a)); v[half + j] = Float(sin(a))
        }
        return MLXArray(v, [1, dim])
    }
}
