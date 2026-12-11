import Foundation
import MLX
import MLXNN

/// Registry of the stateful (frame-cache) modules of one VAE, reset together before every encode / decode.
final class WanVAEStates {
    private var resets: [() -> Void] = []
    func register(_ f: @escaping () -> Void) { resets.append(f) }
    func reset() { resets.forEach { $0() } }
}

/// `CausalConv3d` (`vae2_1.py:17`) evaluated per time tap and folded into ONE 2D convolution: the `kt` time taps of the input frames
/// `[t, t+1, t+2]` are concatenated along the channel axis and convolved with the taps' 2D kernels concatenated along the input-channel axis
/// (`MLX.conv3d` is never used: Wan's decoder is a 3D convolution like the Kandinsky decoder that hung the GPU in QU, and LTX's decoder avoids it the same way).
/// The official frame cache (`CACHE_T = 2`: the last two INPUT frames of the previous chunk, zeros before the first) is `hist`.
final class WanCausalConv {
    let kernel: MLXArray        // (O, kh, kw, kt * I) in the compute dtype
    let bias: MLXArray?
    let kt: Int, pad: Int, strideT: Int
    let causalPad: Bool
    let dtype: DType
    private var hist: MLXArray?  // (kt - 1, H, W, C)

    init(_ s: LTXWeights, _ name: String, dtype: DType, states: WanVAEStates, strideT: Int = 1, causalPad: Bool = true) throws {
        let w = try s["\(name).weight"]                  // (O, I, kt, kh, kw) or (O, I, kh, kw)
        self.dtype = dtype
        self.strideT = strideT
        self.causalPad = causalPad
        let w5 = w.ndim == 5 ? w : w.expandedDimensions(axis: 2)
        kt = w5.dim(2)
        pad = w5.dim(3) / 2                               // 3x3 -> 1, 1x1 -> 0
        // taps along the input-channel axis: (O, kh, kw, kt * I) with tap-major channel blocks
        kernel = concatenated((0..<kt).map { w5[0..., 0..., $0, 0..., 0...].transposed(0, 2, 3, 1) }, axis: -1).asType(dtype)
        bias = s.optional("\(name).bias").map { $0.asType(dtype) }
        states.register { [weak self] in self?.hist = nil }
    }

    /// `x`: `(T, H, W, C)` frames of one chunk. `useHistory = false` is the official `Resample` quirks (see `WanResample`).
    func callAsFunction(_ x: MLXArray, cached: Bool = true) -> MLXArray {
        var xin = x
        if kt > 1 {
            if causalPad {
                let h = hist ?? MLXArray.zeros([kt - 1, x.dim(1), x.dim(2), x.dim(3)], dtype: x.dtype)
                xin = concatenated([h, x], axis: 0)
                if cached { hist = xin[(xin.dim(0) - (kt - 1))...] }
            }
            let n = (xin.dim(0) - kt) / strideT + 1
            let taps = (0..<kt).map { dt in xin[dt..<(dt + (n - 1) * strideT + 1)] }
            xin = concatenated(strideT == 1 ? taps : taps.map { $0[.stride(by: strideT)] }, axis: -1)
        }
        let y = conv2d(xin, kernel, stride: 1, padding: IntOrPair(pad))
        return bias.map { y + $0 } ?? y
    }
}

/// 2D convolution layers of the VAE (`resample.1`, attention `to_qkv` / `proj`): weight `(O, I, kh, kw)`.
struct WanConv2D {
    let w: MLXArray, b: MLXArray?
    let pad: Int, stride: Int
    init(_ s: LTXWeights, _ name: String, dtype: DType, stride: Int = 1, padded: Bool = true) throws {
        let raw = try s["\(name).weight"]
        w = raw.transposed(0, 2, 3, 1).asType(dtype)
        b = s.optional("\(name).bias").map { $0.asType(dtype) }
        pad = padded ? raw.dim(2) / 2 : 0
        self.stride = stride
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv2d(x, w, stride: IntOrPair(stride), padding: IntOrPair(pad))
        return b.map { y + $0 } ?? y
    }
}

enum WanVAEOps {
    /// `RMS_norm`: `F.normalize(x, dim=channels) * sqrt(C) * gamma` on channels-last `x`.
    static func rms(_ x: MLXArray, gamma: MLXArray) -> MLXArray {
        let c = x.dim(-1)
        let xf = x.asType(.float32)
        let n = sqrt((xf * xf).sum(axis: -1, keepDims: true))
        let y = xf / maximum(n, MLXArray(Float(1e-12))) * Float(c).squareRoot() * gamma.asType(.float32)
        return y.asType(x.dtype)
    }

    /// `nn.Upsample(scale_factor=2, mode="nearest-exact")` on `(T, H, W, C)`: an exact 2x pixel repeat.
    static func nearest2x(_ x: MLXArray) -> MLXArray {
        let (t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return broadcast(x.reshaped(t, h, 1, w, 1, c), to: [t, h, 2, w, 2, c]).reshaped(t, h * 2, w * 2, c)
    }

    /// `rearrange(x, 'b c f (h q) (w r) -> b (c r q) f h w')` on `(T, H, W, C)` -> `(T, H/2, W/2, 4C)` (channel order c, r, q).
    static func patchify(_ x: MLXArray) -> MLXArray {
        let (t, h, w, c) = (x.dim(0), x.dim(1) / 2, x.dim(2) / 2, x.dim(3))
        return x.reshaped(t, h, 2, w, 2, c).transposed(0, 1, 3, 5, 4, 2).reshaped(t, h, w, c * 4)
    }

    /// inverse of `patchify`: `'b (c r q) f h w -> b c f (h q) (w r)'`.
    static func unpatchify(_ x: MLXArray) -> MLXArray {
        let (t, h, w, c4) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return x.reshaped(t, h, w, c4 / 4, 2, 2).transposed(0, 1, 5, 2, 4, 3).reshaped(t, h * 2, w * 2, c4 / 4)
    }
}

/// `ResidualBlock`: `rms -> silu -> conv -> rms -> silu -> conv` (+ 1x1x1 shortcut when the width changes).
final class WanVResBlock {
    let g1: MLXArray, g2: MLXArray
    let c1: WanCausalConv, c2: WanCausalConv
    let shortcut: WanCausalConv?
    init(_ s: LTXWeights, _ p: String, dtype: DType, states: WanVAEStates) throws {
        g1 = try s["\(p).residual.0.gamma"].reshaped(-1); g2 = try s["\(p).residual.3.gamma"].reshaped(-1)
        c1 = try WanCausalConv(s, "\(p).residual.2", dtype: dtype, states: states)
        c2 = try WanCausalConv(s, "\(p).residual.6", dtype: dtype, states: states)
        shortcut = s.has("\(p).shortcut.weight") ? try WanCausalConv(s, "\(p).shortcut", dtype: dtype, states: states) : nil
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = shortcut.map { $0(x) } ?? x
        var y = c1(silu(WanVAEOps.rms(x, gamma: g1)))
        y = c2(silu(WanVAEOps.rms(y, gamma: g2)))
        return y + h
    }
}

/// `AttentionBlock`: per frame, single head over the `H*W` tokens with the full channel width as head dimension (scale `1/sqrt(C)`).
final class WanVAttention {
    let gamma: MLXArray
    let qkv: WanConv2D, proj: WanConv2D
    init(_ s: LTXWeights, _ p: String, dtype: DType) throws {
        gamma = try s["\(p).norm.gamma"].reshaped(-1)
        qkv = try WanConv2D(s, "\(p).to_qkv", dtype: dtype)
        proj = try WanConv2D(s, "\(p).proj", dtype: dtype)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let a = qkv(WanVAEOps.rms(x, gamma: gamma)).reshaped(t, h * w, 3 * c)
        let q = a[0..., 0..., 0..<c], k = a[0..., 0..., c..<(2 * c)], v = a[0..., 0..., (2 * c)...]
        let s = matmul(q.asType(.float32) * (1 / Float(c).squareRoot()), k.asType(.float32).transposed(0, 2, 1))
        let o = matmul(softmax(s, axis: -1), v.asType(.float32)).asType(x.dtype)
        return proj(o.reshaped(t, h, w, c)) + x
    }
}

/// `Resample` with the official cache quirks (see `vae2_1.py:101`).
final class WanVResample {
    enum Mode { case up2d, up3d, down2d, down3d }
    let mode: Mode
    let conv: WanConv2D
    let timeConv: WanCausalConv?
    private var seen = false
    private var firstFrame: MLXArray?     // downsample3d: the first chunk's frame, kept for the next chunk's time convolution

    init(_ s: LTXWeights, _ p: String, mode: Mode, dtype: DType, states: WanVAEStates) throws {
        self.mode = mode
        switch mode {
        case .up2d, .up3d: conv = try WanConv2D(s, "\(p).resample.1", dtype: dtype)
        case .down2d, .down3d: conv = try WanConv2D(s, "\(p).resample.1", dtype: dtype, stride: 2, padded: false)
        }
        timeConv = (mode == .up3d || mode == .down3d)
            ? try WanCausalConv(s, "\(p).time_conv", dtype: dtype, states: states, strideT: mode == .down3d ? 2 : 1, causalPad: mode != .down3d) : nil
        states.register { [weak self] in self?.seen = false; self?.firstFrame = nil }
    }

    func callAsFunction(_ x0: MLXArray) -> MLXArray {
        var x = x0
        if mode == .up3d {
            if !seen { seen = true }           // 'Rep': the first chunk passes through, its frame is not cached
            else {
                let (t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
                let y = timeConv!(x)           // (T, H, W, 2C): channel halves are the two time slots
                x = y.reshaped(t, h, w, 2, c).transposed(0, 3, 1, 2, 4).reshaped(t * 2, h, w, c)
            }
        }
        switch mode {
        case .up2d, .up3d: x = conv(WanVAEOps.nearest2x(x))
        case .down2d, .down3d:
            x = conv(padded(x, widths: [IntOrPair(0), IntOrPair((0, 1)), IntOrPair((0, 1)), IntOrPair(0)]))   // ZeroPad2d((0, 1, 0, 1))
        }
        if mode == .down3d {
            if firstFrame == nil {
                firstFrame = x[(x.dim(0) - 1)...]  // the official cache holds the whole first chunk (1 frame)
            } else {
                let last = x[(x.dim(0) - 1)...]
                x = timeConv!(concatenated([firstFrame!, x], axis: 0))   // kt 3, stride 2, no padding, no history
                firstFrame = last
            }
        }
        return x
    }
}
