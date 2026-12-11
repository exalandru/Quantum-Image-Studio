import Foundation
import MLX
import MLXNN

/// Conv weight converted from torch layout (O, I, k...) to MLX channels-last (O, k..., I).
struct ConvW {
    let w: MLXArray, b: MLXArray?
    init(_ s: LTXWeights, _ name: String) throws {
        let t = try s["\(name).weight"]
        w = t.ndim == 5 ? t.transposed(0, 2, 3, 4, 1) : t.transposed(0, 2, 3, 1)
        b = s.optional("\(name).bias")
    }
    func conv3d(_ x: MLXArray, padding: IntOrTriple = 1) -> MLXArray {
        let wd = w.dtype == x.dtype ? w : w.asType(x.dtype)
        let y = MLX.conv3d(x, wd, stride: 1, padding: padding)
        return b.map { y + $0.asType(x.dtype) } ?? y
    }
    func conv2d(_ x: MLXArray, padding: IntOrPair = 1) -> MLXArray {
        let wd = w.dtype == x.dtype ? w : w.asType(x.dtype)
        let y = MLX.conv2d(x, wd, stride: 1, padding: padding)
        return b.map { y + $0.asType(x.dtype) } ?? y
    }
}

enum VAEOps {
    /// `torch.nn.GroupNorm(groups, C)` on a channels-last tensor (..., C): fp32 statistics over (spatial, C/groups).
    static func groupNorm(_ x: MLXArray, groups: Int, weight: MLXArray, bias: MLXArray, eps: Float = 1e-5) -> MLXArray {
        let shape = x.shape
        let c = shape[shape.count - 1]
        let n = shape[0]
        let xf = x.asType(.float32).reshaped(n, -1, groups, c / groups)
        let m = mean(xf, axes: [1, 3], keepDims: true)
        let v = variance(xf, axes: [1, 3], keepDims: true)
        let y = ((xf - m) * rsqrt(v + eps)).reshaped(shape)
        return (y * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }

    /// `PixelNorm(dim=1)` (channel LTXRMS) on channels-last: x / sqrt(mean(x^2, C) + eps).
    static func pixelNorm(_ x: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        return (xf / sqrt(mean(xf * xf, axis: -1, keepDims: true) + eps)).asType(x.dtype)
    }

    /// `silu(pixelNorm(x))` for the video decoder as compiled (fused) kernels: the same ops in the same dtypes (fp32 statistics,
    /// bf16 result, silu in the input dtype), so the float32 intermediates never hit memory: the unfused graph writes four
    /// full-size fp32 temporaries per call (brief P4 part B). Fusion splits at the reduction: [x*x] -> mean -> [x / sqrt(m + eps), cast, silu].
    static let pixelNormSiluEps8: (MLXArray) -> MLXArray = {
        let sq = compile { (x: MLXArray) -> MLXArray in let xf = x.asType(.float32); return xf * xf }
        let tail = compile { (x: MLXArray, m: MLXArray) -> MLXArray in
            silu((x.asType(.float32) / sqrt(m + 1e-8)).asType(x.dtype))
        }
        return { x in tail(x, mean(sq(x), axis: -1, keepDims: true)) }
    }()
}
