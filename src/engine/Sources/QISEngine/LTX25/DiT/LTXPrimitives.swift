import Foundation
import MLX
import MLXFast
import MLXNN

/// Linear layer over a (possibly lower-precision) resident weight: the weight is cast to the activation dtype at use,
/// so bf16-resident weights run in fp32-compute mode (parity) or bf16 mode (shipping) from the same store.
/// `addMM(bias, x, w^T)` matches `nn.Linear` bit for bit where `matmul + bias` does not.
struct LTXLinear {
    let w: MLXArray
    let b: MLXArray?
    /// MLX affine quantization (`<name>.scales` / `<name>.biases` next to the packed uint32 `<name>.weight`).
    let q: (scales: MLXArray, biases: MLXArray, groupSize: Int, bits: Int)?
    let name: String

    /// Test/measurement hook: receives (module name, input activation) of every Linear call. nil in production.
    nonisolated(unsafe) static var recorder: ((String, MLXArray) -> Void)?
    static let groupSize = 64

    init(_ s: LTXWeights, _ name: String) throws {
        self.name = s.prefix + name
        w = try s["\(name).weight"]
        b = s.optional("\(name).bias")
        if let sc = s.optional("\(name).scales"), let bi = s.optional("\(name).biases") {
            // bit width from shapes: packed.cols * 32 / (scales.cols * group)
            let bits = w.dim(1) * 32 / (sc.dim(1) * Self.groupSize)
            q = (sc, bi, Self.groupSize, bits)
        } else {
            q = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        Self.recorder?(name, x)
        if let q {
            let y = quantizedMM(x, w, scales: q.scales, biases: q.biases, transpose: true, groupSize: q.groupSize, bits: q.bits)
            if let b { return y + (b.dtype == y.dtype ? b : b.asType(y.dtype)) }
            return y
        }
        let wd = w.dtype == x.dtype ? w : w.asType(x.dtype)
        if let b { return addMM(b.dtype == x.dtype ? b : b.asType(x.dtype), x, wd.T) }
        return matmul(x, wd.T)
    }
}

/// Measurement hook (dev tools only): sees (module name, input activation) of every DiT Linear call.
public enum LinearRecorder {
    public static func set(_ f: ((String, MLXArray) -> Void)?) { LTXLinear.recorder = f }
}

/// RMSNorm with learned weight (torch.nn.RMSNorm): fp32 accumulation, output in the input dtype.
struct LTXRMS {
    let w: MLXArray
    let eps: Float
    init(_ s: LTXWeights, _ name: String, eps: Float = 1e-6) throws {
        w = try s["\(name).weight"]
        self.eps = eps
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: w.dtype == x.dtype ? w : w.asType(x.dtype), eps: eps)
    }
}

enum Norm {
    /// `torch.nn.functional.rms_norm(x, (dim,), eps=1e-6)` without weight.
    static func rms(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
        MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: eps)
    }
    /// `torch.nn.LayerNorm(dim, elementwise_affine=False)`.
    static func layer(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
        MLXFast.layerNorm(x, weight: nil, bias: nil, eps: eps)
    }
}

/// tanh-approximated GELU (`gelu(approximate="tanh")`).
/// torch evaluates bf16 GELU in fp32 with a single rounding; so does this.
func geluTanh(_ x: MLXArray) -> MLXArray {
    x.dtype == .float32 ? geluApproximate(x) : geluApproximate(x.asType(.float32)).asType(x.dtype)
}

/// Sinusoidal timestep projection of the reference (`Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)`).
/// The frequency table is built on the host with the reference's fp32 formula (never with GPU `exp`).
enum TimestepSinusoid {
    static let dim = 256

    static func frequencies() -> [Float] { TimestepFrequencyTable.values }

    /// `t`: (K,) float32 timesteps (already multiplied by the scale multiplier). Returns (K, 256) float32: [cos | sin].
    static func embed(_ t: MLXArray) -> MLXArray {
        let f = MLXArray(frequencies())
        let a = t.asType(.float32).reshaped(-1, 1) * f.reshaped(1, -1)
        return concatenated([cos(a), sin(a)], axis: -1)
    }
}
