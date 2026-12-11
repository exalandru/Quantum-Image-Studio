import Foundation
import MLX
import MLXFast

/// Error of the Wan 2.2 code (request validation, files that are not the job's `weights`).
public enum WanError: Error, CustomStringConvertible {
    case message(String)
    public var description: String { switch self { case .message(let m): return m } }
}

/// The Wan 2.2 goldens: plain `.npy` files captured from the official code (`tools/goldens/wan_capture.py`) in
/// `<QIS_GOLDENS>/wan/<case>/` (default `$QUANTUM_DEV_DATA/QIS/goldens/wan`). Missing files throw `GoldensError.missing`.
public enum WanGoldens {
    public static var directory: URL { Goldens.directory.appendingPathComponent("wan", isDirectory: true) }
    public static func url(_ case_: String, _ name: String) -> URL {
        directory.appendingPathComponent(case_).appendingPathComponent(name.contains(".") ? name : name + ".npy")
    }
    public static func exists(_ case_: String, _ name: String) -> Bool { FileManager.default.fileExists(atPath: url(case_, name).path) }
    public static func load(_ case_: String, _ name: String) throws -> MLXArray {
        let u = url(case_, name)
        guard FileManager.default.fileExists(atPath: u.path) else { throw GoldensError.missing(u) }
        return try loadArray(url: u)
    }
}

/// umT5-XXL encoder configuration (`wan/modules/t5.py:456 umt5_xxl`, encoder only).
public struct UMT5Config: Sendable, Equatable {
    public var vocab = 256_384, dim = 4096, dimAttn = 4096, dimFFN = 10_240, heads = 64, layers = 24, buckets = 32, maxDist = 128
    public var eps: Float = 1e-6
    public static let xxl = UMT5Config()
}

/// Linear layer of the Wan modules: dense (bf16 / F32 as stored) or MLX affine quantized (`.weight` packed uint32 + `.scales` + `.biases`,
/// bits derived from the stored shapes, group 64). Dense weights and the quantization scales / biases are cast ONCE to the compute dtype
/// (`float32` in the exact-twin parity runs, `bfloat16` in production), so the same files run in either mode. Optional LoRA pairs
/// (`y += scale * (x A^T) B^T`, Lightning) are applied at runtime on top of the base layer, never fused into the quantized weight.
final class WanLinear {
    let w: MLXArray
    let b: MLXArray?
    let q: (scales: MLXArray, biases: MLXArray, bits: Int)?
    let name: String
    let dtype: DType
    var loras: [(down: MLXArray, up: MLXArray, scale: Float)] = []
    static let groupSize = 64

    init(_ s: LTXWeights, _ name: String, dtype: DType) throws {
        self.name = s.prefix + name
        self.dtype = dtype
        let raw = try s["\(name).weight"]
        b = s.optional("\(name).bias").map { $0.dtype == dtype ? $0 : $0.asType(dtype) }
        if dtype == .float64, let sc = s.optional("\(name).scales"), let bi = s.optional("\(name).biases") {
            // float64 evidence runs: the exact twin weight (float32 dequantization of the q8 bytes) widened to float64
            w = dequantized(raw, scales: sc.asType(.float32), biases: bi.asType(.float32), groupSize: Self.groupSize, bits: raw.dim(1) * 32 / (sc.dim(1) * Self.groupSize)).asType(.float64)
            q = nil
        } else if let sc = s.optional("\(name).scales"), let bi = s.optional("\(name).biases") {
            w = raw
            q = (sc.dtype == dtype ? sc : sc.asType(dtype), bi.dtype == dtype ? bi : bi.asType(dtype), raw.dim(1) * 32 / (sc.dim(1) * Self.groupSize))
        } else {
            w = raw.dtype == dtype ? raw : raw.asType(dtype)
            q = nil
        }
        if let down = s.optional("\(name).lora_down.weight"), let up = s.optional("\(name).lora_up.weight") {
            loras = [(down: down.asType(dtype), up: up.asType(dtype), scale: 1)]   // Lightning, strength 1 (`WanLoRA.merged`)
        }
    }

    /// A dense layer from arrays (the patch embedding: the conv weight flattened to a matrix).
    init(weight: MLXArray, bias: MLXArray?, name: String, dtype: DType) {
        self.name = name
        self.dtype = dtype
        w = weight.dtype == dtype ? weight : weight.asType(dtype)
        b = bias.map { $0.dtype == dtype ? $0 : $0.asType(dtype) }
        q = nil
    }

    /// `x` in the compute dtype.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y: MLXArray
        if let q {
            y = quantizedMM(x, w, scales: q.scales, biases: q.biases, transpose: true, groupSize: Self.groupSize, bits: q.bits)
            if let b { y = y + b }
        } else if let b {
            y = addMM(b, x, w.T)
        } else {
            y = matmul(x, w.T)
        }
        for l in loras { y = y + matmul(matmul(x, l.down.T), l.up.T) * l.scale }
        return y
    }
}

/// Elementwise / normalisation ops of the Wan modules. In float32 / bfloat16 they are the fused MLX kernels; in float64 (CPU only: parity
/// evidence that the float32 port is as accurate as the official float32 code) they are the plain formulas.
enum WanOps {
    static func layerNorm(_ x: MLXArray, weight: MLXArray?, bias: MLXArray?, eps: Float) -> MLXArray {
        if x.dtype != .float64 { return MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps) }
        let m = mean(x, axis: -1, keepDims: true)
        let v = variance(x, axis: -1, keepDims: true)
        var y = (x - m) * rsqrt(v + Double(eps))
        if let weight { y = y * weight }
        if let bias { y = y + bias }
        return y
    }

    /// `x * rsqrt(mean(x^2) + eps)` without weight.
    static func rmsNorm(_ x: MLXArray, eps: Float) -> MLXArray {
        if x.dtype != .float64 { return MLXFast.rmsNorm(x, weight: MLXArray.ones([x.dim(-1)], dtype: x.dtype), eps: eps) }
        return x * rsqrt(mean(x * x, axis: -1, keepDims: true) + Double(eps))
    }

    /// `q`, `k`, `v`: `(1, heads, S, d)`.
    static func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, scale: Float) -> MLXArray {
        if q.dtype != .float64 { return MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none) }
        let p = softmax(matmul(q * Double(scale), k.transposed(0, 1, 3, 2)), axis: -1)
        return matmul(p, v)
    }

    /// tanh-approximated GELU in the input dtype.
    static func geluTanh(_ x: MLXArray) -> MLXArray {
        if x.dtype != .float64 { return QISEngine.geluTanh(x) }
        return 0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
    }
}
