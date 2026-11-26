import Foundation
import MLX

/// FP8 (E4M3) weight-only linear layer matching `mflux/models/ideogram4/model/ideogram4_transformer/fp8_linear.py`.
///
/// Dequantization follows mflux's exact op order and dtype:
///   `weight = fromFP8(self.weight, dtype: dtype) * self.weightScale.asType(dtype)[:, None]`
///   `out = matmul(x.asType(dtype), weight.transposed())`
///   `if let bias { out = out + bias.asType(dtype) }`
public final class Fp8Linear {
    public let inFeatures: Int
    public let outFeatures: Int
    public let computeDType: DType
    public let weight: MLXArray       // [outFeatures, inFeatures], uint8 (E4M3 FP8 bytes)
    public let weightScale: MLXArray  // [outFeatures], float32
    public let bias: MLXArray?        // [outFeatures], bfloat16

    public init(
        inFeatures: Int,
        outFeatures: Int,
        weight: MLXArray,
        weightScale: MLXArray,
        bias: MLXArray? = nil,
        computeDType: DType = .bfloat16
    ) {
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.computeDType = computeDType
        self.weight = weight
        self.weightScale = weightScale
        self.bias = bias
    }

    public convenience init(
        store: WeightStore,
        prefix: String,
        inFeatures: Int,
        outFeatures: Int,
        bias hasBias: Bool,
        computeDType: DType = .bfloat16
    ) throws {
        let w = try store.take("\(prefix).weight", shape: [outFeatures, inFeatures])
        let s = try store.take("\(prefix).weight_scale", shape: [outFeatures])
        let b: MLXArray? = hasBias
            ? try store.take("\(prefix).bias", shape: [outFeatures]).asType(computeDType)
            : nil
        self.init(
            inFeatures: inFeatures,
            outFeatures: outFeatures,
            weight: w,
            weightScale: s,
            bias: b,
            computeDType: computeDType
        )
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let dtype: DType
        switch x.dtype {
        case .float16, .bfloat16, .float32:
            dtype = x.dtype
        default:
            dtype = computeDType
        }
        var w = fromFP8(weight, dtype: dtype)
        w = w * weightScale.asType(dtype).expandedDimensions(axis: 1)
        var out = matmul(x.asType(dtype), w.transposed())
        if let bias {
            out = out + bias.asType(dtype)
        }
        return out
    }
}
