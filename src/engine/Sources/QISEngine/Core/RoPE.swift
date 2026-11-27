import Foundation
import MLX

/// Rotary-embedding inverse frequencies `1 / base^(2k / dim)` for `k in 0 ..< dim / 2`.
///
/// Computed on the host in `Double` and rounded once to `Float32`. Evaluating the same expression with
/// the GPU `pow` is not reproducible: mlx-swift JIT-compiles its binary kernels while MLX ships an AOT
/// metallib, and the two round 1-2 ULP apart. Models that use large positions (Ideogram 4 offsets image
/// positions by 65536) turn that into visible drift. `tools/goldens/exact_rope.py` installs the same
/// definition into mflux, so the goldens and the engine share one value.
public func ropeInverseFrequencies(base: Double, dim: Int) -> MLXArray {
    precondition(dim > 0 && dim % 2 == 0, "RoPE dim must be positive and even, got \(dim)")
    let values = stride(from: 0, to: dim, by: 2).map { k -> Float in
        Float(1.0 / Foundation.pow(base, Double(k) / Double(dim)))
    }
    return MLXArray(values)
}
