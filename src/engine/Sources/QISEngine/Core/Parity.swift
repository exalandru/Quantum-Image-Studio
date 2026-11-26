import Foundation
import MLX

/// Relative L2 error `||a - b||_2 / ||b||_2`, computed in float32.
public func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
    precondition(a.shape == b.shape, "relL2 shape mismatch \(a.shape) vs \(b.shape)")
    let x = a.asType(.float32)
    let r = b.asType(.float32)
    let d = x - r
    let num = sqrt((d * d).sum())
    let den = sqrt((r * r).sum())
    eval(num, den)
    return num.item(Float.self) / max(den.item(Float.self), 1e-30)
}

/// Maximum absolute error `max |a - b|`, computed in float32.
public func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Float {
    precondition(a.shape == b.shape, "maxAbs shape mismatch \(a.shape) vs \(b.shape)")
    let x = a.asType(.float32)
    let r = b.asType(.float32)
    let m = abs(x - r).max()
    eval(m)
    return m.item(Float.self)
}
