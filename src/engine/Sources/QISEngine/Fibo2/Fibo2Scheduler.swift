import Foundation
import MLX

/// Flow-matching Euler discrete scheduler with linear-mu exponential time shift,
/// matching `FlowMatchEulerDiscreteScheduler.set_mu(_compute_linear_mu(image_seq_len))` in mflux 0.24.
public enum Fibo2Scheduler {
    public static let baseSeqLen: Double = 256.0
    public static let maxSeqLen: Double = 4096.0
    public static let baseShift: Double = 0.5
    public static let maxShift: Double = 1.15

    public static func computeLinearMu(imageSeqLen: Int) -> Double {
        let m = (maxShift - baseShift) / (maxSeqLen - baseSeqLen)
        let b = baseShift - m * baseSeqLen
        return m * Double(imageSeqLen) + b
    }

    public static func sigmas(steps: Int, width: Int, height: Int) -> MLXArray {
        precondition(steps >= 1, "steps must be >= 1")
        let latentH = height / Fibo2Constants.vaeScaleFactor
        let latentW = width / Fibo2Constants.vaeScaleFactor
        let imageSeqLen = (latentH / Fibo2Constants.patchSize) * (latentW / Fibo2Constants.patchSize)
        let mu = Float(computeLinearMu(imageSeqLen: imageSeqLen))

        let linear = MLX.linspace(Float(1.0), Float(1.0) / Float(steps), count: steps)
        let expMu = exp(MLXArray(mu))
        let shifted = expMu / (expMu + (Float(1.0) / linear - Float(1.0)))
        return concatenated([shifted, MLXArray([Float(0.0)])], axis: 0)
    }

    /// Single Euler step: `latents + (sigmas[t + 1] - sigmas[t]) * velocity`.
    public static func step(
        velocity: MLXArray,
        timestep: Int,
        latents: MLXArray,
        sigmas: MLXArray
    ) -> MLXArray {
        let dt = (sigmas[timestep + 1] - sigmas[timestep]).asType(latents.dtype)
        return latents + dt * velocity.asType(latents.dtype)
    }

    /// Predicted clean latent `x0 = latents - sigma * velocity` for live previews.
    public static func predictedCleanLatent(
        latents: MLXArray,
        velocity: MLXArray,
        sigma: MLXArray
    ) -> MLXArray {
        latents.asType(.float32) - sigma.asType(.float32) * velocity.asType(.float32)
    }
}
