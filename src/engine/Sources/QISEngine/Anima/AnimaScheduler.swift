import Foundation
import MLX

/// FlowMatchEulerDiscreteScheduler with Anima's static sigma shift (`SIGMA_SHIFT = 3.0`),
/// matching `FlowMatchEulerDiscreteScheduler.set_mu(math.log(3.0))` in mflux 0.19 / `qds/anima/model.py`.
public struct AnimaFlowMatchScheduler: Sendable {
    public let numInferenceSteps: Int
    public let sigmaShift: Double
    public let numTrainTimesteps: Double
    public let sigmas: [Float]
    public let timesteps: [Float]

    public init(
        numInferenceSteps: Int,
        sigmaShift: Double = AnimaConstants.sigmaShift,
        numTrainTimesteps: Double = AnimaConstants.numTrainTimesteps
    ) {
        precondition(numInferenceSteps >= 1, "numInferenceSteps must be >= 1")
        self.numInferenceSteps = numInferenceSteps
        self.sigmaShift = sigmaShift
        self.numTrainTimesteps = numTrainTimesteps

        let lin = linspace(Float(1.0), Float(1.0 / Double(numInferenceSteps)), count: numInferenceSteps)
        let mu = Float(Foundation.log(sigmaShift))
        let expMu = exp(MLXArray(mu))
        let shifted = expMu / (expMu + (Float(1.0) / lin - Float(1.0)))
        let ts = shifted * Float(numTrainTimesteps)
        let fullSigmas = concatenated([shifted, MLXArray([Float(0.0)])], axis: 0)
        eval(fullSigmas, ts)

        self.sigmas = fullSigmas.asArray(Float.self)
        self.timesteps = ts.asArray(Float.self)
    }

    public var sigmasArray: MLXArray {
        MLXArray(sigmas)
    }

    public var timestepsArray: MLXArray {
        MLXArray(timesteps)
    }

    /// Single Euler integration step: `latents + (sigma_next - sigma) * noise`.
    /// Matches mflux's `FlowMatchEulerDiscreteScheduler.step`.
    public func step(noise: MLXArray, timestepIndex: Int, latents: MLXArray) -> MLXArray {
        let dt = sigmas[timestepIndex + 1] - sigmas[timestepIndex]
        return latents + dt * noise
    }
}
