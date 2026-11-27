import Foundation
import MLX

/// Flow-map Euler scheduler matching `mflux/models/flux3/model/flux3_scheduler/flux3_flow_map_scheduler.py`.
public final class Flux3FlowMapScheduler {
    public let numInferenceSteps: Int
    public let alpha: Float
    public let timesteps: MLXArray  // [numInferenceSteps + 1], float32

    public init(
        numInferenceSteps: Int = Flux3Constants.defaultSteps,
        alpha: Float = Flux3Constants.defaultAlpha
    ) {
        precondition(numInferenceSteps >= 1, "numInferenceSteps must be >= 1, got \(numInferenceSteps)")
        self.numInferenceSteps = numInferenceSteps
        self.alpha = alpha

        let t = MLXArray.linspace(Float(1.0), Float(0.0), count: numInferenceSteps + 1).asType(.float32)
        self.timesteps = (alpha * t) / (Float(1.0) + (alpha - Float(1.0)) * t)
    }

    /// One Euler jump from `timesteps[step]` to `timesteps[step + 1]`.
    public func step(latents: MLXArray, velocity: MLXArray, step: Int) -> MLXArray {
        let dt = (timesteps[step + 1] - timesteps[step]).item(Float.self)
        return latents + dt * velocity
    }
}
