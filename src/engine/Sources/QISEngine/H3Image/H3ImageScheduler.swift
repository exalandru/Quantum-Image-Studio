import Foundation
import MLX

/// Rectified-flow Euler scheduler for MiniMax-H3-Image (`euler_update_form = "velocity"`,
/// `shift_provided_sigmas = false`), matching `diffusers/schedulers/scheduling_minimax_h3.py`
/// and `MiniMaxH3ImageSetTimestepsStep`.
public struct H3ImageScheduler: Sendable {
    /// Sigma grid of length `numSteps + 1`, strictly decreasing and ending at `0.0`.
    public let sigmas: [Float]
    /// Timesteps `t = 1 - sigma[:-1]` of length `numSteps`, strictly increasing in `[0, 1)`.
    public let timesteps: [Float]

    public var numSteps: Int { timesteps.count }

    /// Builds the schedule from `sampleSigmas` (defaulting to the 6-step PDD grid),
    /// reproducing `MiniMaxH3ImageSetTimestepsStep`'s float32 round-trip through `1 - sigma`.
    public init(sampleSigmas: [Double] = H3ImageConstants.defaultSampleSigmas) {
        precondition(sampleSigmas.count >= 2 && sampleSigmas.last == 0.0)
        // Match `MiniMaxH3ImageSetTimestepsStep`:
        //   timesteps = torch.tensor([1.0 - sigma for sigma in sample_sigmas[:-1]], dtype=torch.float32)
        //   sigmas = torch.cat([1.0 - timesteps, torch.zeros(1)])
        //   self.timesteps = 1.0 - sigmas[:-1]
        let rawTimesteps = sampleSigmas.dropLast().map { Float(1.0 - $0) }
        let roundedSigmas = rawTimesteps.map { Float(1.0) - $0 } + [Float(0.0)]
        self.sigmas = roundedSigmas
        self.timesteps = roundedSigmas.dropLast().map { Float(1.0) - $0 }
    }

    /// Takes one velocity-form Euler step in float32:
    /// `x_next = x_t + (sigma - sigma_next) * v`, cast back to `sample.dtype`.
    /// Note MiniMax-H3 predicts a data-ward velocity (`+` sign, opposite of standard flow matching).
    public func step(modelOutput: MLXArray, stepIndex: Int, sample: MLXArray) -> MLXArray {
        let dt = sigmas[stepIndex] - sigmas[stepIndex + 1]
        let next = sample.asType(.float32) + MLXArray(dt, dtype: .float32) * modelOutput.asType(.float32)
        return next.asType(sample.dtype)
    }
}
