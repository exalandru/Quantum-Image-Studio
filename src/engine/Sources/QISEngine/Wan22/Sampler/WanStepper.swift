import Foundation
import MLX

/// The step rule of a run: timesteps the model sees and the update of the latent from the (guided) velocity.
public protocol WanStepper: AnyObject {
    var modelTimesteps: [Float] { get }
    func step(velocity: MLXArray, sample: MLXArray) -> MLXArray
}

extension FlowUniPC: WanStepper {
    public var modelTimesteps: [Float] { timesteps.map { Float($0) } }
    public func step(velocity: MLXArray, sample: MLXArray) -> MLXArray { step(modelOutput: velocity, sample: sample) }
}

/// The 4-step Lightning schedule of lightx2v (`WanStepDistillScheduler`): sigmas of the shifted 1000-step table at the listed steps, an Euler step
/// `x' = x + (sigma_next - sigma) v` with sigma_next = 0 after the last step (the last step returns the x0 estimate).
public final class WanDistillEuler: WanStepper {
    public let modelTimesteps: [Float]
    public let sigmas: [Double]
    private var index = 0
    public static let defaultSteps = [1000, 750, 500, 250]

    public init(stepList: [Int] = WanDistillEuler.defaultSteps, shift: Double) {
        // sigmas = linspace(1, 0, 1001)[:-1]; shifted; timesteps = sigmas * 1000; picked at index 1000 - step
        let table = (0..<1000).map { 1.0 - Double($0) / 1000.0 }
        let shifted = table.map { shift * $0 / (1 + (shift - 1) * $0) }
        sigmas = stepList.map { shifted[1000 - $0] }
        modelTimesteps = sigmas.map { Float($0 * 1000) }
    }

    public func step(velocity: MLXArray, sample: MLXArray) -> MLXArray {
        let sigma = Float(sigmas[index])
        let next: Float = index + 1 < sigmas.count ? Float(sigmas[index + 1]) : 0
        index += 1
        return sample + (next - sigma) * velocity
    }
}
