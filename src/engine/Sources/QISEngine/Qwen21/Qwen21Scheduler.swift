import Foundation
import MLX

/// FlowMatchEulerDiscreteScheduler for Qwen-Image 2.1, matching `qds/qwen21/scheduler.py`.
public struct Qwen21FlowMatchScheduler: Sendable {
    public let numInferenceSteps: Int
    public let imageSeqLen: Int
    public let numTrainTimesteps: Int
    public let shiftTerminal: Double
    public let sigmas: [Double]
    public let timesteps: [Double]

    public static func calculateShift(
        imageSeqLen: Int,
        baseSeqLen: Int = Qwen21Constants.baseImageSeqLen,
        maxSeqLen: Int = Qwen21Constants.maxImageSeqLen,
        baseShift: Double = Qwen21Constants.baseShift,
        maxShift: Double = Qwen21Constants.maxShift
    ) -> Double {
        let m = (maxShift - baseShift) / Double(maxSeqLen - baseSeqLen)
        let b = baseShift - m * Double(baseSeqLen)
        return Double(imageSeqLen) * m + b
    }

    public init(
        numInferenceSteps: Int = Qwen21Constants.defaultSteps,
        imageSeqLen: Int = 16384,
        numTrainTimesteps: Int = Qwen21Constants.numTrainTimesteps,
        shiftTerminal: Double = Qwen21Constants.shiftTerminal
    ) {
        self.numInferenceSteps = numInferenceSteps
        self.imageSeqLen = imageSeqLen
        self.numTrainTimesteps = numTrainTimesteps
        self.shiftTerminal = shiftTerminal

        // 1. Base linear sigmas matching `np.linspace(1.0, 1.0 / steps, steps, dtype=np.float32)`.
        var s: [Double] = []
        s.reserveCapacity(numInferenceSteps)
        if numInferenceSteps == 1 {
            s.append(1.0)
        } else {
            let start = 1.0
            let stop = 1.0 / Double(numInferenceSteps)
            let delta = (stop - start) / Double(numInferenceSteps - 1)
            for i in 0 ..< numInferenceSteps {
                let raw = i == numInferenceSteps - 1 ? stop : (start + Double(i) * delta)
                s.append(Double(Float(raw)))
            }
        }

        // 2. Dynamic exponential time shift (evaluated in float64 like numpy `float64 / float32`).
        let mu = Self.calculateShift(imageSeqLen: imageSeqLen)
        let expMu = Foundation.exp(mu)
        s = s.map { t in
            expMu / (expMu + (1.0 / t - 1.0))
        }

        // 3. Stretch shift to terminal (0.02).
        if shiftTerminal != 0.0 {
            let oneMinusZ = s.map { 1.0 - $0 }
            let scaleFactor = oneMinusZ[oneMinusZ.count - 1] / (1.0 - shiftTerminal)
            s = oneMinusZ.map { 1.0 - ($0 / scaleFactor) }
        }

        let ts = s.map { $0 * Double(numTrainTimesteps) }
        var fullSigmas = s
        fullSigmas.append(0.0)

        self.sigmas = fullSigmas
        self.timesteps = ts
    }

    public var sigmasArray: MLXArray {
        MLXArray(sigmas.map { Float($0) })
    }

    public var timestepsArray: MLXArray {
        MLXArray(timesteps.map { Float($0) })
    }

    /// Single Euler integration step: `latents + noise * (sigma_next - sigma)`.
    public func step(noise: MLXArray, timestepIndex: Int, latents: MLXArray) -> MLXArray {
        let sigma = sigmas[timestepIndex]
        let sigmaNext = sigmas[timestepIndex + 1]
        let dt = Float(sigmaNext - sigma)
        return latents + noise * dt
    }
}
