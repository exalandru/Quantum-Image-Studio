import Foundation
import MLX

public enum MossSchedulerError: Error, CustomStringConvertible {
    case invalidStepCount(Int, distinct: Int?)

    public var description: String {
        switch self {
        case .invalidStepCount(let steps, let distinct):
            if let distinct {
                return "MOSS-Image cannot run \(steps) steps: the training grid gives only \(distinct) distinct steps (valid range 1...\(MossConstants.maxSteps))."
            }
            return "MOSS-Image steps must be in 1...\(MossConstants.maxSteps), got \(steps)."
        }
    }
}

/// Flow-matching Euler scheduler on MOSS-Image's trained 1000-step snapped grid.
///
/// Matches `mflux/models/moss_image/model/moss_image_scheduler/moss_image_scheduler.py`.
public struct MossScheduler: Sendable {
    public static let numTrainTimesteps: Int = 1000
    public static let shift: Double = 5.0
    public static let trainingShift: Double = 1.0

    /// Length `steps + 1`, ending with `0.0` (`float32`).
    public let sigmas: [Float]
    /// Length `steps`, equal to `sigmas[0..<steps] * 1000` (`float32`).
    public let timesteps: [Float]

    public init(numInferenceSteps: Int) throws {
        guard numInferenceSteps >= MossConstants.minSteps else {
            throw MossSchedulerError.invalidStepCount(numInferenceSteps, distinct: nil)
        }
        let total = Self.numTrainTimesteps
        let sigmasGrid = Self.grid(count: numInferenceSteps, shift: Self.shift)
        // `training` is reversed (ascending from ~0.001 to 1.0) for binary search.
        let training = Array(Self.grid(count: total, shift: Self.trainingShift).reversed())

        var snapped: [Double] = []
        snapped.reserveCapacity(numInferenceSteps)
        var seen = Set<Double>()
        for s in sigmasGrid {
            let upperIdx = min(Self.searchSorted(training, value: s), total - 1)
            let lowerIdx = max(upperIdx - 1, 0)
            let distLower = abs(s - training[lowerIdx])
            let distUpper = abs(training[upperIdx] - s)
            let chosen = distLower <= distUpper ? training[lowerIdx] : training[upperIdx]
            snapped.append(chosen)
            seen.insert(chosen)
        }
        guard seen.count == numInferenceSteps else {
            throw MossSchedulerError.invalidStepCount(numInferenceSteps, distinct: seen.count)
        }

        var floatSigmas = snapped.map { Float($0) }
        floatSigmas.append(0.0)
        self.sigmas = floatSigmas
        self.timesteps = floatSigmas.dropLast().map { $0 * Float(Self.numTrainTimesteps) }
    }

    public func step(noise: MLXArray, stepIndex: Int, latents: MLXArray) -> MLXArray {
        let dt = sigmas[stepIndex + 1] - sigmas[stepIndex]
        return latents.asType(.float32) + noise.asType(.float32) * dt
    }

    private static func grid(count: Int, shift: Double) -> [Double] {
        let total = Double(numTrainTimesteps)
        let start = 1.0
        let end = shift / (total + shift - 1.0)
        if count == 1 {
            return [shift * start / (1.0 + (shift - 1.0) * start)]
        }
        let denom = Double(count - 1)
        return (0 ..< count).map { i in
            let v = start + (end - start) * (Double(i) / denom)
            return shift * v / (1.0 + (shift - 1.0) * v)
        }
    }

    /// Equivalent to `np.searchsorted(sorted, value, side="left")`.
    private static func searchSorted(_ sorted: [Double], value: Double) -> Int {
        var lo = 0
        var hi = sorted.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if sorted[mid] < value {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        return lo
    }
}
