import Foundation
import MLX

/// Supported Krea 2 denoise samplers matching `Krea2Sampler.make_stepper`.
public enum Krea2SchedulerKind: String, Sendable, CaseIterable {
    case erSDE = "er_sde"
    case euler = "euler"
}

/// Flow-matching sigma schedule and noise generator for Krea 2,
/// matching `Krea2FlowScheduler` (`LinearScheduler`) and `Krea2LatentCreator`.
public enum Krea2FlowScheduler {
    public static func sigmas(
        steps: Int,
        width: Int,
        height: Int,
        baseShift: Double = 0.5,
        maxShift: Double = 1.15,
        baseSeqLen: Int = 256,
        maxSeqLen: Int = 6400
    ) -> MLXArray {
        let base = linspace(Float(1.0), Float(1.0 / Double(steps)), count: steps).asType(.float32)
        let m = (maxShift - baseShift) / Double(maxSeqLen - baseSeqLen)
        let b = baseShift - m * Double(baseSeqLen)
        let mu = MLXArray(Float(m * Double(width * height) / 256.0 + b))
        let expMu = exp(mu)
        let shifted = expMu / (expMu + (Float(1.0) / base - Float(1.0)))
        return concatenated([shifted, MLXArray.zeros([1], dtype: .float32)], axis: 0)
    }

    public static func createNoise(seed: UInt64, height: Int, width: Int) -> MLXArray {
        MLXRandom.normal(
            [1, 16, height / 8, width / 8],
            dtype: .float32,
            key: MLXRandom.key(seed)
        )
    }

    public static func makeStepper(
        _ kind: Krea2SchedulerKind,
        sigmas: MLXArray,
        seed: UInt64
    ) -> any Krea2Stepper {
        switch kind {
        case .euler:
            return Krea2EulerStepper(sigmas: sigmas)
        case .erSDE:
            return Krea2ErSdeStepper(sigmas: sigmas, seed: seed)
        }
    }
}

/// Single-step denoiser interface matching `EulerStepper` and `ErSdeStepper` in `krea2_sampler.py`.
public protocol Krea2Stepper {
    func step(index i: Int, x: MLXArray, v: MLXArray, denoised: MLXArray) -> MLXArray
}

/// First-order Euler stepper in flow-matching sigma space.
public final class Krea2EulerStepper: Krea2Stepper {
    private let sigmas: MLXArray

    public init(sigmas: MLXArray) {
        self.sigmas = sigmas
    }

    public func step(index i: Int, x: MLXArray, v: MLXArray, denoised: MLXArray) -> MLXArray {
        x + (sigmas[i + 1] - sigmas[i]) * v
    }
}

/// Extended Reverse-Time SDE stepper (`ErSdeStepper` in `krea2_sampler.py`).
/// Draws SDE noise from `MLXRandom.key(seed ^ 0x5DE)`, split once per non-terminal step.
public final class Krea2ErSdeStepper: Krea2Stepper {
    private static let numPoints: Float = 200.0

    private let sigmas: MLXArray
    private let sNoise: Float
    private let maxStage: Int
    private var key: MLXArray
    private let pointIndices: MLXArray
    private var oldDenoised: MLXArray?
    private var oldDenoisedD: MLXArray?

    public init(sigmas: MLXArray, seed: UInt64, sNoise: Float = 1.0, maxStage: Int = 3) {
        self.sigmas = sigmas
        self.sNoise = sNoise
        self.maxStage = maxStage
        self.key = MLXRandom.key(seed ^ 0x5DE)
        self.pointIndices = MLXArray(Array(0 ..< 200).map { Float($0) })
    }

    private static func noiseScaler(_ x: MLXArray) -> MLXArray {
        x * (exp(pow(x, Float(0.3))) + Float(10.0))
    }

    public func step(index i: Int, x: MLXArray, v: MLXArray, denoised: MLXArray) -> MLXArray {
        let nextSigma = sigmas[i + 1]
        eval(nextSigma)
        if nextSigma.item(Float.self) == 0 {
            oldDenoised = denoised
            return denoised
        }

        let ls = sigmas[i]
        let lt = sigmas[i + 1]
        let r = Self.noiseScaler(lt) / Self.noiseScaler(ls)

        // Stage 1 (Euler in er_lambda space; r_alpha = 1)
        var out = r * x + (Float(1.0) - r) * denoised

        let stage = min(maxStage, i + 1)
        if stage >= 2, let prevDenoised = oldDenoised {
            let dt = lt - ls
            let stepSize = -dt / Self.numPoints
            let lamPos = lt + pointIndices * stepSize
            let scaled = Self.noiseScaler(lamPos)

            let s = sum(Float(1.0) / scaled) * stepSize
            let denoisedD = (denoised - prevDenoised) / (ls - sigmas[i - 1])
            out = out + (dt + s * Self.noiseScaler(lt)) * denoisedD

            if stage >= 3, let prevDenoisedD = oldDenoisedD {
                let sU = sum((lamPos - ls) / scaled) * stepSize
                let denoisedU = (denoisedD - prevDenoisedD) / ((ls - sigmas[i - 2]) / Float(2.0))
                out = out + ((dt * dt) / Float(2.0) + sU * Self.noiseScaler(lt)) * denoisedU
            }
            oldDenoisedD = denoisedD
        }

        // SDE noise injection (alpha_t = 1)
        if sNoise > 0 {
            let (nextKey, sub) = MLXRandom.split(key: key)
            key = nextKey
            let noise = MLXRandom.normal(out.shape, dtype: .float32, key: sub)
            let variance = lt * lt - (ls * ls) * (r * r)
            let std = sqrt(maximum(variance, MLXArray(Float(0.0))))
            out = out + noise * sNoise * std
        }

        oldDenoised = denoised
        return out
    }
}
