import Foundation

public enum Ideogram4SchedulerError: Error, CustomStringConvertible {
    case unknownPreset(String)
    case invalidNumSteps(Int)

    public var description: String {
        switch self {
        case .unknownPreset(let name):
            return "Unknown Ideogram 4 preset '\(name)'. Supported: V4_DEFAULT_20, V4_QUALITY_48, V4_TURBO_12"
        case .invalidNumSteps(let n):
            return "num_steps must be >= 1, got \(n)"
        }
    }
}

/// Sampler preset matching `mflux/models/ideogram4/model/ideogram4_scheduler/scheduler.py`.
public struct Ideogram4SamplerPreset: Sendable, Equatable {
    public let name: String
    public let numSteps: Int
    public let guidanceSchedule: [Float]
    public let mu: Double
    public let std: Double

    public static let v4Quality48 = Ideogram4SamplerPreset(
        name: "V4_QUALITY_48",
        numSteps: 48,
        guidanceSchedule: Array(repeating: Float(3.0), count: 3) + Array(repeating: Float(7.0), count: 45),
        mu: 0.0,
        std: 1.5
    )

    public static let v4Default20 = Ideogram4SamplerPreset(
        name: "V4_DEFAULT_20",
        numSteps: 20,
        guidanceSchedule: Array(repeating: Float(3.0), count: 2) + Array(repeating: Float(7.0), count: 18),
        mu: 0.0,
        std: 1.75
    )

    public static let v4Turbo12 = Ideogram4SamplerPreset(
        name: "V4_TURBO_12",
        numSteps: 12,
        guidanceSchedule: [Float(3.0)] + Array(repeating: Float(7.0), count: 11),
        mu: 0.5,
        std: 1.75
    )

    public static func named(_ name: String?) throws -> Ideogram4SamplerPreset {
        let key = (name ?? "V4_DEFAULT_20").trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        switch key {
        case "V4_QUALITY_48": return .v4Quality48
        case "V4_DEFAULT_20": return .v4Default20
        case "V4_TURBO_12": return .v4Turbo12
        default: throw Ideogram4SchedulerError.unknownPreset(name ?? "")
        }
    }
}

/// Logit-normal resolution-shifted timestep schedule matching `Ideogram4LogitNormalSchedule`.
public struct Ideogram4LogitNormalSchedule: Sendable {
    public let mean: Double
    public let std: Double
    public let logsnrMin: Double
    public let logsnrMax: Double

    public init(mean: Double, std: Double = 1.0, logsnrMin: Double = -15.0, logsnrMax: Double = 18.0) {
        self.mean = mean
        self.std = std
        self.logsnrMin = logsnrMin
        self.logsnrMax = logsnrMax
    }

    public func callAsFunction(_ intervals: [Float]) -> [Float] {
        let tMin = 1.0 / (1.0 + exp(0.5 * logsnrMax))
        let tMax = 1.0 / (1.0 + exp(0.5 * logsnrMin))
        return intervals.map { raw in
            let w = Double(raw)
            let z: Double
            if w <= 0.0 {
                z = -.infinity
            } else if w >= 1.0 {
                z = .infinity
            } else {
                z = Self.normalInvCDF(w)
            }
            let y = mean + std * z
            let shifted = 1.0 - (1.0 / (1.0 + exp(-y)))
            let clamped = min(max(shifted, tMin), tMax)
            return Float(clamped)
        }
    }

    /// Wichura's Algorithm AS 241 (exact algorithm used by Python's `statistics.NormalDist.inv_cdf`),
    /// accurate to ~1e-16 across `(0, 1)`.
    static func normalInvCDF(_ p: Double) -> Double {
        let q = p - 0.5
        if abs(q) <= 0.425 {
            let r = 0.180625 - q * q
            let num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
                + 6.7265770927008700853e4) * r + 4.5921953931549871457e4) * r
                + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r
                + 1.3314166789178437745e2) * r + 3.3871328727963666080e0) * q
            let den = (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
                + 3.9307895800092710610e4) * r + 2.1213794301586595867e4) * r
                + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r
                + 4.2313330701600911252e1) * r + 1.0)
            return num / den
        }

        let r = q < 0.0 ? p : (1.0 - p)
        let s = sqrt(-log(r))
        let val: Double
        if s <= 5.0 {
            let t = s - 1.6
            let num = (((((((7.74545014278341407640e-4 * t + 2.27238449892691845833e-2) * t
                + 2.41780725177450611770e-1) * t + 1.27045825245236838258e0) * t
                + 3.64784832476320460504e0) * t + 5.76949722146069140550e0) * t
                + 4.63033784615654529590e0) * t + 1.42343711074968357734e0)
            let den = (((((((1.05075007164441684324e-9 * t + 5.47593808499534494600e-4) * t
                + 1.51986665636164571966e-2) * t + 1.48103976427480074590e-1) * t
                + 6.89767334985100004550e-1) * t + 1.67638483018380384940e0) * t
                + 2.05319162663775882187e0) * t + 1.0)
            val = num / den
        } else {
            let t = s - 5.0
            let num = (((((((2.01033439929228813265e-7 * t + 2.71155556874348757815e-5) * t
                + 1.24266094738807843860e-3) * t + 2.65321895265761230930e-2) * t
                + 2.96560571828504891230e-1) * t + 1.78482653991729133580e0) * t
                + 5.46378491116411436990e0) * t + 6.65790464350110377720e0)
            let den = (((((((2.04426310338993978564e-15 * t + 1.42151175831644588870e-7) * t
                + 1.84631831751005468180e-5) * t + 7.86869131145613259100e-4) * t
                + 1.48753612908506148525e-2) * t + 1.36929880922735805310e-1) * t
                + 5.99832206555887937690e-1) * t + 1.0)
            val = num / den
        }
        return q < 0.0 ? -val : val
    }
}

public enum Ideogram4Scheduler {
    public static func makeStepIntervals(numSteps: Int) throws -> [Float] {
        guard numSteps >= 1 else {
            throw Ideogram4SchedulerError.invalidNumSteps(numSteps)
        }
        return (0 ... numSteps).map { i in
            Float(Double(i) / Double(numSteps))
        }
    }

    public static func makeTimesteps(
        numSteps: Int,
        height: Int,
        width: Int,
        mu: Double,
        std: Double
    ) throws -> (tValues: [Float], sValues: [Float]) {
        let numPixels = Double(height * width)
        let knownPixels = Double(512 * 512)
        let mean = mu + 0.5 * log(numPixels / knownPixels)
        let schedule = Ideogram4LogitNormalSchedule(mean: mean, std: std)
        let intervals = try makeStepIntervals(numSteps: numSteps)
        let tValues = schedule(Array(intervals[1...]))
        let sValues = schedule(Array(intervals[..<numSteps]))
        return (tValues, sValues)
    }
}
