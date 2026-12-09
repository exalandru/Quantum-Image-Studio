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
        let schedule = IdeogramLogitNormalSchedule(mean: mean, std: std)
        let intervals = try makeStepIntervals(numSteps: numSteps)
        let tValues = schedule(Array(intervals[1...]))
        let sValues = schedule(Array(intervals[..<numSteps]))
        return (tValues, sValues)
    }
}
