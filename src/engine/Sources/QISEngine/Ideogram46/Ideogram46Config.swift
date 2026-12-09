import Foundation

// Ideogram 4.6 dev: constants, sampler preset, size rules and token budget.
// Reference: github.com/ideogram-oss/ideogram4.6 @ 8d4685de (Apache-2.0), src/ideogram4/*; weights ideogram-ai/Ideogram-4.6-dev @ 3293483f.

/// Transformer configuration.
// ref: modeling_ideogram4_6.py:24-44; transformer/config.json (adaln_dim 512, attention_head_dim 256 = emb_dim / num_heads,
// in_channels 128, intermediate_size 12288, llm_features_dim 53248, mrope_section [24,20,20], norm_eps 1e-5, num_attention_heads 18,
// num_layers 34, ref_in_channels 512, rope_theta 5000000).
public struct Ideogram46Config: Sendable, Equatable {
    public let embDim: Int
    public let numLayers: Int
    public let numHeads: Int
    public let intermediateSize: Int
    public let adalnDim: Int
    public let inChannels: Int
    public let refInChannels: Int
    public let llmFeaturesDim: Int
    public let ropeTheta: Int
    public let mropeSection: [Int]
    public let normEps: Float

    public init(
        embDim: Int = 4608,
        numLayers: Int = 34,
        numHeads: Int = 18,
        intermediateSize: Int = 12288,
        adalnDim: Int = 512,
        inChannels: Int = 128,
        refInChannels: Int = 512,
        llmFeaturesDim: Int = 4096 * 13,
        ropeTheta: Int = 5_000_000,
        mropeSection: [Int] = [24, 20, 20],
        normEps: Float = 1e-5
    ) {
        self.embDim = embDim
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.intermediateSize = intermediateSize
        self.adalnDim = adalnDim
        self.inChannels = inChannels
        self.refInChannels = refInChannels
        self.llmFeaturesDim = llmFeaturesDim
        self.ropeTheta = ropeTheta
        self.mropeSection = mropeSection
        self.normEps = normEps
    }

    public static let `default` = Ideogram46Config()

    public var headDim: Int { embDim / numHeads }
}

/// Token indicators and positions of the packed sequence.
// ref: constants.py:1-12.
public enum Ideogram46Constants {
    public static let sequencePaddingIndicator: Int32 = -1  // ref: constants.py:1
    public static let outputImageIndicator: Int32 = 2  // ref: constants.py:3
    public static let llmTokenIndicator: Int32 = 3  // ref: constants.py:4
    public static let inputImageLatentIndicator: Int32 = 5  // ref: constants.py:5
    public static let imagePositionOffset: Int32 = 65536  // ref: constants.py:9
    /// 0-based Qwen3-VL decoder layers whose outputs are stacked (13 x 4096 = 53 248 features).
    public static let activationLayers: [Int] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]  // ref: constants.py:12
}

/// Pipeline limits.
// ref: pipeline_ideogram4_6.py:299-319 (`Ideogram4_6PipelineConfig`).
public struct Ideogram46Limits: Sendable, Equatable {
    public var patchSize = 2
    public var referencePatchSize = 4
    public var aeScaleFactor = 8
    public var maxTextTokens = 2048
    public var maxReferenceTokens = 20480
    /// A larger reference image is downscaled to this many pixels.
    public var maxReferencePixels = 4096 * 4096
    public var minImageSide = 256
    public var maxImageSide = 8192
    public var maxImagePixels = 4096 * 4096
    public var maxAspectRatio = 6.0

    public init() {}

    public static let `default` = Ideogram46Limits()

    /// Pixels along one side covered by one output image token (patch 2 x AE scale 8 = 16).
    public var outputPixelsPerToken: Int { patchSize * aeScaleFactor }  // ref: pipeline_ideogram4_6.py:414-417 (`check_sizes`), :636-641
    /// Pixels along one side covered by one reference token (AE scale 8 x reference patch 4 = 32).
    public var referencePixelsPerToken: Int { aeScaleFactor * referencePatchSize }  // ref: pipeline_ideogram4_6.py:525-527 (`_reference_pixels_per_side`)
}

public enum Ideogram46Error: Error, CustomStringConvertible, Equatable {
    case invalidSize(String)
    case referenceBudget(count: Int, tokens: Int, sizes: [[Int]], max: Int)
    case unknownPreset(String)
    case invalidNumSteps(Int)
    case promptTooLong(count: Int, max: Int)
    case emptyPrompt
    case captionIssues([String])
    case sizeRequired(String)
    case notMultiple(width: Int, height: Int, step: Int)

    public var description: String {
        switch self {
        case .invalidSize(let m): return m
        case .referenceBudget(let count, let tokens, let sizes, let max):
            // ref: pipeline_ideogram4_6.py:_check_reference_sizes
            return "\(count) reference image(s) need \(tokens) tokens at sizes \(sizes.map { "(\($0[0]), \($0[1]))" }), exceeding max_reference_tokens=\(max)"
        case .unknownPreset(let n): return "Unknown Ideogram 4.6 preset '\(n)'. Supported: V4_6_TURBO_12"
        case .invalidNumSteps(let n): return "num_steps must be >= 1, got \(n)"
        case .promptTooLong(let c, let m): return "prompt has \(c) tokens, exceeds max_text_tokens=\(m)"
        case .emptyPrompt: return "prompt must not be empty"
        case .captionIssues(let msgs): return "caption verifier flagged prompt[0]:\n" + msgs.joined(separator: "\n")
        case .sizeRequired(let m): return m
        case .notMultiple(let w, let h, let s): return "height and width must be multiples of \(s); got \(w)x\(h)"
        }
    }
}

/// Size rules of the output image and the reference images.
public enum Ideogram46Sizes {
    /// Raises if a (width, height) is outside the sizes the model supports.
    // ref: pipeline_ideogram4_6.py:322-337 (`_check_image_size`)
    public static func checkImageSize(_ name: String, width: Int, height: Int, limits: Ideogram46Limits = .default) throws {
        if min(width, height) < limits.minImageSide
            || max(width, height) > limits.maxImageSide
            || width * height > limits.maxImagePixels
            || Double(max(width, height)) > limits.maxAspectRatio * Double(min(width, height))
        {
            throw Ideogram46Error.invalidSize(
                "\(name) is \(width)x\(height) (width x height), outside the sizes the model supports: each side from "
                    + "\(limits.minImageSide) to \(limits.maxImageSide) pixels, at most \(limits.maxImagePixels) pixels in total "
                    + "and an aspect ratio of at most \(Self.g(limits.maxAspectRatio)):1"
            )
        }
    }

    private static func g(_ v: Double) -> String { v == v.rounded() ? String(Int(v)) : String(v) }

    /// Snaps a reference image's (width, height) to the reference token grid: both sides become multiples of 32.
    // ref: pipeline_ideogram4_6.py:340-356 (`_snap_reference_size`)
    public static func snapReferenceSize(width: Int, height: Int, limits: Ideogram46Limits = .default) -> (width: Int, height: Int) {
        let per = limits.referencePixelsPerToken
        // `min(1.0, (max_reference_pixels / float(width * height)) ** 0.5)`
        let scale = min(1.0, (Double(limits.maxReferencePixels) / Double(width * height)).squareRoot())
        let newW = max(per, Int(Double(width) * scale) / per * per)  // int() truncates toward zero
        let newH = max(per, Int(Double(height) * scale) / per * per)
        return (newW, newH)
    }

    /// The (width, height) every prompt's first reference image has; used as the output size when the caller gives none.
    // ref: pipeline_ideogram4_6.py:359-375 (`_size_from_references`)
    public static func sizeFromReferences(_ firstSizes: [(width: Int, height: Int)]) throws -> (width: Int, height: Int) {
        guard !firstSizes.isEmpty else {
            throw Ideogram46Error.sizeRequired("height and width are required for prompts without reference images")
        }
        let distinct = Set(firstSizes.map { [$0.width, $0.height] })
        if distinct.count > 1 {
            throw Ideogram46Error.sizeRequired(
                "height and width are required when the prompts' first reference images differ in size: \(distinct.sorted { $0.lexicographicallyPrecedes($1) })"
            )
        }
        return firstSizes[0]
    }

    /// Checks one prompt's reference images (original sizes); returns their sizes snapped to the token grid, and the token count.
    // ref: pipeline_ideogram4_6.py:378-393 (`_check_reference_sizes`)
    @discardableResult
    public static func checkReferenceSizes(
        _ sizes: [(width: Int, height: Int)],
        limits: Ideogram46Limits = .default
    ) throws -> (snapped: [(width: Int, height: Int)], tokens: Int) {
        let per = limits.referencePixelsPerToken
        let snapped = sizes.map { snapReferenceSize(width: $0.width, height: $0.height, limits: limits) }
        for (i, (orig, snap)) in zip(sizes, snapped).enumerated() {
            try checkImageSize("reference image \(i) (\(orig.width)x\(orig.height) before resizing)", width: snap.width, height: snap.height, limits: limits)
        }
        let tokens = snapped.reduce(0) { $0 + ($1.width / per) * ($1.height / per) }
        if tokens > limits.maxReferenceTokens {
            throw Ideogram46Error.referenceBudget(
                count: sizes.count, tokens: tokens, sizes: snapped.map { [$0.width, $0.height] }, max: limits.maxReferenceTokens
            )
        }
        return (snapped, tokens)
    }

    /// Checks the output size and the reference images' sizes without loading the model. Returns the (width, height) the image is generated at.
    // ref: pipeline_ideogram4_6.py:396-424 (`check_sizes`)
    @discardableResult
    public static func checkSizes(
        references: [(width: Int, height: Int)],
        width: Int?,
        height: Int?,
        limits: Ideogram46Limits = .default
    ) throws -> (width: Int, height: Int) {
        if (width == nil) != (height == nil) {
            throw Ideogram46Error.sizeRequired("pass both height and width, or neither")
        }
        var w: Int
        var h: Int
        if let width, let height {
            w = width
            h = height
        } else {
            let first = try sizeFromReferences(references.isEmpty ? [] : [references[0]])
            let snapped = snapReferenceSize(width: first.width, height: first.height, limits: limits)
            w = snapped.width
            h = snapped.height
        }
        let per = limits.outputPixelsPerToken
        if h % per != 0 || w % per != 0 {
            throw Ideogram46Error.notMultiple(width: w, height: h, step: per)
        }
        try checkImageSize("the output image", width: w, height: h, limits: limits)
        if !references.isEmpty { try checkReferenceSizes(references, limits: limits) }
        return (w, h)
    }
}

// MARK: - Sampler preset and timesteps

/// `V4_6_TURBO_12`: the only preset, CFG-free.
// ref: sampler_configs.py:7-12; scheduler.py:`CfgFreeSamplerParameters` (num_steps 12, mu 1.25, std 2.25, alpha 0.25).
public struct Ideogram46SamplerPreset: Sendable, Equatable {
    public let name: String
    public let numSteps: Int
    public let mu: Double
    public let std: Double
    public let alpha: Double

    public static let v46Turbo12 = Ideogram46SamplerPreset(name: "V4_6_TURBO_12", numSteps: 12, mu: 1.25, std: 2.25, alpha: 0.25)

    public static let defaultName = "V4_6_TURBO_12"

    public static func named(_ name: String?) throws -> Ideogram46SamplerPreset {
        let key = (name ?? defaultName).trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        switch key {
        case "V4_6_TURBO_12": return .v46Turbo12
        default: throw Ideogram46Error.unknownPreset(name ?? "")
        }
    }
}

public enum Ideogram46Scheduler {
    /// `torch.linspace(0, 1, num_steps + 1, dtype=float32)`: the CPU kernel's float32 arithmetic
    /// (`start + step * i` for the first half, `end - step * (steps - i - 1)` for the second).
    // ref: scheduler.py:46-48 (`make_step_intervals`)
    public static func makeStepIntervals(numSteps: Int) throws -> [Float] {
        guard numSteps >= 1 else { throw Ideogram46Error.invalidNumSteps(numSteps) }
        let steps = numSteps + 1
        let start: Float = 0.0
        let end: Float = 1.0
        let step: Float = (end - start) / Float(steps - 1)
        let halfway = steps / 2
        return (0 ..< steps).map { i in
            i < halfway ? start + step * Float(i) : end - step * Float(steps - i - 1)
        }
    }

    /// `mean = known_mean + alpha * log(num_pixels / known_pixels)`, known resolution 512 x 512, then the logit-normal schedule.
    // ref: scheduler.py:29-43 (`get_schedule_for_resolution`)
    public static func schedule(height: Int, width: Int, mu: Double, std: Double, alpha: Double) -> IdeogramLogitNormalSchedule {
        let numPixels = Double(height * width)
        let knownPixels = Double(512 * 512)
        let mean = mu + alpha * Foundation.log(numPixels / knownPixels)
        return IdeogramLogitNormalSchedule(mean: mean, std: std)
    }

    /// `(t, s)` per Euler step, indexed by schedule index `i`: `t = schedule(intervals[i + 1])`, `s = schedule(intervals[i])`;
    /// the loop runs `i = num_steps - 1 ... 0`.
    // ref: pipeline_ideogram4_6.py:934-936
    public static func makeTimesteps(
        numSteps: Int,
        height: Int,
        width: Int,
        mu: Double,
        std: Double,
        alpha: Double
    ) throws -> (tValues: [Float], sValues: [Float]) {
        let schedule = schedule(height: height, width: width, mu: mu, std: std, alpha: alpha)
        let intervals = try makeStepIntervals(numSteps: numSteps)
        return (schedule(Array(intervals[1...])), schedule(Array(intervals[..<numSteps])))
    }
}
