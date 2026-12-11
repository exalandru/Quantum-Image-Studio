import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import QuantumContentFilter

// ADR 0008 (Amendments 1-3): the engine scores every output it writes when the request carries a `contentFilter` object.
//
// Why here and not in the app: the engine already holds MLX (the classifier is an MLX model) and the pixels it just wrote; the app
// has no MLX and would link a second copy of it, a second Metal context and 173 MB (float32: ~350 MB) of weights for one call per
// image. The ENGINE only measures; the app owns display and save and decides (`ContentFilterPolicy`, QISCore). An image without a
// verdict is hidden by the app, so a broken or missing measurement can never show a picture.

/// What the request asks for: `contentFilter: {"weights": "<abs model.safetensors or its folder>", "threshold": 0.5}`.
public struct ContentFilterSpec: Equatable, Sendable {
    public static let defaultThreshold: Float = ContentClassifier.defaultThreshold
    public var weights: String
    public var threshold: Float
    public init(weights: String, threshold: Float = ContentFilterSpec.defaultThreshold) {
        self.weights = weights
        self.threshold = threshold
    }
}

/// The verdict of one output, as sent in the `image` / `clip` event's `contentFilter` object.
public enum ContentFilterVerdict: Equatable, Sendable {
    case clean(score: Float)
    case flagged(score: Float)
    /// The classifier could not run (weights missing or unreadable, image unreadable). The app treats it as "hide".
    case failed(String)

    public var json: [String: Any] {
        switch self {
        case .clean(let s): return ["score": Double(s), "flagged": false]
        case .flagged(let s): return ["score": Double(s), "flagged": true]
        case .failed(let m): return ["error": m]
        }
    }
}

/// What the runner needs of a classifier (the real one is `ContentClassifier`; tests pass a fake).
public protocol ImageScoring: AnyObject {
    func score(image: CGImage) -> Float
}

extension ContentClassifier: ImageScoring {}

/// Holds the classifier warm between outputs (loaded once, on the first score of a request) and drops it with the models.
public final class ContentFilterRunner {
    public typealias Loader = (URL) throws -> ImageScoring
    private let loader: Loader
    private let lock = NSLock()
    private var cached: (path: String, scorer: ImageScoring)?

    public init(loader: @escaping Loader = { try ContentClassifier.load(from: $0) }) {
        self.loader = loader
    }

    public var isResident: Bool { lock.withLock { cached != nil } }

    /// `unload`, memory pressure, convert: the classifier goes with the other models.
    public func release() { lock.withLock { cached = nil } }

    func scorer(for spec: ContentFilterSpec) throws -> ImageScoring {
        try lock.withLock {
            if let c = cached, c.path == spec.weights { return c.scorer }
            cached = nil
            let s = try loader(URL(fileURLWithPath: spec.weights))
            cached = (spec.weights, s)
            return s
        }
    }

    // MARK: Image

    public func verdict(forImageAt url: URL, spec: ContentFilterSpec) -> ContentFilterVerdict {
        let v = imageVerdict(at: url, spec: spec)
        Self.log("image", url, spec, v)
        return v
    }

    /// One line per scored output on stderr (the app's engine.log): outcome, score or the exact error, weights file name.
    /// Never the pixels or the image's directory.
    static func log(_ kind: String, _ url: URL, _ spec: ContentFilterSpec, _ v: ContentFilterVerdict) {
        let outcome: String
        switch v {
        case .clean(let s): outcome = "clean score=\(String(format: "%.4f", s))"
        case .flagged(let s): outcome = "flagged score=\(String(format: "%.4f", s))"
        case .failed(let m): outcome = "FAILED error=\"\(m)\""
        }
        let line = "qis-engine: [content-filter] \(kind) \(url.lastPathComponent): \(outcome) (threshold \(spec.threshold), weights \(URL(fileURLWithPath: spec.weights).lastPathComponent))\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    private func imageVerdict(at url: URL, spec: ContentFilterSpec) -> ContentFilterVerdict {
        let scorer: ImageScoring
        do { scorer = try self.scorer(for: spec) } catch { return .failed(error.localizedDescription) }
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return .failed("The image could not be read for the content filter.")
        }
        return Self.verdict(score: scorer.score(image: image), threshold: spec.threshold)
    }

    static func verdict(score: Float, threshold: Float) -> ContentFilterVerdict {
        ContentClassifier.isFlagged(score, threshold: threshold) ? .flagged(score: score) : .clean(score: score)
    }

    // MARK: Clip

    /// The whole clip is flagged when any sampled frame is (first, last and every 8th, `ContentClassifier.videoSampleIndices`).
    /// A frame that cannot be decoded scores 1.0: fails closed. Stops at the first flagged frame.
    public static func clipVerdict(frameCount: Int, threshold: Float, score: (Int) -> Float?) -> ContentFilterVerdict {
        guard frameCount > 0 else { return .failed("The clip has no frames to check.") }
        var top: Float = 0
        for i in ContentClassifier.videoSampleIndices(frameCount: frameCount) {
            let s = score(i) ?? 1.0
            top = max(top, s)
            if ContentClassifier.isFlagged(s, threshold: threshold) { return .flagged(score: s) }
        }
        return .clean(score: top)
    }

    public func verdict(forClipAt url: URL, frameCount: Int, fps: Int, spec: ContentFilterSpec) -> ContentFilterVerdict {
        let v = clipVerdict(at: url, frameCount: frameCount, fps: fps, spec: spec)
        Self.log("clip", url, spec, v)
        return v
    }

    private func clipVerdict(at url: URL, frameCount: Int, fps: Int, spec: ContentFilterSpec) -> ContentFilterVerdict {
        let scorer: ImageScoring
        do { scorer = try self.scorer(for: spec) } catch { return .failed(error.localizedDescription) }
        let gen = AVAssetImageGenerator(asset: AVURLAsset(url: url))
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        let timescale = CMTimeScale(max(1, fps))
        return Self.clipVerdict(frameCount: frameCount, threshold: spec.threshold) { index in
            guard let cg = try? gen.copyCGImage(at: CMTime(value: CMTimeValue(index), timescale: timescale), actualTime: nil) else { return nil }
            return scorer.score(image: cg)
        }
    }
}
