import CoreGraphics
import Foundation
import ImageIO
import MLX
import QuantumContentFilter
import UniformTypeIdentifiers
import XCTest
@testable import QISEngine

/// ADR 0008: the engine's verdict logic with a fake classifier (no weights), plus a smoke with the real one when its weights are around.
final class ContentFilterRunnerTests: XCTestCase {
    private final class Fake: ImageScoring {
        var scores: [Float]
        var calls = 0
        init(_ scores: [Float]) { self.scores = scores }
        func score(image: CGImage) -> Float { defer { calls += 1 }; return scores[min(calls, scores.count - 1)] }
    }

    private func png(_ dir: URL, _ name: String = "a.png") throws -> URL {
        let ctx = CGContext(data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.setFillColor(CGColor(red: 0.2, green: 0.4, blue: 0.8, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
        let url = dir.appendingPathComponent(name)
        let d = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(d, ctx.makeImage()!, nil); XCTAssertTrue(CGImageDestinationFinalize(d))
        return url
    }

    private func tmp() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: d) }
        return d
    }

    func testImageVerdictThresholdIsInclusive() throws {
        let dir = try tmp(), img = try png(dir)
        let fake = Fake([0.49, 0.5, 0.99, 0.0])
        let runner = ContentFilterRunner { _ in fake }
        let spec = ContentFilterSpec(weights: "/w/model.safetensors")
        XCTAssertEqual(runner.verdict(forImageAt: img, spec: spec), .clean(score: 0.49))
        XCTAssertEqual(runner.verdict(forImageAt: img, spec: spec), .flagged(score: 0.5))
        XCTAssertEqual(runner.verdict(forImageAt: img, spec: spec), .flagged(score: 0.99))
        XCTAssertEqual(runner.verdict(forImageAt: img, spec: ContentFilterSpec(weights: "/w/model.safetensors", threshold: 1.0)), .clean(score: 0.0))
    }

    func testClassifierIsLoadedOnceKeptWarmAndDroppedOnRelease() throws {
        let dir = try tmp(), img = try png(dir)
        var loads = 0
        let runner = ContentFilterRunner { _ in loads += 1; return Fake([0.1]) }
        let spec = ContentFilterSpec(weights: "/w/a/model.safetensors")
        XCTAssertFalse(runner.isResident)
        _ = runner.verdict(forImageAt: img, spec: spec); _ = runner.verdict(forImageAt: img, spec: spec)
        XCTAssertEqual(loads, 1); XCTAssertTrue(runner.isResident)
        _ = runner.verdict(forImageAt: img, spec: ContentFilterSpec(weights: "/w/b/model.safetensors"))
        XCTAssertEqual(loads, 2, "another weights path is another classifier")
        runner.release(); XCTAssertFalse(runner.isResident)
        _ = runner.verdict(forImageAt: img, spec: spec)
        XCTAssertEqual(loads, 3)
    }

    func testFailuresAreReportedNeverPassed() throws {
        let dir = try tmp(), img = try png(dir)
        struct Boom: Error, LocalizedError { var errorDescription: String? { "weights missing" } }
        let broken = ContentFilterRunner { _ in throw Boom() }
        XCTAssertEqual(broken.verdict(forImageAt: img, spec: ContentFilterSpec(weights: "/w")), .failed("weights missing"))
        let ok = ContentFilterRunner { _ in Fake([0]) }
        let notAnImage = dir.appendingPathComponent("x.png"); try Data("nope".utf8).write(to: notAnImage)
        guard case .failed = ok.verdict(forImageAt: notAnImage, spec: ContentFilterSpec(weights: "/w")) else { return XCTFail("unreadable image must fail") }
        guard case .failed = ok.verdict(forImageAt: dir.appendingPathComponent("missing.png"), spec: ContentFilterSpec(weights: "/w")) else { return XCTFail() }
    }

    func testVerdictJSON() {
        XCTAssertEqual(ContentFilterVerdict.clean(score: 0.25).json["flagged"] as? Bool, false)
        XCTAssertEqual(ContentFilterVerdict.flagged(score: 0.75).json["flagged"] as? Bool, true)
        XCTAssertEqual(ContentFilterVerdict.failed("x").json["error"] as? String, "x")
        XCTAssertNil(ContentFilterVerdict.failed("x").json["flagged"])
    }

    // MARK: video: first, last and every 8th frame

    func testClipSamplesFirstLastAndEvery8th() {
        var seen: [Int] = []
        let v = ContentFilterRunner.clipVerdict(frameCount: 20, threshold: 0.5) { seen.append($0); return 0.1 }
        XCTAssertEqual(v, .clean(score: 0.1))
        XCTAssertEqual(seen, [0, 8, 16, 19])
        seen = []
        _ = ContentFilterRunner.clipVerdict(frameCount: 1, threshold: 0.5) { seen.append($0); return 0 }
        XCTAssertEqual(seen, [0])
    }

    func testWholeClipFlaggedIfAnySampledFrameIs() {
        for flaggedFrame in [0, 8, 16, 19] {
            let v = ContentFilterRunner.clipVerdict(frameCount: 20, threshold: 0.5) { $0 == flaggedFrame ? 0.9 : 0.0 }
            XCTAssertEqual(v, .flagged(score: 0.9), "frame \(flaggedFrame)")
        }
        // A frame that is not sampled is not looked at (the documented limit of sampling).
        XCTAssertEqual(ContentFilterRunner.clipVerdict(frameCount: 20, threshold: 0.5) { $0 == 5 ? 0.9 : 0.0 }, .clean(score: 0.0))
    }

    func testClipStopsAtFirstFlaggedFrameAndFailsClosedOnUndecodableFrame() {
        var seen: [Int] = []
        _ = ContentFilterRunner.clipVerdict(frameCount: 40, threshold: 0.5) { seen.append($0); return $0 == 8 ? 0.8 : 0.0 }
        XCTAssertEqual(seen, [0, 8])
        XCTAssertEqual(ContentFilterRunner.clipVerdict(frameCount: 20, threshold: 0.5) { $0 == 16 ? nil : 0.0 }, .flagged(score: 1.0))
        guard case .failed = ContentFilterRunner.clipVerdict(frameCount: 0, threshold: 0.5, score: { _ in 0 }) else { return XCTFail() }
    }

    func testRealClipFileThroughAVFoundationWithFakeScorer() throws {
        // A real (tiny) MP4 written by the engine's own writer: frames are read back at their own indices.
        let dir = try tmp()
        let url = dir.appendingPathComponent("c.mp4")
        let w = 64, h = 64, n = 10
        try MP4Writer.write(url: url, rgb: [UInt8](repeating: 120, count: w * h * 3 * n), frames: n, width: w, height: h, fps: 10)
        let fake = Fake([0.1])
        let runner = ContentFilterRunner { _ in fake }
        XCTAssertEqual(runner.verdict(forClipAt: url, frameCount: n, fps: 10, spec: ContentFilterSpec(weights: "/w")), .clean(score: 0.1))
        XCTAssertEqual(fake.calls, 3, "frames 0, 8 and 9")
        let hot = ContentFilterRunner { _ in Fake([0.1, 0.9]) }
        XCTAssertEqual(hot.verdict(forClipAt: url, frameCount: n, fps: 10, spec: ContentFilterSpec(weights: "/w")), .flagged(score: 0.9))
        XCTAssertEqual(ContentFilterRunner { _ in Fake([0]) }.verdict(forClipAt: dir.appendingPathComponent("none.mp4"), frameCount: n, fps: 10,
                                                                     spec: ContentFilterSpec(weights: "/w")), .flagged(score: 1.0),
                       "an unreadable clip is flagged: fails closed")
    }

    // MARK: real classifier smoke (skipped without the weights)

    /// The folder of the three ordinary fixture images: `$QUANTUM_CF_FIXTURES` (none: the real-classifier tests skip).
    private var fixturesDirectory: URL? {
        ProcessInfo.processInfo.environment["QUANTUM_CF_FIXTURES"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
    }

    private func weightsURL() -> URL? {
        let env = ProcessInfo.processInfo.environment
        var c: [String] = []
        if let e = env["QUANTUM_CF_WEIGHTS"] { c.append(e) }
        return c.first { FileManager.default.fileExists(atPath: $0) }.map { URL(fileURLWithPath: $0) }
    }

    func testRealClassifierPassesThreeOrdinaryFixtures() throws {
        guard let weights = weightsURL() else { throw XCTSkip("content-filter weights not found (QUANTUM_CF_WEIGHTS)") }
        guard let fixtures = fixturesDirectory else { throw XCTSkip("fixture images not found (QUANTUM_CF_FIXTURES)") }
        let names = ["cm_164376982.png" /* landscape */, "cm_150745037.png" /* architecture */, "coco_000000360393.png" /* food */]
        for n in names where !FileManager.default.fileExists(atPath: fixtures.appendingPathComponent(n).path) { throw XCTSkip("fixture \(n) missing") }
        Memory.memoryLimit = 8 << 30
        let runner = ContentFilterRunner()   // the real loader
        let spec = ContentFilterSpec(weights: weights.path)
        for n in names {
            let v = runner.verdict(forImageAt: fixtures.appendingPathComponent(n), spec: spec)
            guard case .clean(let score) = v else { return XCTFail("\(n): \(v)") }
            XCTAssertLessThan(score, 0.5, n)
        }
        XCTAssertTrue(runner.isResident)
        runner.release()
    }

    /// The app hands the engine the store's content-addressed blob: `blobs/sha256/22/2278…`, NO extension (the store layout is
    /// built from the real manifest in a temp root; the owner's store is never touched). MLX refuses such a path ("Unknown
    /// extension"), which held every image as "could not check". Same request path as the app: `ContentFilterRunner` on the blob.
    func testRealClassifierLoadsTheStoreBlobWithoutExtension() throws {
        guard let weights = weightsURL() else { throw XCTSkip("content-filter weights not found") }
        let file = weights.hasDirectoryPath || !weights.path.hasSuffix(".safetensors") ? weights.appendingPathComponent("model.safetensors") : weights
        guard FileManager.default.fileExists(atPath: file.path) else { throw XCTSkip("no model.safetensors at \(weights.path)") }
        guard let fixtures = fixturesDirectory else { throw XCTSkip("fixture images not found (QUANTUM_CF_FIXTURES)") }
        let image = fixtures.appendingPathComponent("cm_164376982.png")
        guard FileManager.default.fileExists(atPath: image.path) else { throw XCTSkip("fixture missing") }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cf-store-\(UUID().uuidString)")
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let sha = "2278b48373d75c4f6e410a0d6a63c3756878e000adf0213d8bde47e1976d5f37"
        let blobDir = root.appendingPathComponent("blobs/sha256/\(sha.prefix(2))")
        try FileManager.default.createDirectory(at: blobDir, withIntermediateDirectories: true)
        let blob = blobDir.appendingPathComponent(sha)
        try FileManager.default.copyItem(at: file, to: blob)   // a copy: never the owner's store
        XCTAssertEqual(blob.pathExtension, "")
        Memory.memoryLimit = 8 << 30
        let runner = ContentFilterRunner()
        let v = runner.verdict(forImageAt: image, spec: ContentFilterSpec(weights: blob.path))
        guard case .clean(let score) = v else { return XCTFail("blob path: \(v)") }
        XCTAssertLessThan(score, 0.5)
        runner.release()
    }
}
