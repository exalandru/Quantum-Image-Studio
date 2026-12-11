import AVFoundation
import CoreGraphics
import ImageIO
import QuantumStore
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

/// Wan 2.2 clip jobs through the queue and the engine host, against the fake engine (`wan22` of `FakeQISEngine`): the two mockup rows end to end, no GPU.
@MainActor
final class WanQueueTests: XCTestCase {
    struct Rig {
        let root: URL, paths: Paths, env: TestStoreEnv, queue: GenerationQueue, store: Store, requestLog: URL, project: Project
        func generateRequests() throws -> [[String: Any]] {
            guard let text = try? String(contentsOf: requestLog, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.filter { $0["cmd"] as? String == "generate" }
        }
    }

    private func fakeEngineURL() throws -> URL {
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        for u in [products.appendingPathComponent("FakeQISEngine"), products.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")]
        where FileManager.default.isExecutableFile(atPath: u.path) { return u }
        throw XCTSkip("FakeQISEngine binary not found")
    }

    private func makeRig(install: [String]) async throws -> Rig {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-wq-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let env = try await TestStoreEnv.make(includeWan: true)
        for id in install { try await env.install(id) }
        let log = root.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL,
                                                        environment: ["FAKE_ENGINE_MODE": "succeed", "FAKE_ENGINE_STEP_DELAY_MS": "1", "FAKE_ENGINE_LOG_FILE": log.path]))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source)
        try queue.start()
        let project = try store.createProject(title: "Wan")
        addTeardownBlock { await queue.shutdown(); await env.cleanUp(); try? FileManager.default.removeItem(at: root) }
        return Rig(root: root, paths: paths, env: env, queue: queue, store: store, requestLog: log, project: project)
    }

    private func makeFrame(_ rig: Rig) throws -> String {
        try rig.paths.ensureDirectories()
        var px = [UInt8](repeating: 120, count: 16 * 16 * 4)
        let ctx = try XCTUnwrap(CGContext(data: &px, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 64, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return try ContextInputs.store(png: out as Data, in: rig.paths)
    }

    private func generation(_ rig: Rig, model: String, id: String, first: String?, duration: Int = 3, n: Int = 1) throws -> Generation {
        var c = VideoComposerState(prompt: "A red fox in snow", durationSeconds: duration, clipCount: n, firstFrame: first, seed: 11)
        c.select(model: model)
        return try c.makeGeneration(projectID: rig.project.id, id: id, createdAt: 1)
    }

    func testTI2VTextClipRunsEndToEndAsASilentClipWithTheSpecStepsOnTheWire() async throws {
        let rig = try await makeRig(install: [VideoCatalogue.wanTI2VStoreModelID])
        try rig.queue.enqueue(try generation(rig, model: VideoCatalogue.wanTI2VStoreModelID, id: "t1", first: nil, duration: 5, n: 2))
        await rig.queue.waitUntilIdle()
        let req = try XCTUnwrap(rig.generateRequests().first)
        XCTAssertEqual(req["family"] as? String, "wan22")
        XCTAssertEqual(req["steps"] as? Int, 30); XCTAssertEqual(req["frames"] as? Int, 121); XCTAssertEqual(req["fps"] as? Int, 24)
        XCTAssertEqual(req["width"] as? Int, 1248); XCTAssertEqual(req["height"] as? Int, 704)
        for k in ["audio", "lastFrame", "videoDecoder", "lightning", "firstFrame"] { XCTAssertNil(req[k], k) }
        XCTAssertEqual((req["clips"] as? [[String: Any]])?.count, 2)
        let g = try XCTUnwrap(rig.store.getGeneration(id: "t1"))
        XCTAssertEqual(g.status, .completed, g.error ?? "")
        XCTAssertEqual(g.kind, "txt2vid")
        XCTAssertEqual(g.clips.count, 2)
        for clip in g.clips {
            XCTAssertFalse(clip.hasAudio)
            XCTAssertEqual(clip.duration ?? 0, 121.0 / 24, accuracy: 1e-9)
            let sound = try await AVURLAsset(url: rig.paths.clipURL(clip.filename)).loadTracks(withMediaType: .audio)
            XCTAssertTrue(sound.isEmpty)
        }
    }

    func testI2VLightningClipSendsTheFirstFrameAndLightningAndFourSteps() async throws {
        let rig = try await makeRig(install: [VideoCatalogue.wanI2VStoreModelID])
        let first = try makeFrame(rig)
        try rig.queue.enqueue(try generation(rig, model: VideoCatalogue.wanI2VStoreModelID, id: "i1", first: first, duration: 5))
        await rig.queue.waitUntilIdle()
        let req = try XCTUnwrap(rig.generateRequests().first)
        XCTAssertEqual(req["family"] as? String, "wan22")
        XCTAssertEqual(req["lightning"] as? Bool, true); XCTAssertNil(req["steps"])
        XCTAssertEqual(req["firstFrame"] as? String, rig.paths.imageURL(first).path)
        XCTAssertEqual(req["width"] as? Int, 1280); XCTAssertEqual(req["height"] as? Int, 720)
        XCTAssertEqual(req["frames"] as? Int, 81); XCTAssertEqual(req["fps"] as? Int, 16)
        let g = try XCTUnwrap(rig.store.getGeneration(id: "i1"))
        XCTAssertEqual(g.status, .completed, g.error ?? "")
        XCTAssertEqual(g.kind, "img2vid"); XCTAssertEqual(g.steps, 4)
        XCTAssertEqual(g.clips.first?.duration ?? 0, 81.0 / 16, accuracy: 1e-9)
        let weights = try XCTUnwrap((req["weights"] as? [String: Any])?["models"] as? [[String: Any]])
        let files = try XCTUnwrap(weights.first?["files"] as? [String: Any])
        XCTAssertTrue(files.keys.contains("lora_high_noise/model.safetensors") && files.keys.contains("transformer_low_noise/model-00001.safetensors"))
    }

    func testAnUninstalledWanModelFailsWithAPlainReasonAndTheEngineIsNeverCalled() async throws {
        let rig = try await makeRig(install: [])
        try rig.queue.enqueue(try generation(rig, model: VideoCatalogue.wanTI2VStoreModelID, id: "n1", first: nil))
        await rig.queue.waitUntilIdle()
        let g = try XCTUnwrap(rig.store.getGeneration(id: "n1"))
        XCTAssertEqual(g.status, .failed)
        XCTAssertTrue((g.error ?? "").contains("Wan 2.2 · TI2V-5B is not installed"), g.error ?? "")
        XCTAssertTrue(try rig.generateRequests().isEmpty)
    }
}
