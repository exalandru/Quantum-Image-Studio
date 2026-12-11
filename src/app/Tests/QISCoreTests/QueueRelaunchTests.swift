import Foundation
import XCTest
@testable import QISCore

/// The queue survives a relaunch: waiting jobs come back in order with the queue paused, the job that was running waits again
/// at the head, nothing is failed for the relaunch alone. "Relaunch" = new `Store`, `GenerationQueue` and `EngineHost` objects
/// over the same files.
@MainActor
final class QueueRelaunchTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-relaunch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func fakeEngineURL() throws -> URL {
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        for dir in [products, products.deletingLastPathComponent()] {
            let exe = dir.appendingPathComponent("FakeQISEngine")
            if FileManager.default.isExecutableFile(atPath: exe.path) { return exe }
        }
        throw XCTSkip("FakeQISEngine binary not found")
    }

    func testRelaunchRestoresTheQueuePausedAndResumingRunsTheRestoredHeadFirst() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()

        // The previous session left these rows.
        var ids: [String: String] = [:]
        do {
            let store = try Store(paths: paths)
            let project = try store.createProject(title: "Last session")
            func add(_ name: String, model: String = "krea-2-turbo", kind: String = "txt2img", createdAt: Double) throws -> Generation {
                let g = try store.appendGeneration(
                    projectID: project.id, prompt: name, modelID: model, kind: kind, n: 1, width: 512, height: 512, steps: 2,
                    seeds: [1], createdAt: createdAt)
                ids[name] = g.id
                return g
            }
            let done = try add("done", createdAt: 1)
            try store.transitionGeneration(id: done.id, to: .running)
            try store.transitionGeneration(id: done.id, to: .completed)
            let failed = try add("failed", createdAt: 2)
            try store.transitionGeneration(id: failed.id, to: .running)
            try store.transitionGeneration(id: failed.id, to: .failed, error: "boom")
            let running = try add("was running", createdAt: 3)
            try store.transitionGeneration(id: running.id, to: .running)
            _ = try add("waiting one", createdAt: 4)
            _ = try add("legacy upscale", kind: "upscale", createdAt: 5)
            _ = try add("waiting missing model", model: "qwen-image-2.1", createdAt: 6)
            _ = try add("waiting two", createdAt: 7)
        }

        // Relaunch.
        let log = root.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(), logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_MODE": "succeed", "FAKE_ENGINE_STEPS": "2", "FAKE_ENGINE_STEP_DELAY_MS": "3", "FAKE_ENGINE_LOG_FILE": log.path]))
        env.source.bind(engine: host)
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        XCTAssertFalse(queue.isPaused)
        let restored = try queue.start()
        XCTAssertEqual(restored, Store.QueueRestoration(waiting: 4, legacyFailed: 1))
        await queue.waitUntilIdle()

        func generation(_ name: String) throws -> Generation { try XCTUnwrap(store.getGeneration(id: XCTUnwrap(ids[name]))) }
        XCTAssertTrue(queue.isPaused)
        XCTAssertTrue(try Settings.load(from: paths.settingsURL).queuePaused, "paused the way a user pause is persisted")
        XCTAssertEqual(try generation("done").status, .completed)
        XCTAssertEqual(try generation("failed").status, .failed)
        XCTAssertEqual(try generation("failed").error, "boom")
        XCTAssertEqual(try generation("legacy upscale").status, .failed)
        XCTAssertEqual(try generation("legacy upscale").error, "Upscaling moved to Quantum Upscaler")
        for name in ["was running", "waiting one", "waiting missing model", "waiting two"] {
            XCTAssertEqual(try generation(name).status, .queued, name)
            XCTAssertNil(try generation(name).error, name)
        }
        XCTAssertEqual(
            try store.listActiveGenerations().map(\.prompt), ["was running", "waiting one", "waiting missing model", "waiting two"],
            "the job that was running is at the head, the rest in their order")
        XCTAssertEqual(host.starts, 0, "nothing runs while the queue is paused")

        // The user resumes: the restored head job runs first against the engine; the missing model fails only when started.
        try queue.resume()
        await queue.waitUntilIdle()
        XCTAssertEqual(try generation("was running").status, .completed)
        XCTAssertEqual(try generation("waiting one").status, .completed)
        XCTAssertEqual(try generation("waiting two").status, .completed)
        let missing = try generation("waiting missing model")
        XCTAssertEqual(missing.status, .failed)
        XCTAssertTrue(missing.error?.contains("is not installed") == true, "the existing 'model missing' message: \(missing.error ?? "nil")")
        let prompts: [String] = (try String(contentsOf: log, encoding: .utf8)).split(separator: "\n").compactMap { line in
            guard let obj = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any], obj["cmd"] as? String == "generate" else { return nil }
            return obj["prompt"] as? String
        }
        XCTAssertEqual(prompts, ["was running", "waiting one", "waiting two"])
        await queue.shutdown()
    }

    func testRelaunchWithAnEmptyQueueLeavesThePauseStateAlone() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL))
        let queue = GenerationQueue.unfiltered(store: try Store(paths: paths), engine: host, models: env.source, paths: paths)
        let restored = try queue.start()
        XCTAssertEqual(restored, Store.QueueRestoration(waiting: 0, legacyFailed: 0))
        XCTAssertFalse(queue.isPaused)
        await queue.shutdown()
    }
}
