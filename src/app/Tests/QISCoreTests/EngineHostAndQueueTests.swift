import CoreGraphics
import CryptoKit
import ImageIO
import XCTest
@testable import QISCore

final class EngineHostAndQueueTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-eq") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func fakeEngineURL() throws -> URL {
        // SwiftPM places built executables alongside the test bundle in the products directory.
        let bundleURL = Bundle(for: Self.self).bundleURL
        let productsDir = bundleURL.deletingLastPathComponent()
        let direct = productsDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) {
            return direct
        }
        // Fallback: search up one level for Debug/FakeQISEngine
        let alt = productsDir.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: alt.path) {
            return alt
        }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    /// Populates a synthetic converted model directory for Krea 2 Turbo so WeightsResolver passes.
    private func populateFakeKrea2Weights(in modelsDir: URL) throws {
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let dir = WeightsResolver.convertedDirectory(for: krea, bits: 8, in: modelsDir)
        let fm = FileManager.default
        let payload = Data([0x01, 0x02, 0x03, 0x04])
        let weightURL = dir.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        try fm.createDirectory(at: weightURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try payload.write(to: weightURL)
        let sha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manifest = QISModelManifest(
            family: krea.family.rawValue,
            modelId: krea.id,
            bits: 8,
            components: [
                "transformer": QISComponentManifest(
                    quantized: true,
                    bits: 8,
                    groupSize: 64,
                    files: [QISManifestFile(path: "transformer/diffusion_pytorch_model.safetensors", bytes: Int64(payload.count), sha256: sha)],
                    totalBytes: Int64(payload.count)
                ),
            ]
        )
        let data = try JSONEncoder().encode(manifest)
        try data.write(to: dir.appendingPathComponent(QISModelManifest.filename))
    }

    // MARK: - Protocol Event Parser

    func testEventParserCoversEveryProtocolEvent() {
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"ready","protocol":1,"pid":1234,"families":["krea2","ideogram4","h3image"]}"#),
            .ready(protocolVersion: 1, pid: 1234, families: ["krea2", "ideogram4", "h3image"])
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"loading","id":"g1","component":"text_encoder"}"#),
            .loading(id: "g1", component: .textEncoder)
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"loaded","id":"g1","component":"transformer","seconds":1.5}"#),
            .loaded(id: "g1", component: .transformer, seconds: 1.5)
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"stage","id":"g1","stage":"denoise"}"#),
            .stage(id: "g1", stage: .denoise)
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"step","id":"g1","image":1,"step":3,"steps":8,"seconds":0.42}"#),
            .step(id: "g1", image: 1, step: 3, steps: 8, seconds: 0.42)
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"image","id":"g1","image":0,"seed":999,"out":"/tmp/a.png","seconds":2.1}"#),
            .image(id: "g1", image: 0, seed: 999, out: "/tmp/a.png", seconds: 2.1)
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"done","id":"g1","width":512,"height":512,"seconds":5.5,"peakMemoryGB":32.4}"#),
            .done(id: "g1", width: 512, height: 512, seconds: 5.5, peakMemoryGB: 32.4)
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"cancelled","id":"g1","completed":[0]}"#),
            .cancelled(id: "g1", completed: [0])
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"error","id":"g1","code":"busy","message":"engine is busy","completed":[]}"#),
            .error(id: "g1", code: .busy, message: "engine is busy", completed: [])
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"error","code":"invalid","message":"bad json"}"#),
            .error(id: nil, code: .invalid, message: "bad json", completed: [])
        )
        XCTAssertEqual(
            EngineEventParser.parse(#"{"event":"unloaded"}"#),
            .unloaded
        )
        XCTAssertNil(EngineEventParser.parse("not json"))
    }

    // MARK: - Happy Path, Batch = 1 Request, Thumbnails, Progress, Serialisation

    func testQueueHappyPathBatchSingleRequestThumbnailsAndProgress() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        try populateFakeKrea2Weights(in: modelsDir)
        try Settings(modelsDirectory: modelsDir.path).save(to: paths.settingsURL)

        let reqLog = root.appendingPathComponent("requests.jsonl")
        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_MODE": "succeed",
                "FAKE_ENGINE_STEP_DELAY_MS": "5",
                "FAKE_ENGINE_LOG_FILE": reqLog.path,
            ]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)

        let progressLock = NSLock()
        var observedProgress: [QueueProgress] = []
        queue.addProgressObserver { p in
            if let p {
                progressLock.lock()
                observedProgress.append(p)
                progressLock.unlock()
            }
        }

        try queue.start()
        let project = try store.createProject(title: "Happy Path")

        // Enqueue 2 jobs concurrently (n=1 and n=2) to verify FIFO serialisation (never busy) and single-request batch.
        let g1 = try store.appendGeneration(
            projectID: project.id,
            prompt: "a lighthouse",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 3,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [100],
            createdAt: 10
        )
        let g2 = try store.appendGeneration(
            projectID: project.id,
            prompt: "two boats",
            modelID: "krea-2-turbo",
            n: 2,
            width: 512,
            height: 512,
            steps: 3,
            params: GenerationParams(sampler: "euler"),
            seeds: [200],
            createdAt: 20
        )

        try queue.enqueue(g1)
        try queue.enqueue(g2)
        await queue.waitUntilIdle()

        // Process started exactly once
        XCTAssertEqual(host.starts, 1)

        // Exactly 2 generate requests sent (n=2 was ONE request, not two)
        let logLines = try String(contentsOf: reqLog, encoding: .utf8)
            .split(separator: "\n")
            .map(String.init)
        XCTAssertEqual(logLines.count, 2)

        let done1 = try XCTUnwrap(store.getGeneration(id: g1.id))
        let done2 = try XCTUnwrap(store.getGeneration(id: g2.id))
        XCTAssertEqual(done1.status, .completed)
        XCTAssertEqual(done1.seeds, [100])
        XCTAssertEqual(done1.images.count, 1)
        XCTAssertEqual(done1.images[0].seed, 100)

        XCTAssertEqual(done2.status, .completed)
        XCTAssertEqual(done2.seeds, [200, 201])
        XCTAssertEqual(done2.images.count, 2)
        XCTAssertEqual(done2.images.map(\.seed), [200, 201])

        // Images and JPEG thumbnails exist on disk
        for img in done1.images + done2.images {
            let imgURL = paths.imageURL(img.filename)
            let thumbURL = paths.thumbnailURL(img.filename)
            XCTAssertTrue(FileManager.default.fileExists(atPath: imgURL.path))
            XCTAssertTrue(FileManager.default.fileExists(atPath: thumbURL.path))
            XCTAssertTrue(thumbURL.lastPathComponent.hasSuffix(".jpg"))
            let src = CGImageSourceCreateWithURL(thumbURL as CFURL, nil)
            XCTAssertNotNil(src)
        }

        // Stderr was appended to logs/engine.log
        let engineLog = try String(contentsOf: paths.engineLogURL, encoding: .utf8)
        XCTAssertTrue(engineLog.contains("fake-engine: started"))

        // Progress observer saw loading, stage, step, and ETA
        let snap = progressLock.withLock { observedProgress }
        XCTAssertTrue(snap.contains { $0.loadingComponent == .textEncoder })
        XCTAssertTrue(snap.contains { $0.stage == .denoise && $0.step == 3 && $0.etaSeconds != nil })

        await queue.shutdown()
    }

    // MARK: - Cancel Queued and Cancel Running

    func testCancelQueuedAndCancelRunningKeepsCompletedBatchImages() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        try populateFakeKrea2Weights(in: modelsDir)
        try Settings(modelsDirectory: modelsDir.path).save(to: paths.settingsURL)

        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_MODE": "succeed",
                "FAKE_ENGINE_STEP_DELAY_MS": "40",
            ]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)

        let enteredSecondImage = expectation(description: "entered image index 1")
        enteredSecondImage.assertForOverFulfill = false

        var runningJobID = ""
        queue.addProgressObserver { p in
            guard let p, p.generationID == runningJobID else { return }
            if p.imageIndex == 1 && p.step >= 1 {
                enteredSecondImage.fulfill()
            }
        }

        try queue.start()
        let project = try store.createProject(title: "Cancel Test")

        let gRunning = try store.appendGeneration(
            projectID: project.id,
            prompt: "batch of 3",
            modelID: "krea-2-turbo",
            n: 3,
            width: 512,
            height: 512,
            steps: 4,
            seeds: [10],
            createdAt: 10
        )
        runningJobID = gRunning.id

        let gQueued = try store.appendGeneration(
            projectID: project.id,
            prompt: "cancel before start",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 2,
            seeds: [20],
            createdAt: 20
        )

        try queue.enqueue(gRunning)
        try queue.enqueue(gQueued)

        // Cancel the queued job immediately while gRunning is still running.
        try queue.cancel(id: gQueued.id)
        let queuedAfter = try XCTUnwrap(store.getGeneration(id: gQueued.id))
        XCTAssertEqual(queuedAfter.status, .cancelled)

        // Wait until gRunning has written image 0 and entered image 1, then cancel it.
        await fulfillment(of: [enteredSecondImage], timeout: 5.0)
        try queue.cancel(id: gRunning.id)
        await queue.waitUntilIdle()

        let runningAfter = try XCTUnwrap(store.getGeneration(id: gRunning.id))
        XCTAssertEqual(runningAfter.status, .cancelled)
        XCTAssertGreaterThanOrEqual(runningAfter.images.count, 1)
        XCTAssertLessThan(runningAfter.images.count, 3)
        // First image file remains on disk
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL(runningAfter.images[0].filename).path))

        await queue.shutdown()
    }

    // MARK: - Pause / Resume (Persisted in Settings)

    func testPauseLetsRunningFinishStartsNothingNewAndPersistsInSettings() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        try populateFakeKrea2Weights(in: modelsDir)
        try Settings(modelsDirectory: modelsDir.path).save(to: paths.settingsURL)

        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_MODE": "succeed", "FAKE_ENGINE_STEP_DELAY_MS": "30"]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)

        let firstStarted = expectation(description: "first job started")
        firstStarted.assertForOverFulfill = false
        queue.addProgressObserver { p in
            if p != nil { firstStarted.fulfill() }
        }

        try queue.start()
        let project = try store.createProject(title: "Pause Test")

        let g1 = try store.appendGeneration(
            projectID: project.id, prompt: "first", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 3, seeds: [1], createdAt: 10
        )
        let g2 = try store.appendGeneration(
            projectID: project.id, prompt: "second", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [2], createdAt: 20
        )

        try queue.enqueue(g1)
        try queue.enqueue(g2)

        await fulfillment(of: [firstStarted], timeout: 5.0)
        try queue.pause()

        // Persisted in Settings
        XCTAssertTrue(try Settings.load(from: paths.settingsURL).queuePaused)

        await queue.waitUntilIdle()

        // First finished, second stayed queued
        XCTAssertEqual(try store.getGeneration(id: g1.id)?.status, .completed)
        XCTAssertEqual(try store.getGeneration(id: g2.id)?.status, .queued)

        // A new Queue instance reads persisted paused state
        let queue2 = GenerationQueue(store: store, engine: host)
        XCTAssertTrue(queue2.isPaused)

        // Resume runs the second job and persists queuePaused = false
        try queue.resume()
        XCTAssertFalse(try Settings.load(from: paths.settingsURL).queuePaused)
        await queue.waitUntilIdle()

        XCTAssertEqual(try store.getGeneration(id: g2.id)?.status, .completed)
        await queue.shutdown()
    }

    // MARK: - Death Mid-Job & Lazy Respawn

    func testDeathMidJobFailsWithHonestLabelAndRespawnsOnNextJob() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let modelsDir = root.appendingPathComponent("models", isDirectory: true)
        try populateFakeKrea2Weights(in: modelsDir)
        try Settings(modelsDirectory: modelsDir.path).save(to: paths.settingsURL)

        let marker = root.appendingPathComponent("killed.marker")
        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_MODE": "sigkill_once",
                "FAKE_ENGINE_MARKER_FILE": marker.path,
                "FAKE_ENGINE_STEP_DELAY_MS": "5",
            ]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)
        try queue.start()

        let project = try store.createProject(title: "Respawn")
        let g1 = try store.appendGeneration(
            projectID: project.id, prompt: "dies", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [1], createdAt: 10
        )
        let g2 = try store.appendGeneration(
            projectID: project.id, prompt: "survives", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [2], createdAt: 20
        )

        try queue.enqueue(g1)
        try queue.enqueue(g2)
        await queue.waitUntilIdle()

        let r1 = try XCTUnwrap(store.getGeneration(id: g1.id))
        let r2 = try XCTUnwrap(store.getGeneration(id: g2.id))
        XCTAssertEqual(r1.status, .failed)
        XCTAssertEqual(r1.error, "The engine was killed by the system (out of memory?)")
        XCTAssertEqual(r2.status, .completed)
        XCTAssertEqual(host.starts, 2)

        await queue.shutdown()
    }

    // MARK: - Idle Stop (Injectable Clock)

    func testIdleStopWithInjectableClockAndLazyRespawn() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let fakeExe = try fakeEngineURL()
        let clockLock = NSLock()
        var now = Date(timeIntervalSince1970: 1_000_000)

        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: root.appendingPathComponent("engine.log"),
            environment: ["FAKE_ENGINE_MODE": "succeed"],
            idleSeconds: 60,
            idleCheckInterval: 3600 // manual trigger via checkIdle()
        ))
        host.clock = {
            clockLock.lock()
            defer { clockLock.unlock() }
            return now
        }

        let stoppedIdle = expectation(description: "stopped for idle")
        host.onStop = { reason in
            if reason == .idle { stoppedIdle.fulfill() }
        }

        try await host.startIfNeeded()
        XCTAssertTrue(host.isRunning)
        XCTAssertEqual(host.starts, 1)

        // Not idle yet (+30 s)
        clockLock.withLock { now = now.addingTimeInterval(30) }
        host.checkIdle()
        XCTAssertTrue(host.isRunning)

        // Past idle (+65 s total)
        clockLock.withLock { now = now.addingTimeInterval(35) }
        host.checkIdle()
        await fulfillment(of: [stoppedIdle], timeout: 3.0)
        XCTAssertFalse(host.isRunning)

        // Lazy respawn on next start
        try await host.startIfNeeded()
        XCTAssertEqual(host.starts, 2)
        await host.stopAndWait()
    }

    // MARK: - Stop Escalation to SIGKILL

    func testStopEscalatesToSIGKILLForProcessIgnoringQuitAndTerm() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: root.appendingPathComponent("engine.log"),
            environment: ["FAKE_ENGINE_MODE": "ignore_quit"],
            quitGraceSeconds: 0.15,
            termGraceSeconds: 0.15
        ))

        try await host.startIfNeeded()
        let pid = try XCTUnwrap(host.processID)
        XCTAssertEqual(kill(pid, 0), 0)

        let t0 = Date()
        await host.stopAndWait()
        let elapsed = Date().timeIntervalSince(t0)

        // Took at least quit + term grace (~0.3 s) and reaped the process
        XCTAssertGreaterThanOrEqual(elapsed, 0.25)
        XCTAssertEqual(kill(pid, 0), -1)
        XCTAssertEqual(errno, ESRCH)
    }

    // MARK: - Interrupted-at-Quit Marking

    func testQueueStartMarksLeftoverQueuedAndRunningAsInterrupted() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(executable: fakeExe))
        let store = try Store(paths: paths)

        let project = try store.createProject(title: "Crash")
        let gQ = try store.appendGeneration(
            projectID: project.id, prompt: "left queued", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [1]
        )
        let gR = try store.appendGeneration(
            projectID: project.id, prompt: "left running", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 2, seeds: [2]
        )
        try store.transitionGeneration(id: gR.id, to: .running)

        let queue = GenerationQueue(store: store, engine: host)
        let marked = try queue.start()
        XCTAssertEqual(marked, 2)
        await queue.waitUntilIdle()

        XCTAssertEqual(try store.getGeneration(id: gQ.id)?.status, .failed)
        XCTAssertEqual(try store.getGeneration(id: gQ.id)?.error, Store.interruptedErrorMessage)
        XCTAssertEqual(try store.getGeneration(id: gR.id)?.status, .failed)
        XCTAssertEqual(try store.getGeneration(id: gR.id)?.error, Store.interruptedErrorMessage)
        XCTAssertEqual(host.starts, 0)
    }

    // MARK: - Missing Weights Refusal

    func testMissingWeightsFailsWithWeightsCodeAndNeverSpawnsEngine() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let emptyModelsDir = root.appendingPathComponent("empty-models", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyModelsDir, withIntermediateDirectories: true)
        try Settings(modelsDirectory: emptyModelsDir.path).save(to: paths.settingsURL)

        let fakeExe = try fakeEngineURL()
        let host = EngineHost(config: EngineHost.Config(executable: fakeExe))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host)
        try queue.start()

        let project = try store.createProject(title: "Missing Weights")
        let gen = try store.appendGeneration(
            projectID: project.id, prompt: "test", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 4, seeds: [1]
        )

        try queue.enqueue(gen)
        await queue.waitUntilIdle()

        let after = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(after.status, .failed)
        let errMsg = try XCTUnwrap(after.error)
        XCTAssertTrue(errMsg.contains("code: weights"), "Expected code: weights, got: \(errMsg)")
        XCTAssertTrue(errMsg.contains("not installed"), "Expected converted model missing message, got: \(errMsg)")
        XCTAssertEqual(host.starts, 0)
    }

    func testEngineErrorAndSlowReadyTimeout() async throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let fakeExe = try fakeEngineURL()

        // 1. Scripted engine error
        let failHost = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: root.appendingPathComponent("fail.log"),
            environment: [
                "FAKE_ENGINE_MODE": "fail",
                "FAKE_ENGINE_ERROR_CODE": "internal",
                "FAKE_ENGINE_ERROR_MESSAGE": "metal oom",
            ]
        ))
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let req = try Catalogue.buildGenerateRequest(
            model: krea,
            parameters: GenerationParameters(requestID: "err-1", prompt: "hi", width: 512, height: 512, steps: 2),
            weights: ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/krea-2-turbo/q8")),
            images: [EngineGenerateImageTarget(seed: 1, out: root.appendingPathComponent("o.png").path)]
        )
        let outcome = try await failHost.generate(req)
        XCTAssertEqual(outcome, .error(code: .internal, message: "metal oom", completed: []))
        await failHost.stopAndWait()

        // 2. Slow ready exceeds readyTimeoutSeconds -> throws readyTimeout
        let slowHost = EngineHost(config: EngineHost.Config(
            executable: fakeExe,
            logURL: root.appendingPathComponent("slow.log"),
            environment: [
                "FAKE_ENGINE_MODE": "slow_ready",
                "FAKE_ENGINE_READY_DELAY_MS": "2000",
            ],
            readyTimeoutSeconds: 0.2,
            quitGraceSeconds: 0.1,
            termGraceSeconds: 0.1
        ))
        do {
            try await slowHost.startIfNeeded()
            XCTFail("Expected readyTimeout")
        } catch let err as EngineHostError {
            XCTAssertEqual(err, .readyTimeout(seconds: 0.2))
        }
    }
}
