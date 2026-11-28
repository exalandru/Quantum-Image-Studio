import Foundation
import SQLite3
import XCTest
@testable import QISCore
@testable import QISUI

private final class FakeRewriterDownloader: WeightsDownloading, @unchecked Sendable {
    private let lock = NSLock()
    var delayPerFileMs: Int = 5
    var shouldFailWithError: Error?
    var downloadCallCount = 0
    private var cancelled = false
    var onDownloadStarted: (@Sendable () -> Void)?

    func cancel() {
        lock.withLock { cancelled = true }
    }

    func downloadFiles(
        repoID: String,
        revision: String,
        files: [String],
        into cacheDirectory: URL,
        modelID: String,
        onProgress: (@Sendable (WeightsDownloadProgress) -> Void)?
    ) async throws {
        lock.withLock {
            downloadCallCount += 1
            cancelled = false
        }
        onDownloadStarted?()

        if let err = lock.withLock({ shouldFailWithError }) {
            throw err
        }

        let fm = FileManager.default
        let snapDir = cacheDirectory
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent(WeightsResolver.hubFolderName(for: repoID), isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(revision, isDirectory: true)
        try fm.createDirectory(at: snapDir, withIntermediateDirectories: true)

        var totalWritten: Int64 = 0
        for (idx, rel) in files.enumerated() {
            if lock.withLock({ cancelled }) || Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            if delayPerFileMs > 0 {
                try? await Task.sleep(nanoseconds: UInt64(delayPerFileMs) * 1_000_000)
            }
            if lock.withLock({ cancelled }) || Task.isCancelled {
                throw WeightsDownloadError.cancelled
            }
            let payload = Data("fake-rewriter-file-\(rel)".utf8)
            let fileURL = snapDir.appendingPathComponent(rel, isDirectory: false)
            try fm.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try payload.write(to: fileURL)
            totalWritten += Int64(payload.count)
            onProgress?(WeightsDownloadProgress(
                modelID: modelID,
                currentFile: rel,
                fileIndex: idx,
                fileCount: files.count,
                bytesDownloaded: totalWritten,
                totalBytes: Int64(files.count * 32),
                bytesPerSecond: 1000
            ))
        }
    }
}

final class EnhanceTests: XCTestCase {
    private var tempRoot: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-enhance-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempRoot {
            try? FileManager.default.removeItem(at: tempRoot)
        }
        try super.tearDownWithError()
    }

    private func fakeEngineURL() throws -> URL {
        let bundleDir = Bundle(for: type(of: self)).bundleURL.deletingLastPathComponent()
        let direct = bundleDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) {
            return direct
        }
        let fallback = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/debug/FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: fallback.path) {
            return fallback
        }
        XCTFail("FakeQISEngine binary not found")
        throw NSError(domain: "EnhanceTests", code: 1)
    }

    private func installFakeConvertedModel(modelID: String, family: String, bits: Int = 8, in modelsDir: URL) throws {
        let dir = modelsDir
            .appendingPathComponent(modelID, isDirectory: true)
            .appendingPathComponent("q\(bits)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let manifest: [String: Any] = [
            "formatVersion": 1,
            "family": family,
            "bits": bits,
            "groupSize": 64,
            "predicateVersion": 1,
            "components": [
                "transformer": [
                    "quantized": true,
                    "bits": bits,
                    "groupSize": 64,
                    "files": [["path": "transformer/model.safetensors", "bytes": 4, "sha256": String(repeating: "a", count: 64)]],
                    "totalBytes": 4,
                ],
            ],
        ]
        let trDir = dir.appendingPathComponent("transformer", isDirectory: true)
        try FileManager.default.createDirectory(at: trDir, withIntermediateDirectories: true)
        try Data([1, 2, 3, 4]).write(to: trDir.appendingPathComponent("model.safetensors"))
        let mData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try mData.write(to: dir.appendingPathComponent("qis-model.json"))
    }

    private func installFakeRewriter(in modelsDir: URL) throws {
        let dir = Rewriter.weightsDirectory(in: modelsDir)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: dir.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: dir.appendingPathComponent("tokenizer.json"))
        try Data("fake-weights".utf8).write(to: dir.appendingPathComponent("model.safetensors"))
    }

    // MARK: - 1. Queue phases: Enhancing -> Generating as one job

    func testQueueEnhancePhasesAndSingleJob() async throws {
        let modelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        try installFakeConvertedModel(modelID: "krea-2-turbo", family: "krea2", in: modelsDir)
        try installFakeRewriter(in: modelsDir)

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()
        let settings = Settings(modelsDirectory: modelsDir.path)
        try settings.save(to: paths.settingsURL)

        let logFile = tempRoot.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_LOG_FILE": logFile.path,
                "FAKE_ENGINE_REWRITE_DELAY_MS": "60",
                "FAKE_ENGINE_STEP_DELAY_MS": "15",
            ]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let phaseLock = NSLock()
        var sawEnhancing = false
        var sawStep = false
        queue.addProgressObserver { prog in
            guard let prog else { return }
            phaseLock.withLock {
                if prog.isEnhancing { sawEnhancing = true }
                if !prog.isEnhancing && prog.step > 0 { sawStep = true }
            }
        }

        let proj = try store.createProject(title: "Enhance Phases")
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "a red ceramic mug",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 3,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [42],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed)
        XCTAssertEqual(done.prompt, "a red ceramic mug")
        XCTAssertNotNil(done.rewrittenPrompt)
        XCTAssertTrue(done.rewrittenPrompt?.contains("Enhanced:") == true)
        XCTAssertNil(done.rewriteError)
        XCTAssertEqual(done.images.count, 1)
        XCTAssertTrue(phaseLock.withLock { sawEnhancing }, "Expected Enhancing… progress phase")
        XCTAssertTrue(phaseLock.withLock { sawStep }, "Expected diffusion step progress phase")

        // Verify engine received rewrite followed by generate with the rewritten prompt
        let lines = try String(contentsOf: logFile, encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        XCTAssertEqual(lines.count, 2)
        XCTAssertEqual(lines[0]["cmd"] as? String, "rewrite")
        XCTAssertEqual(lines[1]["cmd"] as? String, "generate")
        XCTAssertEqual(lines[1]["prompt"] as? String, done.rewrittenPrompt)

        await queue.shutdown()
    }

    // MARK: - 2. Cancel in rewrite phase & cancel in generate phase

    func testCancelDuringRewritePhaseAndGeneratePhase() async throws {
        let modelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        try installFakeConvertedModel(modelID: "krea-2-turbo", family: "krea2", in: modelsDir)
        try installFakeRewriter(in: modelsDir)

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()
        let settings = Settings(modelsDirectory: modelsDir.path)
        try settings.save(to: paths.settingsURL)

        let logFile = tempRoot.appendingPathComponent("cancel-requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_LOG_FILE": logFile.path,
                "FAKE_ENGINE_REWRITE_DELAY_MS": "400",
                "FAKE_ENGINE_STEP_DELAY_MS": "80",
            ]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Cancel Phases")

        // Phase A: Cancel during rewrite
        let genA = try store.appendGeneration(
            projectID: proj.id,
            prompt: "cancel during enhance",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 4,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [1],
            createdAt: 10
        )
        let cancelAToken = queue.addProgressObserver { [weak queue] prog in
            if prog?.generationID == genA.id && prog?.isEnhancing == true {
                try? queue?.cancel(id: genA.id)
            }
        }
        try queue.enqueue(genA)
        await queue.waitUntilIdle()
        queue.removeProgressObserver(cancelAToken)

        let resA = try XCTUnwrap(store.getGeneration(id: genA.id))
        XCTAssertEqual(resA.status, .cancelled)
        XCTAssertNil(resA.rewrittenPrompt)
        XCTAssertTrue(resA.images.isEmpty)

        // Phase B: Cancel during generate (after rewrite completes)
        let genB = try store.appendGeneration(
            projectID: proj.id,
            prompt: "cancel during denoise",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 6,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [2],
            createdAt: 20
        )
        let cancelBToken = queue.addProgressObserver { [weak queue] prog in
            if prog?.generationID == genB.id && prog?.isEnhancing == false && (prog?.step ?? 0) >= 1 {
                try? queue?.cancel(id: genB.id)
            }
        }
        try queue.enqueue(genB)
        await queue.waitUntilIdle()
        queue.removeProgressObserver(cancelBToken)

        let resB = try XCTUnwrap(store.getGeneration(id: genB.id))
        XCTAssertEqual(resB.status, .cancelled)
        XCTAssertNotNil(resB.rewrittenPrompt, "Rewrite should have persisted before denoise cancel")
        XCTAssertTrue(resB.images.isEmpty)

        await queue.shutdown()
    }

    // MARK: - 3. Failure fallback (non-Ideogram) vs failure aborts (Ideogram)

    func testRewriteFailureFallbackForKrea2AndHardFailForIdeogram4() async throws {
        let modelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        try installFakeConvertedModel(modelID: "krea-2-turbo", family: "krea2", in: modelsDir)
        try installFakeConvertedModel(modelID: "ideogram-4", family: "ideogram4", in: modelsDir)
        try installFakeRewriter(in: modelsDir)

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()
        let settings = Settings(modelsDirectory: modelsDir.path)
        try settings.save(to: paths.settingsURL)

        let logFile = tempRoot.appendingPathComponent("fail-requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_LOG_FILE": logFile.path,
                "FAKE_ENGINE_REWRITE_MODE": "fail",
                "FAKE_ENGINE_REWRITE_ERROR": "output is not in English",
            ]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Failure Behaviour")

        // Krea 2: rewrite fails -> falls back to original prompt, records rewriteError, completes!
        let kreaGen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "original krea prompt",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 2,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [10],
            createdAt: 10
        )
        try queue.enqueue(kreaGen)
        await queue.waitUntilIdle()

        let kreaDone = try XCTUnwrap(store.getGeneration(id: kreaGen.id))
        XCTAssertEqual(kreaDone.status, .completed)
        XCTAssertNil(kreaDone.rewrittenPrompt)
        XCTAssertEqual(kreaDone.rewriteError, "output is not in English")
        XCTAssertEqual(kreaDone.images.count, 1)

        // Ideogram 4: plain text prompt + rewrite fails -> job FAILS with reason (no generate call!)
        let ideoGen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "plain text ideogram prompt",
            modelID: "ideogram-4",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 20,
            params: GenerationParams(preset: "V4_DEFAULT_20", enhance: true),
            seeds: [11],
            createdAt: 20
        )
        try queue.enqueue(ideoGen)
        await queue.waitUntilIdle()

        let ideoDone = try XCTUnwrap(store.getGeneration(id: ideoGen.id))
        XCTAssertEqual(ideoDone.status, .failed)
        XCTAssertTrue(ideoDone.error?.contains("output is not in English") == true)
        XCTAssertTrue(ideoDone.images.isEmpty)

        // Check request log: krea rewrite + krea generate(original) + ideo rewrite (NO ideo generate)
        let lines = try String(contentsOf: logFile, encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        XCTAssertEqual(lines.count, 3)
        XCTAssertEqual(lines[1]["cmd"] as? String, "generate")
        XCTAssertEqual(lines[1]["prompt"] as? String, "original krea prompt")
        XCTAssertEqual(lines[2]["cmd"] as? String, "rewrite")
        XCTAssertEqual(lines[2]["target"] as? String, "ideogram4")

        await queue.shutdown()
    }

    // MARK: - 4. Ideogram JSON passthrough & lock in AppModel

    @MainActor
    func testIdeogramJSONPassthroughAndLockedToggle() async throws {
        let modelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        try installFakeConvertedModel(modelID: "ideogram-4", family: "ideogram4", in: modelsDir)
        try installFakeRewriter(in: modelsDir)

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()
        let settings = Settings(modelsDirectory: modelsDir.path)
        try settings.save(to: paths.settingsURL)

        let logFile = tempRoot.appendingPathComponent("passthrough-requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_LOG_FILE": logFile.path]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let validCaption = """
        {"high_level_description":"A red ceramic mug on an oak table.","style_description":{"aesthetics":"editorial","lighting":"soft daylight","photo":"50mm","medium":"photograph"},"compositional_deconstruction":{"background":"A cream plaster wall.","elements":[{"type":"obj","desc":"A glossy red ceramic mug."}]}}
        """
        XCTAssertTrue(IdeogramCaptionHelper.isValidCaptionJSON(validCaption))
        XCTAssertFalse(IdeogramCaptionHelper.isValidCaptionJSON("just plain text"))
        XCTAssertNotNil(IdeogramCaptionHelper.parseSummary(from: validCaption))

        let proj = try store.createProject(title: "Ideogram Passthrough")
        let gen = try store.appendGeneration(
            projectID: proj.id,
            prompt: validCaption,
            modelID: "ideogram-4",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 20,
            params: GenerationParams(preset: "V4_DEFAULT_20", enhance: true),
            seeds: [55],
            createdAt: 10
        )
        try queue.enqueue(gen)
        await queue.waitUntilIdle()

        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .completed)
        XCTAssertNil(done.rewrittenPrompt, "Valid JSON caption must pass through without rewrite")

        let lines = try String(contentsOf: logFile, encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        XCTAssertEqual(lines.count, 1, "Only generate should be sent (no rewrite)")
        XCTAssertEqual(lines[0]["cmd"] as? String, "generate")
        XCTAssertEqual(lines[0]["prompt"] as? String, validCaption)

        await queue.shutdown()

        // AppModel Ideogram lock check
        let app = AppModel(paths: paths)
        app.composerEnhance = false
        app.selectModel("ideogram-4")
        XCTAssertTrue(app.isEnhanceLockedForSelectedModel)
        XCTAssertTrue(app.isEnhanceEffectiveOn)
        XCTAssertEqual(app.enhanceToggleTooltip, "Ideogram 4 needs a structured caption — Enhance writes it")
        app.toggleEnhance()
        XCTAssertTrue(app.isEnhanceEffectiveOn, "Locked toggle cannot be turned off for Ideogram 4")

        // Switching back to Krea 2 restores remembered off state
        app.selectModel("krea-2-turbo")
        XCTAssertFalse(app.isEnhanceLockedForSelectedModel)
        XCTAssertFalse(app.isEnhanceEffectiveOn)
        app.shutdownOnQuit()
    }

    // MARK: - 5. Persistence & Reuse Settings Round Trip

    @MainActor
    func testPersistenceAndReuseSettingsRoundTrip() throws {
        let modelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        try installFakeRewriter(in: modelsDir)
        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        let initial = Settings(modelsDirectory: modelsDir.path, composerEnhance: true)
        try initial.save(to: paths.settingsURL)

        let app = AppModel(paths: paths)
        XCTAssertTrue(app.composerEnhance, "Should restore persisted composerEnhance=true")

        let proj = try app.store.createProject(title: "Reuse")
        let gen = try app.store.appendGeneration(
            projectID: proj.id,
            prompt: "original user prompt",
            rewrittenPrompt: "expanded prompt text from gemma",
            modelID: "krea-2-turbo",
            n: 2,
            width: 1024,
            height: 1024,
            steps: 8,
            params: GenerationParams(sampler: "er_sde", enhance: true),
            seeds: [1, 2],
            createdAt: 10
        )

        app.composerEnhance = false
        app.prompt = "something else"
        app.reuseSettings(from: gen)
        XCTAssertEqual(app.prompt, "original user prompt", "Reuse settings must restore original prompt")
        XCTAssertTrue(app.composerEnhance, "Reuse settings must restore Enhance toggle")

        // "Use this prompt" puts enhanced text in composer
        app.reusePrompt(gen.rewrittenPrompt!)
        XCTAssertEqual(app.prompt, "expanded prompt text from gemma")

        app.shutdownOnQuit()
    }

    // MARK: - 6. Component Install with Fake Downloader + Disk Check + Remove

    func testRewriterInstallWithFakeDownloaderAndRemove() async throws {
        let modelsDir = tempRoot.appendingPathComponent("models", isDirectory: true)
        let settings = Settings(modelsDirectory: modelsDir.path, sourceCacheDirectory: nil)

        // Insufficient disk space fails before download
        let fakeDL = FakeRewriterDownloader()
        let installer = RewriterInstaller(downloader: fakeDL, devLocalSourceRoot: nil, environment: [:])
        do {
            _ = try await installer.install(settings: settings, freeBytesOverride: 100_000_000)
            XCTFail("Expected insufficientDiskSpace error")
        } catch let err as RewriterInstallError {
            if case .insufficientDiskSpace = err {} else {
                XCTFail("Unexpected error: \(err)")
            }
        }
        XCTAssertEqual(fakeDL.downloadCallCount, 0)

        // Succeeds with fake downloader when disk has room
        var sawDownloadPhase = false
        let installedDir = try await installer.install(settings: settings, freeBytesOverride: 20_000_000_000) { prog in
            if prog.phase == .downloading { sawDownloadPhase = true }
        }
        XCTAssertEqual(installedDir.standardizedFileURL, Rewriter.weightsDirectory(in: modelsDir).standardizedFileURL)
        XCTAssertEqual(fakeDL.downloadCallCount, 1)
        XCTAssertTrue(sawDownloadPhase)
        XCTAssertTrue(Rewriter.isInstalled(in: modelsDir))
        XCTAssertGreaterThan(Rewriter.installedSizeBytes(in: modelsDir), 0)

        // Remove cleans up directory
        try Rewriter.remove(in: modelsDir)
        XCTAssertFalse(Rewriter.isInstalled(in: modelsDir))
        XCTAssertEqual(Rewriter.installedSizeBytes(in: modelsDir), 0)
    }

    // MARK: - 7. QDS Importer Fixture with rewritten_prompt & rewrite_error

    func testQDSImporterPreservesRewrittenPromptAndRewriteError() throws {
        let qdsDir = tempRoot.appendingPathComponent("qds", isDirectory: true)
        try FileManager.default.createDirectory(at: qdsDir.appendingPathComponent("images"), withIntermediateDirectories: true)
        let qdsDBURL = qdsDir.appendingPathComponent("playground.db")

        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(qdsDBURL.path, &db), SQLITE_OK)
        defer { sqlite3_close(db) }
        let sql = """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, created_at REAL, updated_at REAL);
        CREATE TABLE generations (
            id TEXT PRIMARY KEY, session_id TEXT, group_id TEXT, prompt TEXT, negative_prompt TEXT,
            rewritten_prompt TEXT, rewrite_error TEXT, model TEXT, kind TEXT, n INTEGER,
            width INTEGER, height INTEGER, steps INTEGER, steps_from_preset INTEGER, seeds TEXT,
            image_strength REAL, context_image TEXT, status TEXT, error TEXT,
            created_at REAL, started_at REAL, finished_at REAL
        );
        CREATE TABLE generation_images (generation_id TEXT, position INTEGER, filename TEXT, seed INTEGER);
        INSERT INTO sessions VALUES ('s1', 'QDS Rewrites', 100, 100);
        INSERT INTO generations VALUES (
            'g1', 's1', 'g1', 'a red mug', NULL,
            'A glossy red ceramic mug on weathered oak in warm morning light.', NULL,
            'krea-2-turbo', 'txt2img', 1, 1024, 1024, 8, 1, '[42]',
            NULL, NULL, 'completed', NULL, 100, 101, 105
        );
        INSERT INTO generations VALUES (
            'g2', 's1', 'g2', 'a lighthouse', NULL,
            NULL, 'Rewriter timed out',
            'krea-2-turbo', 'txt2img', 1, 1024, 1024, 8, 1, '[43]',
            NULL, NULL, 'completed', NULL, 110, 111, 115
        );
        """
        XCTAssertEqual(sqlite3_exec(db, sql, nil, nil, nil), SQLITE_OK)

        let paths = Paths(root: tempRoot.appendingPathComponent("imported", isDirectory: true))
        let store = try Store(paths: paths)
        let report = try Importer.importFromQDS(sourceDirectory: qdsDir, into: store)
        XCTAssertEqual(report.generationsImported, 2)

        let g1 = try XCTUnwrap(store.getGeneration(id: "g1"))
        XCTAssertEqual(g1.prompt, "a red mug")
        XCTAssertEqual(g1.rewrittenPrompt, "A glossy red ceramic mug on weathered oak in warm morning light.")
        XCTAssertNil(g1.rewriteError)

        let g2 = try XCTUnwrap(store.getGeneration(id: "g2"))
        XCTAssertEqual(g2.prompt, "a lighthouse")
        XCTAssertNil(g2.rewrittenPrompt)
        XCTAssertEqual(g2.rewriteError, "Rewriter timed out")
    }
}
