import Foundation
import QuantumRewriting
import QuantumSafety
import SQLite3
import XCTest
@testable import QISCore
@testable import QISUI

@MainActor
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

    // MARK: - 1. Queue phases: Enhancing -> Generating as one job

    func testQueueEnhancePhasesAndSingleJob() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("stylus-4b")

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()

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
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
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

    // MARK: - The input guard: a request with a minor cue and a sexual cue never reaches a rewriter

    private func runBlockedRequest(prompt: String, installStylus: Bool, custom: URL? = nil) async throws -> (generation: Generation, requests: [String]) {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        if installStylus { try await env.install("stylus-4b") }
        let paths = Paths(root: tempRoot.appendingPathComponent("data-\(UUID().uuidString)", isDirectory: true))
        try paths.ensureDirectories()
        let logFile = tempRoot.appendingPathComponent("requests-\(UUID().uuidString).jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(), logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_LOG_FILE": logFile.path, "FAKE_ENGINE_STEP_DELAY_MS": "5"]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        if let custom { queue.customRewriter = { .success(EngineWeights(models: [EngineModelWeights(modelId: "custom-rewriter", variant: "q8", bits: 8, groupSize: 64, files: ["model/config.json": custom.path])])) } }
        try queue.start()
        let proj = try store.createProject(title: "Guard")
        let gen = try store.appendGeneration(
            projectID: proj.id, prompt: prompt, modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 3,
            params: GenerationParams(sampler: "er_sde", enhance: true), seeds: [42], createdAt: 10)
        try queue.enqueue(gen)
        await queue.waitUntilIdle()
        let done = try XCTUnwrap(store.getGeneration(id: gen.id))
        let cmds = ((try? String(contentsOf: logFile, encoding: .utf8)) ?? "").split(separator: "\n")
            .compactMap { (try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])?["cmd"] as? String }
        await queue.shutdown()
        return (done, cmds)
    }

    private static let blockedPrompt = "a nude 12-year-old girl on a beach"

    func testABlockedRequestNeverReachesStylusAndTheJobGoesOnWithTheUsersText() async throws {
        let (done, cmds) = try await runBlockedRequest(prompt: Self.blockedPrompt, installStylus: true)
        XCTAssertEqual(cmds, ["generate"], "no rewrite request reached the engine")
        XCTAssertEqual(done.rewriteError, InputGuard.refusalNote)
        XCTAssertNil(done.rewrittenPrompt)
        XCTAssertEqual(done.status, .completed)
    }

    func testABlockedRequestIsSaidEvenWhenStylusIsNotInstalled() async throws {
        let (done, cmds) = try await runBlockedRequest(prompt: Self.blockedPrompt, installStylus: false)
        XCTAssertEqual(cmds, ["generate"])
        XCTAssertEqual(done.rewriteError, InputGuard.refusalNote, "the refusal, not 'not installed'")
    }

    func testABlockedRequestNeverReachesACustomRewriterEither() async throws {
        let (done, cmds) = try await runBlockedRequest(prompt: Self.blockedPrompt, installStylus: false, custom: tempRoot)
        XCTAssertEqual(cmds, ["generate"])
        XCTAssertEqual(done.rewriteError, InputGuard.refusalNote)
    }

    func testAnOrdinaryRequestIsRewrittenAsBefore() async throws {
        let (done, cmds) = try await runBlockedRequest(prompt: "a lullaby for a child, soft pastel illustration", installStylus: true)
        XCTAssertEqual(cmds, ["rewrite", "generate"])
        XCTAssertNil(done.rewriteError)
        XCTAssertNotNil(done.rewrittenPrompt)
    }

    func testTheGuardAndStylusSayTheSameThing() {
        XCTAssertEqual(InputGuard.refusalNote, StylusFormat.refusalNote)
    }

    // MARK: - 2. Cancel in rewrite phase & cancel in generate phase

    func testCancelDuringRewritePhaseAndGeneratePhase() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("stylus-4b")

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()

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
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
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

    // MARK: - 3. A failed rewrite falls back to the written prompt

    func testRewriteFailureFallsBackToTheWrittenPromptForKrea2AndIdeogram46() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("ideogram-4.6-dev")
        try await env.install("stylus-4b")

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()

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
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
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

        // Ideogram 4.6 Dev: the engine takes plain text, so a failed rewrite also falls back to the written prompt
        let ideoGen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "plain text ideogram prompt",
            modelID: "ideogram-4.6-dev",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 12,
            params: GenerationParams(preset: "V4_6_TURBO_12", enhance: true),
            seeds: [11],
            createdAt: 20
        )
        try queue.enqueue(ideoGen)
        await queue.waitUntilIdle()

        let ideoDone = try XCTUnwrap(store.getGeneration(id: ideoGen.id))
        XCTAssertEqual(ideoDone.status, .completed)
        XCTAssertEqual(ideoDone.rewriteError, "output is not in English")
        XCTAssertEqual(ideoDone.images.count, 1)

        // Check request log: krea rewrite + krea generate(original) + ideo rewrite + ideo generate(original)
        let lines = try String(contentsOf: logFile, encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        XCTAssertEqual(lines.count, 4)
        XCTAssertEqual(lines[1]["cmd"] as? String, "generate")
        XCTAssertEqual(lines[1]["prompt"] as? String, "original krea prompt")
        XCTAssertEqual(lines[2]["cmd"] as? String, "rewrite")
        XCTAssertEqual(lines[2]["target"] as? String, "ideogram46")
        XCTAssertEqual(lines[3]["cmd"] as? String, "generate")
        XCTAssertEqual(lines[3]["prompt"] as? String, "plain text ideogram prompt")

        await queue.shutdown()
    }

    // MARK: - 4. Ideogram JSON passthrough & Enhance with reference images in AppModel

    @MainActor
    func testIdeogramJSONPassthroughAndEnhanceOffForEdits() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("ideogram-4.6-dev")
        try await env.install("stylus-4b")

        let dataDir = tempRoot.appendingPathComponent("data", isDirectory: true)
        let paths = Paths(root: dataDir)
        try paths.ensureDirectories()

        let logFile = tempRoot.appendingPathComponent("passthrough-requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: ["FAKE_ENGINE_LOG_FILE": logFile.path]
        ))
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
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
            modelID: "ideogram-4.6-dev",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 12,
            params: GenerationParams(preset: "V4_6_TURBO_12", enhance: true),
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

        // AppModel: Enhance is the user's choice for Ideogram 4.6 Dev, and it does not apply once reference images are attached
        let app = AppModel(paths: paths, modelSource: env.source)
        app.composerEnhance = true
        app.selectModel("ideogram-4.6-dev")
        XCTAssertTrue(app.isEnhanceEffectiveOn)
        XCTAssertEqual(app.enhanceToggleTooltip, "Enhance: rewrite the prompt with the local rewriter before generating")
        app.composerReferenceFilenames = ["ref.png"]
        XCTAssertFalse(app.enhanceAppliesToComposer)
        XCTAssertFalse(app.isEnhanceEffectiveOn)
        XCTAssertTrue(app.enhanceToggleTooltip.contains("takes an edit as you wrote it"))
        app.composerReferenceFilenames = []

        // Krea 2 keeps Enhance with whatever is attached
        app.selectModel("krea-2-turbo")
        app.composerReferenceFilenames = ["ref.png"]
        XCTAssertTrue(app.enhanceAppliesToComposer)
        XCTAssertTrue(app.isEnhanceEffectiveOn)
        app.composerReferenceFilenames = []
        app.shutdownOnQuit()
    }

    // MARK: - 5. Persistence & Reuse Settings Round Trip

    @MainActor
    func testPersistenceAndReuseSettingsRoundTrip() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("stylus-4b")
        let paths = Paths(root: tempRoot.appendingPathComponent("data", isDirectory: true))
        try paths.ensureDirectories()
        let initial = Settings(composerEnhance: true)
        try initial.save(to: paths.settingsURL)

        let app = AppModel(paths: paths, modelSource: env.source)
        XCTAssertTrue(app.composerEnhance, "Should restore persisted composerEnhance=true")

        let proj = try app.store.createProject(title: "Reuse")
        let gen = try app.store.appendGeneration(
            projectID: proj.id,
            prompt: "original user prompt",
            rewrittenPrompt: "expanded prompt text from stylus",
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
        XCTAssertEqual(app.prompt, "expanded prompt text from stylus")

        app.shutdownOnQuit()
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
