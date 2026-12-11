import Foundation
import ImageIO
import QuantumModels
import QuantumStore
import SQLite3
import XCTest
@testable import QISCore
@testable import QISUI

/// Krea 2 styles (L3): the bundled presets and requirements, the job (`loras`, prompt suffix), the Store migration, the
/// composer's persistence and Reuse settings. FakeQISEngine and an in-memory store: no weights, no GPU.
@MainActor
final class KreaStylesTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-styles-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    private let retro = "retroanime"
    private let sunset = "sunsetblur"
    private let neon = "neondrip"

    // MARK: - Presets and requirements

    func testPresetsDecodeNineStylesWithNamesTriggersAndThumbnails() throws {
        let c = KreaStyleCatalogue.bundled
        XCTAssertEqual(c.schema, "krea-styles/2")
        XCTAssertEqual(c.modelId, "krea-2-styles")
        XCTAssertEqual(c.base, "krea-2-turbo")
        XCTAssertEqual(c.styles.map(\.displayName), [
            "Retro anime", "Neon drip", "Sunset blur", "Vintage tarot", "Rainy window", "Dark brush", "Dot matrix", "Kid’s drawing", "Soft watercolor",
        ])
        XCTAssertEqual(c.style(retro)?.trigger, "Purple retro anime style")
        XCTAssertEqual(c.style(sunset)?.trigger, "ethereal motion blur style")
        XCTAssertEqual(c.style("darkbrush")?.trigger, "monochrome ink wash style")
        XCTAssertTrue(c.styles.allSatisfy { $0.defaultWeight == 1.0 })
        XCTAssertTrue(c.previewCredit.contains("Krea"))
        for s in c.styles {
            let url = try XCTUnwrap(c.previewURL(s), "thumbnail of \(s.id) is not in the bundle")
            let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
            XCTAssertEqual(CGImageSourceGetType(src) as String?, "public.jpeg", s.id)
            let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any])
            XCTAssertEqual(props[kCGImagePropertyPixelWidth] as? Int, 320, "\(s.id): thumbnails are 320 px wide")
        }
    }

    func testPresetsV2DecodeFilesAndAdapterIdsAndRejectOtherSchemas() throws {
        let c = KreaStyleCatalogue.bundled
        XCTAssertEqual(c.styles.map(\.file), c.styles.map { "lora/\($0.id).safetensors" })
        XCTAssertEqual(c.style(retro)?.adapterId, "krea-2-styles/retroanime")
        let json = """
        {"schema":"krea-styles/2","modelId":"krea-2-styles","base":"krea-2-turbo","previewCredit":"c",
         "styles":[{"id":"a","displayName":"A","trigger":"t","file":"lora/a.safetensors","preview":"p.jpg","defaultWeight":1.0}]}
        """
        let one = try KreaStyleCatalogue.decode(from: Data(json.utf8))
        XCTAssertEqual(one.styles.map(\.id), ["a"])
        XCTAssertThrowsError(try KreaStyleCatalogue.decode(from: Data(json.replacingOccurrences(of: "krea-styles/2", with: "krea-styles/1").utf8)))
        XCTAssertThrowsError(try KreaStyleCatalogue.decode(from: Data(json.replacingOccurrences(of: "\"modelId\":\"krea-2-styles\"", with: "\"modelId\":\"other\"").utf8)))
        // QuantumPublish's presets.json (when this checkout has it) is what the bundled file was built from
        let presets = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../../../QuantumPublish/models/krea-lora/presets.json").standardized
        if let data = try? Data(contentsOf: presets) {
            struct P: Decodable { struct S: Decodable { var id, displayName, trigger, file: String; var defaultWeight: Double }
                var schema, modelId, base: String; var styles: [S] }
            let p = try JSONDecoder().decode(P.self, from: data)
            XCTAssertEqual(p.schema, c.schema); XCTAssertEqual(p.modelId, c.modelId); XCTAssertEqual(p.base, c.base)
            XCTAssertEqual(p.styles.map(\.id), c.styles.map(\.id))
            XCTAssertEqual(p.styles.map(\.file), c.styles.map(\.file))
            XCTAssertEqual(p.styles.map(\.trigger), c.styles.map(\.trigger))
            XCTAssertEqual(p.styles.map(\.displayName), c.styles.map(\.displayName))
        }
    }

    func testRequirementsHaveOneOptionalNativeStylesRowInImageModels() throws {
        let r = ModelSource.bundledRequirements()
        XCTAssertTrue(r.models.filter { $0.modelId.hasPrefix("krea-2-lora") }.isEmpty, "the nine per-style entries are gone")
        let rows = r.models.filter { $0.modelId == "krea-2-styles" }
        XCTAssertEqual(rows.count, 1)
        let req = try XCTUnwrap(rows.first)
        XCTAssertTrue(req.optional)
        XCTAssertEqual(req.defaultVariant, .native)
        XCTAssertEqual(req.section, "Image models")
        XCTAssertNil(req.group)
        XCTAssertEqual(req.minRelease, 1)
        XCTAssertEqual(req.role, "Nine styles for Krea 2 Turbo (LoRAs)")
        XCTAssertEqual(KreaStyleCatalogue.groupTitle, "Krea 2 styles")
    }

    func testTheModelsWindowShowsOneStylesRow() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let row = try XCTUnwrap(env.source.models.rows.first { $0.modelIds.contains("krea-2-styles") })
        XCTAssertEqual(row.modelIds, ["krea-2-styles"])
        XCTAssertEqual(row.variants, [.native])
        XCTAssertNil(row.installedVariant)
        XCTAssertEqual(env.source.models.sections.first { $0.title == "Image models" }?.rows.filter { $0.id == row.id }.count, 1)
    }

    // MARK: - Pure job rules

    func testJobPromptAddsTriggersInOrderAndSkipsWeightZero() {
        let c = KreaStyleCatalogue.bundled
        let applied = [AppliedStyle(modelId: retro, weight: 1.0), AppliedStyle(modelId: neon, weight: 0), AppliedStyle(modelId: sunset, weight: 0.6)]
        XCTAssertEqual(c.jobPrompt("a red mug", applied: applied), "a red mug, Purple retro anime style, ethereal motion blur style")
        XCTAssertEqual(c.jobPrompt("a red mug", applied: []), "a red mug")
        // an enhanced prompt that already carries a trigger (the rewriter saw it) does not get it twice
        XCTAssertEqual(c.jobPrompt("purple retro anime style, a red mug", applied: applied), "purple retro anime style, a red mug, ethereal motion blur style")
        XCTAssertEqual(c.jobPrompt("a red mug", applied: [AppliedStyle(modelId: neon, weight: 0)]), "a red mug")
        XCTAssertEqual(c.effective(applied).map(\.modelId), [retro, sunset])
        XCTAssertEqual(c.tagLabel(AppliedStyle(modelId: retro, weight: 1)), "Retro anime · 1.0")
        XCTAssertEqual(c.sanitized([AppliedStyle(modelId: "nope", weight: 1), AppliedStyle(modelId: retro, weight: 9)]), [AppliedStyle(modelId: retro, weight: 1.5)])
    }

    func testBuildGenerateRequestCarriesLoRAsInOrderAndOmitsWeightZero() throws {
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let l1 = EngineLoRA(modelId: "krea-2-styles/retroanime", weight: 1.0, files: ["lora/model.safetensors": "/store/blobs/aa"])
        let l0 = EngineLoRA(modelId: "krea-2-styles/neondrip", weight: 0, files: ["lora/model.safetensors": "/store/blobs/bb"])
        let l2 = EngineLoRA(modelId: "krea-2-styles/sunsetblur", weight: 0.6, files: ["lora/model.safetensors": "/store/blobs/cc"])
        let target = [EngineGenerateImageTarget(seed: 1, out: "/tmp/a.png")]
        let req = try Catalogue.buildGenerateRequest(
            model: krea,
            parameters: GenerationParameters(requestID: "r", prompt: "a red mug, Purple retro anime style, ethereal motion blur style", width: 1024, height: 1024),
            weights: TestWeights.sample(), images: target, loras: [l1, l0, l2])
        XCTAssertEqual(req.loras, [l1, l2], "order kept, weight 0 omitted")
        let json = try req.toJSONDictionary()
        let wire = try XCTUnwrap(json["loras"] as? [[String: Any]])
        XCTAssertEqual(wire.map { $0["modelId"] as? String }, ["krea-2-styles/retroanime", "krea-2-styles/sunsetblur"])
        XCTAssertEqual(wire.map { $0["weight"] as? Double }, [1.0, 0.6])
        XCTAssertEqual((wire[1]["files"] as? [String: String]), ["lora/model.safetensors": "/store/blobs/cc"])
        XCTAssertEqual(Set(wire[0].keys), ["modelId", "weight", "files"])

        // No loras, or only weight 0: no key at all (the job is the one without styles)
        let none = try Catalogue.buildGenerateRequest(model: krea, parameters: GenerationParameters(requestID: "r", prompt: "p", width: 1024, height: 1024),
                                                      weights: TestWeights.sample(), images: target, loras: [l0])
        XCTAssertNil(try none.toJSONDictionary()["loras"])

        // krea2 only, weight 0…2, absolute files, no duplicates
        let qwen = try XCTUnwrap(Catalogue.model(id: "qwen-image-2.1"))
        XCTAssertThrowsError(try Catalogue.buildGenerateRequest(model: qwen, parameters: GenerationParameters(requestID: "r", prompt: "p", width: 1024, height: 1024),
                                                                weights: TestWeights.sample("qwen-image-2.1"), images: target, loras: [l1]))
        for bad in [EngineLoRA(modelId: "krea-2-styles/retroanime", weight: 2.5, files: l1.files), EngineLoRA(modelId: "krea-2-styles/retroanime", weight: -1, files: l1.files),
                    EngineLoRA(modelId: "krea-2-styles/retroanime", weight: 1, files: ["lora/model.safetensors": "rel/path"]), EngineLoRA(modelId: "krea-2-styles/retroanime", weight: 1, files: [:])] {
            XCTAssertThrowsError(try Catalogue.buildGenerateRequest(model: krea, parameters: GenerationParameters(requestID: "r", prompt: "p", width: 1024, height: 1024),
                                                                    weights: TestWeights.sample(), images: target, loras: [bad]))
        }
        XCTAssertThrowsError(try Catalogue.buildGenerateRequest(model: krea, parameters: GenerationParameters(requestID: "r", prompt: "p", width: 1024, height: 1024),
                                                                weights: TestWeights.sample(), images: target, loras: [l1, l1]))
    }

    // MARK: - The job through the queue (installed styles → engine request)

    private func fakeEngineURL() throws -> URL {
        let productsDir = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let direct = productsDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    private struct Rig {
        let env: TestStoreEnv
        let store: Store
        let host: EngineHost
        let queue: GenerationQueue
        let log: URL
        let projectID: String

        func requests() throws -> [[String: Any]] {
            guard let text = try? String(contentsOf: log, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        }
    }

    private func makeRig(_ env: TestStoreEnv) throws -> Rig {
        let paths = Paths(root: tmp.appendingPathComponent("data-\(UUID().uuidString.prefix(6))", isDirectory: true))
        try paths.ensureDirectories()
        let log = tmp.appendingPathComponent("requests-\(UUID().uuidString.prefix(6)).jsonl")
        let environment = ["FAKE_ENGINE_STEPS": "2", "FAKE_ENGINE_STEP_DELAY_MS": "3", "FAKE_ENGINE_LOG_FILE": log.path]
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL, environment: environment))
        env.source.bind(engine: host)
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        try queue.start()
        let project = try store.createProject(title: "Styles")
        return Rig(env: env, store: store, host: host, queue: queue, log: log, projectID: project.id)
    }

    private func run(_ rig: Rig, styles: [AppliedStyle], model: String = "krea-2-turbo") async throws -> Generation {
        let gen = try rig.store.appendGeneration(
            projectID: rig.projectID, prompt: "a red mug", modelID: model, kind: "txt2img", n: 1, width: 512, height: 512, steps: 2,
            params: GenerationParams(sampler: "er_sde"), seeds: [7], styles: styles, createdAt: Date().timeIntervalSince1970)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()
        return try XCTUnwrap(rig.store.getGeneration(id: gen.id))
    }

    func testQueueSendsLoRAsInOrderWithStoreFilesAndThePromptSuffix() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("krea-2-styles")   // one model, all nine files
        let rig = try makeRig(env)
        let applied = [AppliedStyle(modelId: retro, weight: 1.0), AppliedStyle(modelId: neon, weight: 0), AppliedStyle(modelId: sunset, weight: 0.6)]
        let gen = try await run(rig, styles: applied)
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        XCTAssertEqual(gen.prompt, "a red mug", "the stored prompt stays the user's text")
        XCTAssertEqual(gen.styles, applied, "the generation keeps what was set")

        let reqs = try rig.requests()
        XCTAssertEqual(reqs.count, 1)
        XCTAssertEqual(reqs[0]["prompt"] as? String, "a red mug, Purple retro anime style, ethereal motion blur style")
        let loras = try XCTUnwrap(reqs[0]["loras"] as? [[String: Any]])
        XCTAssertEqual(loras.map { $0["modelId"] as? String }, ["krea-2-styles/retroanime", "krea-2-styles/sunsetblur"], "adapter identity, job order, weight 0 omitted")
        XCTAssertEqual(loras.map { $0["weight"] as? Double }, [1.0, 0.6])
        for (l, style) in zip(loras, [retro, sunset]) {
            let files = try XCTUnwrap(l["files"] as? [String: String])
            XCTAssertEqual(Set(files.keys), ["lora/model.safetensors"], "remapped to the logical key")
            let path = try XCTUnwrap(files["lora/model.safetensors"])
            XCTAssertTrue(path.hasPrefix(env.root.path), "a store blob: \(path)")
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: path)), TestStoreEnv.data("krea-2-styles:lora/\(style).safetensors", 4096), "the blob of lora/\(style).safetensors")
        }
        XCTAssertNotEqual(loras[0]["files"] as? [String: String], loras[1]["files"] as? [String: String])
        // the base model still travels in `weights`, the styles do not
        let models = try XCTUnwrap((reqs[0]["weights"] as? [String: Any])?["models"] as? [[String: Any]])
        XCTAssertEqual(models.map { $0["modelId"] as? String }, ["krea-2-turbo"])
        await rig.queue.shutdown()
    }

    func testAJobWithoutStylesOrOnlyWeightZeroHasNoLoRAsAndNoSuffix() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env)   // styles are NOT installed: weight 0 styles do not count, so the job still runs
        let plain = try await run(rig, styles: [])
        let zero = try await run(rig, styles: [AppliedStyle(modelId: retro, weight: 0)])
        XCTAssertEqual(plain.status, .completed, plain.error ?? "")
        XCTAssertEqual(zero.status, .completed, zero.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.count, 2)
        for r in reqs {
            XCTAssertNil(r["loras"])
            XCTAssertEqual(r["prompt"] as? String, "a red mug")
        }
        await rig.queue.shutdown()
    }

    func testAStyleThatIsNotInstalledFailsTheJobWithoutSpawningTheEngine() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env)
        let gen = try await run(rig, styles: [AppliedStyle(modelId: retro, weight: 1)])
        XCTAssertEqual(gen.status, .failed)
        XCTAssertTrue(gen.error?.contains("code: weights") == true && gen.error?.contains("not installed") == true, gen.error ?? "")
        XCTAssertEqual(rig.host.starts, 0)
        await rig.queue.shutdown()
    }

    /// Sends one generate line to the FakeQISEngine process and returns its stdout events.
    private func fakeEngineEvents(for request: [String: Any]) throws -> [[String: Any]] {
        let process = Process()
        process.executableURL = try fakeEngineURL()
        let stdin = Pipe(), stdout = Pipe()
        process.standardInput = stdin
        process.standardOutput = stdout
        process.standardError = FileHandle.nullDevice
        process.environment = ["FAKE_ENGINE_STEPS": "1", "FAKE_ENGINE_STEP_DELAY_MS": "1"]
        try process.run()
        var line = try JSONSerialization.data(withJSONObject: request, options: [.sortedKeys])
        line.append(0x0A)
        try stdin.fileHandleForWriting.write(contentsOf: line)
        // Read until the job ends (done or error); `quit` would cancel it.
        var buffer = Data()
        while true {
            let chunk = stdout.fileHandleForReading.availableData
            if chunk.isEmpty { break }
            buffer.append(chunk)
            let text = String(decoding: buffer, as: UTF8.self)
            if text.contains("\"event\":\"done\"") || text.contains("\"event\":\"error\"") { break }
        }
        var quit = try JSONSerialization.data(withJSONObject: ["cmd": "quit"]); quit.append(0x0A)
        try? stdin.fileHandleForWriting.write(contentsOf: quit)
        try? stdin.fileHandleForWriting.close()
        process.waitUntilExit()
        return String(decoding: buffer, as: UTF8.self).split(separator: "\n").compactMap {
            try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
    }

    func testFakeEngineAcceptsAndEchoesLoRAsAndRefusesThemForOtherFamilies() throws {
        let out = tmp.appendingPathComponent("fake.png").path
        func job(family: String, loras: Any) -> [String: Any] {
            ["cmd": "generate", "id": "j1", "family": family, "prompt": "p", "width": 64, "height": 64, "steps": 1,
             "images": [["seed": 1, "out": out]], "loras": loras]
        }
        let loras: [[String: Any]] = [
            ["modelId": "krea-2-styles/retroanime", "weight": 1.0, "files": ["lora/model.safetensors": "/store/blobs/aa"]],
            ["modelId": "krea-2-styles/sunsetblur", "weight": 0.6, "files": ["lora/model.safetensors": "/store/blobs/cc"]],
        ]
        let ok = try fakeEngineEvents(for: job(family: "krea2", loras: loras))
        let done = try XCTUnwrap(ok.first { $0["event"] as? String == "done" })
        let echoed = try XCTUnwrap(done["loras"] as? [[String: Any]])
        XCTAssertEqual(echoed.map { $0["modelId"] as? String }, ["krea-2-styles/retroanime", "krea-2-styles/sunsetblur"])
        XCTAssertEqual(echoed.map { $0["weight"] as? Double }, [1.0, 0.6])

        let other = try fakeEngineEvents(for: job(family: "qwen21", loras: loras))
        let err = try XCTUnwrap(other.first { $0["event"] as? String == "error" })
        XCTAssertEqual(err["code"] as? String, "invalid")
        let badWeight = try fakeEngineEvents(for: job(family: "krea2", loras: [["modelId": "krea-2-styles/retroanime", "weight": 3.0, "files": ["lora/model.safetensors": "/x"]]]))
        XCTAssertEqual(badWeight.first { $0["event"] as? String == "error" }?["code"] as? String, "invalid")
    }

    // MARK: - Store migration

    func testMigrationUpFromVersionTwoKeepsRowsAndAddsTheStylesColumn() throws {
        let root = tmp.appendingPathComponent("migrate", isDirectory: true)
        let paths = Paths(root: root)
        try paths.ensureDirectories()
        // A database exactly as the previous release left it: migrations 1 and 2 only, one generation in it.
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(paths.databaseURL.path, &db), SQLITE_OK)
        for m in Store.migrations where m.version <= 2 {
            XCTAssertEqual(sqlite3_exec(db, m.sql, nil, nil, nil), SQLITE_OK, "migration \(m.version)")
        }
        XCTAssertEqual(sqlite3_exec(db, "PRAGMA user_version = 2;", nil, nil, nil), SQLITE_OK)
        XCTAssertEqual(sqlite3_exec(db, """
            INSERT INTO projects (id, title, created_at, updated_at) VALUES ('p1', 'Old', 1, 1);
            INSERT INTO generations (id, project_id, group_id, prompt, model_id, kind, n, width, height, steps, params, seeds, status, created_at)
            VALUES ('g1', 'p1', 'g1', 'old prompt', 'krea-2-turbo', 'txt2img', 1, 512, 512, 8, '{"sampler":"er_sde"}', '[1]', 'completed', 1);
            """, nil, nil, nil), SQLITE_OK)
        sqlite3_close(db)

        XCTAssertEqual(Store.latestSchemaVersion, 4, "v4 added video (`medium`, `clips`); this file only checks the v3 styles column survives")
        let store = try Store(paths: paths)
        XCTAssertEqual(try store.schemaVersion(), 4)
        let old = try XCTUnwrap(store.getGeneration(id: "g1"))
        XCTAssertEqual(old.prompt, "old prompt")
        XCTAssertEqual(old.styles, [], "a generation from before the migration has no styles")
        XCTAssertEqual(old.params.sampler, "er_sde")

        let styles = [AppliedStyle(modelId: retro, weight: 1.0), AppliedStyle(modelId: sunset, weight: 0.6)]
        let g = try store.appendGeneration(projectID: "p1", prompt: "new", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 8,
                                           seeds: [2], styles: styles)
        XCTAssertEqual(try store.getGeneration(id: g.id)?.styles, styles)
        XCTAssertEqual(try store.listGenerationGroups(projectID: "p1").flatMap(\.generations).map(\.styles), [[], styles])
        store.close()
        let reopened = try Store(paths: paths)
        XCTAssertEqual(try reopened.schemaVersion(), 4)
        XCTAssertEqual(try reopened.getGeneration(id: g.id)?.styles, styles)
    }

    // MARK: - Composer: persistence and Reuse settings

    func testComposerStylesPersistAndReuseSettingsRestoresThemWithoutTouchingThePrompt() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let paths = Paths(root: tmp.appendingPathComponent("app", isDirectory: true))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        XCTAssertTrue(app.supportsStyles, "Krea 2 Turbo shows the Style button")
        XCTAssertTrue(app.composerStyles.isEmpty)

        app.toggleStyle(retro)
        app.toggleStyle(sunset)
        app.setStyleWeight(sunset, 0.62)
        XCTAssertEqual(app.composerStyles, [AppliedStyle(modelId: retro, weight: 1.0), AppliedStyle(modelId: sunset, weight: 0.6)], "default 1.0, slider step 0.05")
        app.setStyleWeight(retro, 9)
        XCTAssertEqual(app.appliedStyle(retro)?.weight, 1.5, "the slider range is 0…1.5")
        app.setStyleWeight(retro, 1.0)

        // persisted with the other composer settings
        let saved = try Settings.load(from: paths.settingsURL)
        XCTAssertEqual(saved.composerStyles, app.composerStyles)
        app.shutdownOnQuit()
        let again = AppModel(paths: paths, modelSource: env.source)
        XCTAssertEqual(again.composerStyles, [AppliedStyle(modelId: retro, weight: 1.0), AppliedStyle(modelId: sunset, weight: 0.6)])

        // another model has no Style button and sends no styles
        again.selectModel("qwen-image-2.1")
        XCTAssertFalse(again.supportsStyles)
        XCTAssertTrue(again.effectiveComposerStyles.isEmpty)
        again.selectModel("krea-2-turbo")

        // Reuse settings: the generation's styles come back; Reuse prompt does not append triggers
        let project = try again.store.createProject(title: "Reuse")
        let gen = try again.store.appendGeneration(
            projectID: project.id, prompt: "a lighthouse", modelID: "krea-2-turbo", n: 1, width: 1024, height: 1024, steps: 8,
            params: GenerationParams(sampler: "er_sde"), seeds: [3], styles: [AppliedStyle(modelId: neon, weight: 0.8)])
        again.clearStyles()
        again.reuseSettings(from: try XCTUnwrap(again.store.getGeneration(id: gen.id)))
        XCTAssertEqual(again.composerStyles, [AppliedStyle(modelId: neon, weight: 0.8)])
        XCTAssertEqual(again.prompt, "a lighthouse", "no trigger in the prompt")
        again.reusePrompt("a lighthouse")
        XCTAssertEqual(again.prompt, "a lighthouse")
        again.shutdownOnQuit()
    }

    func testGatingStatesForTheOneStylesModel() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let paths = Paths(root: tmp.appendingPathComponent("app2", isDirectory: true))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        app.prompt = "a red mug"
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        XCTAssertEqual(app.stylesState, .notInstalled)

        // Cards are pickable without the download; applying one does not start it.
        app.toggleStyle(retro)
        XCTAssertEqual(app.composerStyles.map(\.modelId), [retro])
        XCTAssertEqual(app.stylesState, .notInstalled)
        XCTAssertTrue(app.needsStyleDownload)
        XCTAssertFalse(app.isWaitingForStyle)
        XCTAssertEqual(app.generateButtonTitle, "Download styles")
        XCTAssertEqual(app.stylesSizeLabel.isEmpty, false)

        // Waiting for the running download of another model: disabled "Waiting for styles…"
        app.stylesQueued = true
        XCTAssertEqual(app.stylesState, .waiting)
        XCTAssertTrue(app.isWaitingForStyle); XCTAssertFalse(app.needsStyleDownload)
        XCTAssertEqual(app.generateButtonTitle, "Waiting for styles…")
        app.submitGenerate()
        XCTAssertTrue(app.activeGenerations.isEmpty, "nothing is queued while the styles download")
        app.stylesQueued = false

        // A start that failed: back to "Download styles", the header shows the reason
        app.stylesNotice = "No connection to the model catalogue"
        XCTAssertEqual(app.stylesState, .failed("No connection to the model catalogue"))
        XCTAssertTrue(app.needsStyleDownload)
        app.stylesNotice = nil

        // an applied style at weight 0 needs nothing
        app.setStyleWeight(retro, 0)
        XCTAssertFalse(app.needsStyleDownload)
        XCTAssertEqual(app.generateButtonTitle, "Generate")
        app.setStyleWeight(retro, 1)
        XCTAssertEqual(app.generateButtonTitle, "Download styles")

        // Download styles: the same install the Models sheet row runs, all nine files at once
        app.submitGenerate()
        await app.models.waitForInstall()
        await env.source.reload()
        XCTAssertEqual(app.stylesState, .installed)
        XCTAssertTrue(env.source.models.rows.first { $0.modelIds.contains("krea-2-styles") }?.installedVariant == .native)
        XCTAssertFalse(app.needsStyleDownload)
        XCTAssertEqual(app.generateButtonTitle, "Generate")

        app.shutdownOnQuit()
    }

    func testSubmitGenerateStoresTheUsersPromptAndTheEffectiveStyles() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("krea-2-styles")
        let paths = Paths(root: tmp.appendingPathComponent("app3", isDirectory: true))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        try app.queue.pause()
        app.prompt = "a red mug"
        app.toggleStyle(retro)
        app.toggleStyle(neon)
        app.setStyleWeight(neon, 0)
        XCTAssertFalse(app.needsStyleDownload)
        app.submitGenerate()
        let queued = try XCTUnwrap(try app.store.listQueuedGenerations().first)
        XCTAssertEqual(queued.prompt, "a red mug")
        XCTAssertEqual(queued.styles, [AppliedStyle(modelId: retro, weight: 1.0)], "weight 0 is not part of the generation")
        app.shutdownOnQuit()
    }
}
