import CoreGraphics
import CryptoKit
import ImageIO
import QuantumModels
import QuantumStore
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

/// QIS on the shared model store (QuantumStore + QuantumModels): the requirements file, the Models rows, the engine job each
/// family receives from installed store models (golden JSON, blob paths normalised), leases, and the engine-side conversion
/// contract. Everything runs on an in-memory transport and a temp store root with the FakeQISEngine: no weights, no GPU.
@MainActor
final class StoreJobTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-store-jobs-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    // MARK: - Helpers

    private func fakeEngineURL() throws -> URL {
        let productsDir = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let direct = productsDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    private func writePNG(to url: URL, width: Int = 32, height: Int = 32) throws {
        let ctx = try XCTUnwrap(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(CGColor(red: 0.3, green: 0.5, blue: 0.7, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let cg = try XCTUnwrap(ctx.makeImage())
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cg, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }

    /// A queue on a FakeQISEngine that logs every request line.
    private struct Rig {
        let env: TestStoreEnv
        let paths: Paths
        let store: Store
        let host: EngineHost
        let queue: GenerationQueue
        let log: URL
        let projectID: String

        /// The request lines the engine received, in order.
        func requests() throws -> [[String: Any]] {
            guard let text = try? String(contentsOf: log, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        }
    }

    private func makeRig(_ env: TestStoreEnv, engineEnv: [String: String] = [:]) throws -> Rig {
        let paths = Paths(root: tmp.appendingPathComponent("data-\(UUID().uuidString.prefix(6))", isDirectory: true))
        try paths.ensureDirectories()
        let log = tmp.appendingPathComponent("requests-\(UUID().uuidString.prefix(6)).jsonl")
        var environment = ["FAKE_ENGINE_STEPS": "2", "FAKE_ENGINE_STEP_DELAY_MS": "3", "FAKE_ENGINE_LOG_FILE": log.path]
        environment.merge(engineEnv) { _, new in new }
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL, environment: environment))
        env.source.bind(engine: host)
        let store = try Store(paths: paths)
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
        try queue.start()
        let project = try store.createProject(title: "Store jobs")
        return Rig(env: env, paths: paths, store: store, host: host, queue: queue, log: log, projectID: project.id)
    }

    /// Runs one generation job and returns the finished generation.
    @discardableResult
    private func run(_ rig: Rig, model: String, params: GenerationParams = GenerationParams(), context: String? = nil,
                     kind: String = "txt2img", file: StaticString = #filePath, line: UInt = #line) async throws -> Generation {
        let gen = try rig.store.appendGeneration(
            projectID: rig.projectID, prompt: "a red mug", modelID: model, kind: kind, n: 1, width: 512, height: 512, steps: 2,
            params: params, seeds: [7], contextImage: context, createdAt: Date().timeIntervalSince1970)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()
        return try XCTUnwrap(rig.store.getGeneration(id: gen.id), file: file, line: line)
    }

    /// The job's `weights`, with every blob path checked against the bytes the store holds and replaced by `<blob>`.
    private func normalisedWeights(_ request: [String: Any], env: TestStoreEnv, modelDataTag: [String: String] = [:],
                                   file: StaticString = #filePath, line: UInt = #line) throws -> [String: Any] {
        let weights = try XCTUnwrap(request["weights"] as? [String: Any], file: file, line: line)
        XCTAssertEqual(Set(weights.keys), ["models"], "weights carries only `models`", file: file, line: line)
        var models = try XCTUnwrap(weights["models"] as? [[String: Any]], file: file, line: line)
        for i in models.indices {
            let id = try XCTUnwrap(models[i]["modelId"] as? String, file: file, line: line)
            var files = try XCTUnwrap(models[i]["files"] as? [String: String], file: file, line: line)
            for (logical, path) in files {
                XCTAssertTrue(path.hasPrefix(env.root.path), "\(logical): not a store blob: \(path)", file: file, line: line)
                let tag = modelDataTag[id] ?? id
                if logical != "LICENSE" || modelDataTag[id] == nil {
                    XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: path)),
                                   TestStoreEnv.data("\(tag):\(logical)"),
                                   "\(id) \(logical): blob bytes differ from the published file", file: file, line: line)
                }
                files[logical] = "<blob>"
            }
            models[i]["files"] = files
        }
        return ["models": models]
    }

    /// Compares `value` with `Tests/QISCoreTests/Goldens/<name>.json`; `QIS_RECORD_GOLDENS=1` rewrites the file.
    private func assertGolden(_ value: [String: Any], _ name: String, file: StaticString = #filePath, line: UInt = #line) throws {
        let dir = URL(fileURLWithPath: "\(file)").deletingLastPathComponent().appendingPathComponent("Goldens", isDirectory: true)
        let url = dir.appendingPathComponent("\(name).json")
        let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
        if ProcessInfo.processInfo.environment["QIS_RECORD_GOLDENS"] == "1" {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try data.write(to: url)
        }
        let expected = try Data(contentsOf: url)
        let a = try JSONSerialization.jsonObject(with: expected) as? NSDictionary
        let b = try JSONSerialization.jsonObject(with: data) as? NSDictionary
        XCTAssertEqual(a, b, "golden \(name) differs; re-record with QIS_RECORD_GOLDENS=1 and review", file: file, line: line)
    }

    /// The part of a generate request that names what is generated and from which models.
    private func jobShape(_ req: [String: Any], env: TestStoreEnv, tags: [String: String] = [:]) throws -> [String: Any] {
        var out: [String: Any] = [:]
        for key in ["cmd", "family", "variant", "steps", "width", "height", "negativePrompt", "guidance", "sampler", "preset", "target"] {
            if let v = req[key] { out[key] = v }
        }
        if let refs = req["references"] as? [String] { out["references"] = refs.map { _ in "<ref.png>" } }
        out["weights"] = try normalisedWeights(req, env: env, modelDataTag: tags)
        return out
    }

    // MARK: - The requirements file and the Models rows

    func testRequirementsFileIsTheBrief() throws {
        let r = ModelSource.bundledRequirements()
        XCTAssertEqual(r.schema, "quantum-requirements/1")
        XCTAssertEqual(r.models.map(\.modelId), [
            "krea-2-turbo", "krea-2-styles", "qwen-image-2.1", "ideogram-4.6-dev", "flux-3-image-klein", "minimax-h3-image", "qwen3-vl-32b-text-encoder", "anima", "fibo-2-dev", "fibo-2-edit-turbo", "moss-image-sft",
            "ltx-2.5-distilled", "wan-2.2-ti2v-5b", "wan-2.2-i2v-a14b", "skyreels-v3-r2v", "content-filter-freepik", "stylus-4b",
        ])
        XCTAssertTrue(r.models.filter { $0.modelId != "content-filter-freepik" }.allSatisfy(\.optional), "every QIS model is optional but the content filter")
        let filter = try XCTUnwrap(r.models.first { $0.modelId == "content-filter-freepik" })
        XCTAssertFalse(filter.optional, "ADR 0008: the content filter installs with the app's models")
        XCTAssertEqual(filter.defaultVariant, .native)
        XCTAssertEqual(r.models.map(\.section), Array(repeating: "Image models", count: 11) + ["Video models", "Video models", "Video models", "Video models", "Content filter", "Enhance"])
        XCTAssertEqual(r.models.filter { $0.section == "Image models" }.compactMap(\.sectionHint), Array(repeating: "install the ones you create with", count: 11))
        XCTAssertEqual(r.models.filter { $0.group == "H3-Image" }.map(\.modelId), ["minimax-h3-image", "qwen3-vl-32b-text-encoder"], "one Models row for H3-Image and its encoder")
        XCTAssertEqual(r.models.filter { $0.group == "Fibo 2" }.map(\.modelId), ["fibo-2-dev", "fibo-2-edit-turbo"], "one Models row for both Fibo models")
        let byId = Dictionary(uniqueKeysWithValues: r.models.map { ($0.modelId, $0) })
        for id in ["krea-2-turbo", "qwen-image-2.1", "ideogram-4.6-dev", "flux-3-image-klein", "anima", "fibo-2-dev", "fibo-2-edit-turbo"] { XCTAssertEqual(byId[id]?.minRelease, id == "ideogram-4.6-dev" ? 2 : 1, id) }
        XCTAssertEqual(byId["moss-image-sft"]?.minRelease, 2)
        XCTAssertEqual(byId["stylus-4b"]?.minRelease, 1)
        XCTAssertEqual(byId["stylus-4b"]?.defaultVariant, .q8, "D14: the rewriter defaults to q8")
        XCTAssertFalse(r.models.contains { $0.modelId.contains("gemma") }, "the former default rewriter is not a requirement any more")
        XCTAssertNil(byId["realesrgan-x4plus"], "Image Studio no longer upscales: its Real-ESRGAN rows are gone")
        XCTAssertNil(byId["realesrgan-x4plus-anime-6b"])
        XCTAssertEqual(byId["flux-3-image-klein"]?.defaultVariant, .q8, "FLUX.3 klein is published (2026-12-11, catalogue sequence 34)")
        XCTAssertEqual(byId["minimax-h3-image"]?.minRelease, 1, "H3-Image converts on this Mac (A1d)")
        XCTAssertEqual(byId["qwen3-vl-32b-text-encoder"]?.minRelease, 2, "the published encoder it takes its text_encoder from (release 2)")
        XCTAssertEqual(byId["anima"]?.defaultVariant, .q8)
        XCTAssertNil(byId["realesr-general-x4v3"], "realesr-general-* are Upscaler's, not Image Studio's")
        XCTAssertEqual(SuiteApp.qis.bundleId, "com.exalandru.qis")
    }

    func testRowsAreTheRequirementsGroupedBySectionAndTheKeyIsTheBundleId() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let models = env.source.models
        XCTAssertEqual(models.requirementKey, "com.exalandru.qis")
        XCTAssertEqual(models.sections.map(\.title), ["Image models", "Video models", "Content filter", "Enhance"])
        XCTAssertEqual(models.sections[0].hint, "install the ones you create with")
        XCTAssertEqual(models.rows.map(\.id), ["krea-2-turbo", "krea-2-styles", "qwen-image-2.1", "ideogram-4.6-dev", "flux-3-image-klein", "H3-Image", "anima", "Fibo 2", "moss-image-sft", "ltx-2.5-distilled", "wan-2.2-ti2v-5b", "wan-2.2-i2v-a14b", "skyreels-v3-r2v", "content-filter-freepik", "stylus-4b"])
        let fibo = try XCTUnwrap(models.row("Fibo 2"))
        XCTAssertEqual(fibo.modelIds, ["fibo-2-dev", "fibo-2-edit-turbo"])
        XCTAssertFalse(fibo.isRequired); XCTAssertEqual(fibo.variants, [.q8])
        XCTAssertNil(models.row("realesrgan-x4plus"))
        // 96 GB in the fixture: the footprint table recommends q8 for Krea
        XCTAssertEqual(models.row("krea-2-turbo")?.recommended, .q8, "96 GB: the footprint table recommends q8")
        XCTAssertEqual(models.selection["krea-2-turbo"], .q8)
    }

    func testInstallRecordsTheRequirementUnderTheBundleIdWithTheCatalogueRelease() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("moss-image-sft")
        let installs = try await env.store.installs()
        XCTAssertEqual(installs.requirements, [InstallRequirement(app: "com.exalandru.qis", modelId: "moss-image-sft", variant: .q8, minRelease: 2)])
        XCTAssertNotNil(env.source.installedVariant(for: ModelNeed(modelIds: ["moss-image-sft"], title: "MOSS")))
    }

    // MARK: - The need of each family

    func testModelNeedPerFamilyAndFiboVariant() throws {
        func ids(_ id: String, _ variant: String? = nil) -> [String]? { ModelNeed.generation(Catalogue.model(id: id)!, variant: variant)?.modelIds }
        XCTAssertEqual(ids("krea-2-turbo"), ["krea-2-turbo"])
        XCTAssertEqual(ids("qwen-image-2.1"), ["qwen-image-2.1"])
        XCTAssertEqual(ids("ideogram-4.6-dev"), ["ideogram-4.6-dev"])
        XCTAssertEqual(ids("moss-image"), ["moss-image-sft"])
        XCTAssertEqual(ids("flux-3-image-klein"), ["flux-3-image-klein"])
        XCTAssertEqual(ids("fibo-2", "dev"), ["fibo-2-dev"])
        XCTAssertEqual(ids("fibo-2", "turbo"), ["fibo-2-edit-turbo"])
        XCTAssertEqual(ids("fibo-2"), ["fibo-2-dev"], "the entry's default variant is dev")
        XCTAssertEqual(ids("h3-image"), ["minimax-h3-image", "qwen3-vl-32b-text-encoder"], "the converted model first, then the published encoder")
        XCTAssertEqual(ids("anima", "turbo"), ["anima"], "one model; the request's variant picks the DiT")
        XCTAssertEqual(ModelNeed.rewriter.modelIds, ["stylus-4b"])
    }

    // MARK: - Golden jobs through the queue (installed store models → engine request)

    func testGoldenJobKrea2() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env)
        let gen = try await run(rig, model: "krea-2-turbo", params: GenerationParams(sampler: "er_sde"))
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.count, 1)
        let shape = try jobShape(reqs[0], env: env)
        // bits 6 is what the fixture manifest records for its q8 variant: the job takes it from the manifest, not from the variant name
        XCTAssertEqual(((shape["weights"] as? [String: Any])?["models"] as? [[String: Any]])?.first?["bits"] as? Int, 6)
        try assertGolden(shape, "krea2-text-to-image")
        await rig.queue.shutdown()
    }

    func testGoldenJobQwenImageEditWithReferences() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("qwen-image-2.1")
        let rig = try makeRig(env)
        try writePNG(to: rig.paths.imageURL("ref-a.png")); try writePNG(to: rig.paths.imageURL("ref-b.png"))
        let gen = try await run(rig, model: "qwen-image-2.1", params: GenerationParams(referenceImages: ["ref-a.png", "ref-b.png"]),
                                context: "ref-a.png", kind: "edit")
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.count, 1)
        try assertGolden(try jobShape(reqs[0], env: env), "qwen21-edit-references")
        await rig.queue.shutdown()
    }

    func testGoldenJobsFiboDevAndEditTurboEachFromItsOwnModel() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("fibo-2-dev")        // the Fibo 2 row installs both store models
        let rig = try makeRig(env)
        try writePNG(to: rig.paths.imageURL("ref-a.png"))
        let dev = try await run(rig, model: "fibo-2", params: GenerationParams(variant: "dev"))
        let turbo = try await run(rig, model: "fibo-2", params: GenerationParams(variant: "turbo", referenceImages: ["ref-a.png"]), context: "ref-a.png", kind: "edit")
        XCTAssertEqual(dev.status, .completed, dev.error ?? ""); XCTAssertEqual(turbo.status, .completed, turbo.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.count, 2)
        let devShape = try jobShape(reqs[0], env: env), turboShape = try jobShape(reqs[1], env: env)
        func id(_ shape: [String: Any]) -> String? { ((shape["weights"] as? [String: Any])?["models"] as? [[String: Any]])?.first?["modelId"] as? String }
        XCTAssertEqual(id(devShape), "fibo-2-dev"); XCTAssertEqual(id(turboShape), "fibo-2-edit-turbo")
        XCTAssertEqual(devShape["variant"] as? String, "dev"); XCTAssertEqual(turboShape["variant"] as? String, "turbo")
        try assertGolden(devShape, "fibo2-dev"); try assertGolden(turboShape, "fibo2-edit-turbo")
        await rig.queue.shutdown()
    }

    func testGoldenJobMossAndIdeogram46() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("moss-image-sft")
        try await env.install("ideogram-4.6-dev")
        try await env.install("stylus-4b")
        let rig = try makeRig(env)
        let moss = try await run(rig, model: "moss-image")
        XCTAssertEqual(moss.status, .completed, moss.error ?? "")
        // Ideogram 4.6 Dev with Enhance on goes through the rewriter first (a JSON caption), then the generate
        let ideo = try await run(rig, model: "ideogram-4.6-dev", params: GenerationParams(enhance: true))
        XCTAssertEqual(ideo.status, .completed, ideo.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.map { $0["cmd"] as? String }, ["generate", "rewrite", "generate"])
        try assertGolden(try jobShape(reqs[0], env: env), "moss-text-to-image")
        try assertGolden(try jobShape(reqs[1], env: env), "rewrite-stylus")
        try assertGolden(try jobShape(reqs[2], env: env), "ideogram46-text-to-image")
        await rig.queue.shutdown()
    }

    func testIdeogram46WithoutEnhanceSendsThePlainPromptAndNoRewrite() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("ideogram-4.6-dev")
        let rig = try makeRig(env)
        let gen = try await run(rig, model: "ideogram-4.6-dev")
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.map { $0["cmd"] as? String }, ["generate"], "plain text goes to the engine as written")
        XCTAssertEqual(reqs[0]["prompt"] as? String, "a red mug")
        XCTAssertEqual(reqs[0]["family"] as? String, "ideogram46")
        XCTAssertNil(reqs[0]["steps"], "the preset sets the 12 steps; the engine refuses `steps`")
        XCTAssertNil(reqs[0]["negativePrompt"])
        await rig.queue.shutdown()
    }

    func testIdeogram46EditSendsReferencesAndSkipsTheCaptionRewrite() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("ideogram-4.6-dev")
        try await env.install("stylus-4b")
        let rig = try makeRig(env)
        try writePNG(to: rig.paths.imageURL("ref-a.png")); try writePNG(to: rig.paths.imageURL("ref-b.png"))
        // Enhance is on, yet the edit keeps the user's words: the rewriter writes the text-to-image caption, not an `instruction_caption`
        let gen = try await run(rig, model: "ideogram-4.6-dev",
                                params: GenerationParams(referenceImages: ["ref-a.png", "ref-b.png"], enhance: true),
                                context: "ref-a.png", kind: "edit")
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.map { $0["cmd"] as? String }, ["generate"])
        XCTAssertEqual((reqs[0]["references"] as? [String])?.count, 2)
        XCTAssertEqual(reqs[0]["prompt"] as? String, "a red mug")
        await rig.queue.shutdown()
    }

    func testAJobOfTheReplacedIdeogram4FailsThroughTheUnknownModelPath() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let rig = try makeRig(env)
        let gen = try await run(rig, model: "ideogram-4")
        XCTAssertEqual(gen.status, .failed)
        XCTAssertEqual(gen.error, "Unknown model 'ideogram-4'. Ideogram 4 was replaced by Ideogram 4.6 Dev")
        XCTAssertTrue(try rig.requests().isEmpty, "no request reached the engine")
        XCTAssertNil(Catalogue.model(id: "ideogram-4"))
        XCTAssertNil(Catalogue.replacementNote(forModelID: "krea-2-turbo"))
        await rig.queue.shutdown()
    }

    func testAnUpscaleJobIsNeverSentToTheEngine() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let rig = try makeRig(env)
        try writePNG(to: rig.paths.imageURL("src.png"), width: 64, height: 64)
        let gen = try rig.store.appendGeneration(
            projectID: rig.projectID, prompt: "x", modelID: "realesrgan-x4plus", kind: "upscale", n: 1, width: 128, height: 128, steps: 0,
            params: GenerationParams(upscaleScale: 2, upscaleModel: "photo", sourceImageFilename: "src.png"),
            seeds: [1], contextImage: "src.png", createdAt: Date().timeIntervalSince1970)
        try rig.queue.enqueue(gen)
        await rig.queue.waitUntilIdle()
        let done = try XCTUnwrap(rig.store.getGeneration(id: gen.id))
        XCTAssertEqual(done.status, .failed)
        XCTAssertEqual(done.error, "Upscaling moved to Quantum Upscaler")
        XCTAssertTrue(try rig.requests().isEmpty, "no request reached the engine")
        await rig.queue.shutdown()
    }

    func testEnhanceSendsStylusThenGenerates() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("stylus-4b")
        let rig = try makeRig(env)
        let gen = try await run(rig, model: "krea-2-turbo", params: GenerationParams(sampler: "er_sde", enhance: true))
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        let reqs = try rig.requests()
        XCTAssertEqual(reqs.map { $0["cmd"] as? String }, ["rewrite", "generate"])
        let rewrite = try jobShape(reqs[0], env: env)
        let models = try XCTUnwrap((rewrite["weights"] as? [String: Any])?["models"] as? [[String: Any]])
        XCTAssertEqual(models.count, 1)
        XCTAssertEqual(models[0]["modelId"] as? String, "stylus-4b")
        let files = try XCTUnwrap(models[0]["files"] as? [String: String])
        XCTAssertTrue(["model/config.json", "model/model.safetensors", "model/stylus.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"].allSatisfy { files[$0] != nil },
                      "the rewriter reads model/* and tokenizer/* by logical path")
        await rig.queue.shutdown()
    }

    func testAJobForAModelThatIsNotInstalledFailsWithoutSpawningTheEngine() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let rig = try makeRig(env)
        let gen = try await run(rig, model: "krea-2-turbo")
        XCTAssertEqual(gen.status, .failed)
        XCTAssertTrue(gen.error?.contains("code: weights") == true && gen.error?.contains("not installed") == true, gen.error ?? "")
        XCTAssertEqual(rig.host.starts, 0)
        // Fibo turbo needs the turbo model: installing nothing for it is the same refusal
        let turbo = try await run(rig, model: "fibo-2", params: GenerationParams(variant: "turbo"))
        XCTAssertEqual(turbo.status, .failed)
        XCTAssertEqual(rig.host.starts, 0)
        await rig.queue.shutdown()
    }

    // MARK: - H3-Image (two models) and Anima (one model, two DiTs): local-conversion models in the store

    /// Registers a `local-conversion` model the way the on-device flow will (manifest + verified files), standing in for the
    /// converter: the Models sheet cannot drive that install yet (REPORT: STOP), so the test registers it directly.
    private func registerLocalConversion(
        env: TestStoreEnv, modelId: String, family: String, own: [(component: String, path: String)]
    ) async throws {
        var components: [String: ComponentManifest] = [:]
        var verified: [String: VerifiedFile] = [:]
        var total: Int64 = 0
        let work = env.store.layout.tmpDir
        try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
        for (comp, path) in own {
            let data = TestStoreEnv.data("\(modelId):\(path)")
            let f = work.appendingPathComponent(UUID().uuidString)
            try data.write(to: f)
            let sha = CanonicalJSON.sha256Hex(data)
            verified[path] = try env.store.blobs.verify(file: f, expectedBytes: Int64(data.count), expectedSHA256: sha)
            var c = components[comp] ?? ComponentManifest(precision: .q8, files: [])
            c.files.append(FileEntry(path: path, bytes: Int64(data.count), sha256: sha))
            components[comp] = c
            total += Int64(data.count)
        }
        let manifest = ModelManifest(
            modelId: modelId, displayName: modelId, variant: .q8, release: 1, origin: .localConversion,
            engine: Engine(family: family, formatVersion: 1, predicateVersion: 1),
            quantization: Quantization(recipe: "affine-g64", bits: 8, groupSize: 64, componentPrecision: [:]),
            provenance: Provenance(sources: [ProvenanceSource(repo: "upstream/\(modelId)", revision: String(repeating: "a", count: 40))], converter: Converter(repo: "qis", commit: "test"),
                                   createdAt: "2026-12-09T00:00:00Z"),
            license: License(id: "lic-\(modelId)", name: "test", acceptance: .none, contentFilter: .none),
            requires: Requires(storeClient: 1), components: components, files: [:], totalBytes: total)
        _ = try await env.store.registerLocalConversion(manifest: manifest, files: verified, app: TestStoreEnv.bundle, minRelease: 1, licenseAcceptedAt: nil)
        await env.source.reload()
    }

    /// The job `weights` for models held by the store but without a Models row (the local conversions), plus the lease release.
    private func storeWeights(_ env: TestStoreEnv, _ ids: [String]) async throws -> (EngineWeights, [ResolvedModel]) {
        var models: [EngineModelWeights] = [], held: [ResolvedModel] = []
        for id in ids {
            let r = try await env.store.resolve(modelId: id, variant: .q8, app: TestStoreEnv.bundle)
            held.append(r)
            let q = r.manifest.quantization
            models.append(EngineModelWeights(modelId: id, variant: "q8", bits: q?.bits ?? 0, groupSize: q?.groupSize ?? 0,
                                             files: ModelNeed.jobFiles(modelId: id, r.allFiles.mapValues { $0.path })))
        }
        return (EngineWeights(models: models), held)
    }

    func testGoldenJobH3ImageSendsTheConvertedModelAndTheEncoderModel() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await registerLocalConversion(
            env: env, modelId: "minimax-h3-image", family: "h3image",
            own: [("transformer", "transformer/diffusion_pytorch_model-00001-of-00002.safetensors"),
                  ("transformer", "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"),
                  ("vae", "vae/diffusion_pytorch_model.safetensors"), ("tokenizer", "tokenizer/tokenizer.json")])
        // Stand-in for the published encoder model: its own store model (A1a merges the two file maps; paths do not collide)
        try await registerLocalConversion(env: env, modelId: "qwen3-vl-32b-text-encoder", family: "qwen3vl",
                                          own: [("text_encoder", "text_encoder/model.safetensors"), ("text_encoder", "text_encoder/config.json"),
                                                ("tokenizer", "tokenizer/tokenizer.json"), ("tokenizer", "tokenizer/tokenizer_config.json")])
        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image")).runnableCopy
        let need = try XCTUnwrap(ModelNeed.generation(h3, variant: nil))
        XCTAssertEqual(need.modelIds, ["minimax-h3-image", "qwen3-vl-32b-text-encoder"])
        let (weights, held) = try await storeWeights(env, need.modelIds)
        let request = try Catalogue.buildGenerateRequest(
            model: h3, parameters: GenerationParameters(requestID: "h3", prompt: "a red mug", width: 1024, height: 1024),
            weights: weights, images: [EngineGenerateImageTarget(seed: 7, out: "/tmp/h3.png")])
        let json = try request.toJSONDictionary()
        var models = try XCTUnwrap((json["weights"] as? [String: Any])?["models"] as? [[String: Any]])
        XCTAssertEqual(models.map { $0["modelId"] as? String }, ["minimax-h3-image", "qwen3-vl-32b-text-encoder"])
        var all: [String: String] = [:]
        for i in models.indices {
            let id = models[i]["modelId"] as? String ?? ""
            var files = try XCTUnwrap(models[i]["files"] as? [String: String])
            for (logical, path) in files {
                XCTAssertNil(all[logical], "\(logical): two files for one logical path")
                all[logical] = path
                XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: path)), TestStoreEnv.data("\(id):\(logical)"), "\(id) \(logical)")
                files[logical] = "<blob>"
            }
            models[i]["files"] = files
        }
        try assertGolden(["cmd": json["cmd"] as Any, "family": json["family"] as Any, "steps": json["steps"] as Any, "weights": ["models": models]], "h3image-two-models")
        for r in held { try await env.store.release(r) }
    }

    func testGoldenJobAnimaAestheticAndTurboFromOneModel() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await registerLocalConversion(
            env: env, modelId: "anima", family: "anima",
            own: [("text_encoder", "text_encoder/model.safetensors"), ("text_conditioner", "text_conditioner/model.safetensors"),
                  ("transformer_aesthetic", "transformer_aesthetic/diffusion_pytorch_model.safetensors"),
                  ("transformer_turbo", "transformer_turbo/diffusion_pytorch_model.safetensors"),
                  ("vae", "vae/diffusion_pytorch_model.safetensors"), ("tokenizer", "tokenizer/tokenizer.json"),
                  ("t5_tokenizer", "t5_tokenizer/tokenizer.json")])
        let anima = try XCTUnwrap(Catalogue.model(id: "anima")).runnableCopy
        for variant in ["aesthetic", "turbo"] {
            let need = try XCTUnwrap(ModelNeed.generation(anima, variant: variant))
            XCTAssertEqual(need.modelIds, ["anima"])
            let (weights, held) = try await storeWeights(env, need.modelIds)
            let request = try Catalogue.buildGenerateRequest(
                model: anima, parameters: GenerationParameters(requestID: "a-\(variant)", prompt: "a red mug", width: 1024, height: 1024, variant: variant),
                weights: weights, images: [EngineGenerateImageTarget(seed: 7, out: "/tmp/a.png")])
            let json = try request.toJSONDictionary()
            var models = try XCTUnwrap((json["weights"] as? [String: Any])?["models"] as? [[String: Any]])
            XCTAssertEqual(models.count, 1)
            var files = try XCTUnwrap(models[0]["files"] as? [String: String])
            XCTAssertNotNil(files["transformer_aesthetic/diffusion_pytorch_model.safetensors"]); XCTAssertNotNil(files["transformer_turbo/diffusion_pytorch_model.safetensors"])
            for (logical, path) in files {
                XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: path)), TestStoreEnv.data("anima:\(logical)"))
                files[logical] = "<blob>"
            }
            models[0]["files"] = files
            try assertGolden(["cmd": json["cmd"] as Any, "family": json["family"] as Any, "variant": json["variant"] as Any, "steps": json["steps"] as Any,
                              "weights": ["models": models]], "anima-\(variant)")
            for r in held { try await env.store.release(r) }
        }
    }

    // MARK: - Leases (I5)

    private func storeLease(_ env: TestStoreEnv) async -> Int {
        await env.store.currentLease()?.manifests.count ?? 0
    }

    func testAcquireHoldsAStoreLeaseUntilReleased() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("qwen-image-2.1")
        let before = await storeLease(env); XCTAssertEqual(before, 0)
        let need = ModelNeed(modelIds: ["qwen-image-2.1"], title: "Qwen-Image 2.1")
        let lease = try await env.source.acquire(need)
        XCTAssertEqual(lease.heldCount, 1)
        let during = await storeLease(env); XCTAssertEqual(during, 1)
        await lease.release()
        let after = await storeLease(env); XCTAssertEqual(after, 0)
        await lease.release()   // twice is harmless
        let again = await storeLease(env); XCTAssertEqual(again, 0)
    }

    func testAcquireOfAnUninstalledModelThrowsAndLeavesNoLease() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        do { _ = try await env.source.acquire(ModelNeed(modelIds: ["krea-2-turbo"], title: "Krea 2 Turbo")); XCTFail("must throw") } catch {
            XCTAssertEqual(error as? ModelSourceError, .notInstalled("Krea 2 Turbo"))
        }
        do { _ = try await env.source.acquire(ModelNeed(modelIds: ["minimax-h3-image"], title: "H3")); XCTFail("must throw") } catch {
            XCTAssertEqual(error as? ModelSourceError, .notInstalled("H3"), "the H3-Image row exists (A1d) and is not installed")
        }
        do { _ = try await env.source.acquire(ModelNeed(modelIds: ["flux-3-image-klein"], title: "FLUX")); XCTFail("must throw") } catch {
            XCTAssertEqual(error as? ModelSourceError, .notInstalled("FLUX"), "the FLUX row exists (published) and is not installed")
        }
        let n = await storeLease(env); XCTAssertEqual(n, 0)
    }

    func testLeaseIsHeldDuringAJobAndTheWarmEngineKeepsItUntilUnload() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env, engineEnv: ["FAKE_ENGINE_STEP_DELAY_MS": "60", "FAKE_ENGINE_STEPS": "4"])
        let duringBox = LockedBox<Int>(0)
        let token = rig.queue.addProgressObserver { p in
            guard let p, p.step >= 1 else { return }
            let box = duringBox
            Task { box.set(await env.store.currentLease()?.manifests.count ?? 0) }
        }
        defer { rig.queue.removeProgressObserver(token) }
        let gen = try await run(rig, model: "krea-2-turbo", params: GenerationParams(sampler: "er_sde"))
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        XCTAssertEqual(duringBox.get(), 1, "the store saw the job's lease while it ran")
        // Success: the engine keeps the family loaded, so the lease stays with its warm slot
        XCTAssertEqual(rig.host.loadedFamily, "krea2")
        XCTAssertEqual(env.source.resident.heldSlots, [.diffusion])
        let warm = await storeLease(env); XCTAssertEqual(warm, 1)
        // Unload (what removing the model from the sheet asks for first): the lease ends
        await env.source.letGo(["krea-2-turbo"])
        XCTAssertEqual(env.source.resident.heldSlots, [])
        let after = await storeLease(env); XCTAssertEqual(after, 0)
        await rig.queue.shutdown()
    }

    func testLeaseIsReleasedWhenTheJobFails() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env, engineEnv: ["FAKE_ENGINE_MODE": "fail"])
        let gen = try await run(rig, model: "krea-2-turbo", params: GenerationParams(sampler: "er_sde"))
        XCTAssertEqual(gen.status, .failed)
        XCTAssertEqual(env.source.resident.heldSlots, [], "nothing was loaded: nothing stays warm")
        let n = await storeLease(env); XCTAssertEqual(n, 0)
        await rig.queue.shutdown()
    }

    func testLeaseIsReleasedWhenTheJobIsCancelledAndTheEngineExits() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env, engineEnv: ["FAKE_ENGINE_STEP_DELAY_MS": "80", "FAKE_ENGINE_STEPS": "40"])
        let gen = try rig.store.appendGeneration(
            projectID: rig.projectID, prompt: "x", modelID: "krea-2-turbo", n: 1, width: 512, height: 512, steps: 40,
            params: GenerationParams(sampler: "er_sde"), seeds: [1], createdAt: 1)
        let started = LockedBox<Bool>(false)
        let token = rig.queue.addProgressObserver { p in if let p, p.step >= 2 { started.set(true) } }
        defer { rig.queue.removeProgressObserver(token) }
        try rig.queue.enqueue(gen)
        for _ in 0..<200 where !started.get() { try await Task.sleep(nanoseconds: 50_000_000) }
        XCTAssertTrue(started.get())
        let during = await storeLease(env); XCTAssertEqual(during, 1, "the running job holds a lease")
        try rig.queue.cancel(id: gen.id)
        await rig.queue.waitUntilIdle()
        XCTAssertEqual(try rig.store.getGeneration(id: gen.id)?.status, .cancelled)
        // The engine exits (quit / idle / crash): its warm lease goes with it
        await rig.host.stopAndWait()
        for _ in 0..<100 where env.source.resident.heldSlots.isEmpty == false { try await Task.sleep(nanoseconds: 50_000_000) }
        XCTAssertEqual(env.source.resident.heldSlots, [])
        let after = await storeLease(env); XCTAssertEqual(after, 0)
        await rig.queue.shutdown()
    }

    func testRemovingAModelTheWarmEngineHoldsUnloadsItFirst() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        let rig = try makeRig(env)
        let gen = try await run(rig, model: "krea-2-turbo", params: GenerationParams(sampler: "er_sde"))
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        XCTAssertEqual(rig.host.loadedFamily, "krea2")
        let models = env.source.models
        models.requestRemoval("krea-2-turbo")
        XCTAssertNotNil(models.removalPrompt)
        _ = try await models.confirmRemoval()
        XCTAssertNil(rig.host.loadedFamily, "the engine unloaded before the files went")
        XCTAssertEqual(env.source.resident.heldSlots, [])
        let installs = try await env.store.installs()
        XCTAssertTrue(installs.requirements.isEmpty)
        var blobFiles: [String] = []
        for case let u as URL in FileManager.default.enumerator(at: env.store.layout.blobsDir, includingPropertiesForKeys: [.isRegularFileKey])! {
            if (try? u.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true { blobFiles.append(u.lastPathComponent) }
        }
        XCTAssertTrue(blobFiles.isEmpty, "garbage collection removed the blobs after the lease ended: \(blobFiles)")
        await rig.queue.shutdown()
    }

    // MARK: - The engine-side conversion contract (A1a): the client sends upstream files by path, no variant

    func testConvertRequestSendsUpstreamFilesAndNoVariant() async throws {
        let rig = try makeRig(try await TestStoreEnv.make())
        defer { rig.env.cleanUp() }
        let out = tmp.appendingPathComponent("conv-out")
        let upstream = ["transformer_diffusers/diffusion_pytorch_model-00001-of-00012.safetensors": tmp.appendingPathComponent("dl-1"),
                        "vae_diffusers/diffusion_pytorch_model.safetensors": tmp.appendingPathComponent("dl-v")]
        for (_, u) in upstream { try Data("x".utf8).write(to: u) }   // the engine refuses a file that is not on disk (`weights`)
        let req = EngineConvertRequest(
            id: "c1", family: "h3image", modelId: "minimax-h3-image",
            weights: EngineConvertWeights(files: upstream.mapValues(\.path)),
            bits: 8, out: out.path)
        let json = try JSONSerialization.jsonObject(with: try req.toJSONData()) as? [String: Any]
        XCTAssertEqual(json?["cmd"] as? String, "convert")
        XCTAssertNil(json?["variant"], "no variant: Anima converts both DiTs in one run")
        XCTAssertEqual(json?["modelId"] as? String, "minimax-h3-image")
        XCTAssertEqual((json?["weights"] as? [String: Any])?.keys.sorted(), ["files"], "no root / textEncoder / companion")
        let outcome = try await rig.host.convert(req) { _ in }
        guard case .converted(let outPath, let bytes, _, _) = outcome else { return XCTFail("convert failed: \(outcome)") }
        XCTAssertEqual(outPath, out.path); XCTAssertGreaterThan(bytes, 0)
        let record = try Data(contentsOf: out.appendingPathComponent("qis-model.json"))
        let components = (try JSONSerialization.jsonObject(with: record) as? [String: Any])?["components"] as? [String: Any]
        XCTAssertEqual(components?.keys.sorted(), ["tokenizer", "transformer", "vae"], "H3 converts no text encoder")
        let refused = try await rig.host.convert(EngineConvertRequest(id: "c2", family: "krea2", modelId: "krea-2-turbo",
                                                                      weights: EngineConvertWeights(files: ["x": "/y"]), bits: 8, out: out.path + "2")) { _ in }
        guard case .error(let code, _) = refused else { return XCTFail("a published family must be refused") }
        XCTAssertEqual(code, .invalid)
        await rig.queue.shutdown()
    }

    // MARK: - Grep gates (I1): no Hugging Face URL, no models folder in the app sources

    func testNoHuggingFaceURLAndNoModelsDirectoryInTheAppSources() throws {
        let sources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Sources")
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil))
        var checked = 0
        // The single file allowed to name an upstream Hugging Face URL is the pinned upstream download (Anima, later H3-Image).
        let allowed: Set<String> = ["UpstreamDownload.swift"]
        let forbidden = ["huggingface.co", "hf.co/", "hf-mirror", "modelsDirectory", "sourceCacheDirectory", "h3TextEncoderDirectory",
                         "models/rewriter", "upscalers/", ".downloads", "KeychainTokenStore", "HF_TOKEN", "Authorization"]
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            checked += 1
            let text = try String(contentsOf: url, encoding: .utf8)
            for word in forbidden where text.contains(word) {
                // Settings keeps the three retired key names (to drop them on load), nothing else may name them
                if url.lastPathComponent == "Settings.swift", ["modelsDirectory", "sourceCacheDirectory", "h3TextEncoderDirectory"].contains(word) { continue }
                XCTAssertTrue(allowed.contains(url.lastPathComponent), "\(url.lastPathComponent) names `\(word)`")
            }
        }
        XCTAssertGreaterThan(checked, 20)
    }

    func testTheRemovedInstallerTypesAreGone() throws {
        let sources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Sources")
        let gone = ["ModelInstaller", "WeightsDownloader", "WeightsResolver", "SourceCacheCleaner", "HFAccess", "TokenStore", "RewriterInstaller",
                    "InstallModelSheet", "InstallRewriterSheet", "ResolvedWeightPaths", "QISModelManifest", "externalTextEncoder", "companionRepoID",
                    "ensureInstalled", "startUpscalerInstall"]
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil))
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for word in gone { XCTAssertFalse(text.contains(word), "\(url.lastPathComponent) still names \(word)") }
        }
    }

    /// The app's store root is `StoreLocation`'s answer for the same environment and home (variable set, variable absent).
    func testStoreRootFollowsStoreLocation() {
        let home = FileManager.default.temporaryDirectory.appendingPathComponent("qis-home-\(UUID().uuidString)", isDirectory: true)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("qis-scratch-\(UUID().uuidString)", isDirectory: true).path
        let set = [StoreLocation.environmentKey: scratch]
        let withVariable = ModelSource.standard(env: set, home: home).storeRoot
        let withoutVariable = ModelSource.standard(env: [:], home: home).storeRoot
        XCTAssertEqual(withVariable, StoreLocation.resolve(environment: set, home: home))
        XCTAssertEqual(withVariable.path, scratch)
        XCTAssertEqual(withoutVariable, StoreLocation.resolve(environment: [:], home: home))
        XCTAssertEqual(withoutVariable.path, home.appendingPathComponent(StoreLocation.defaultRelativePath).path)
    }
}

/// A tiny lock-protected value for observers that run on other threads.
final class LockedBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T
    init(_ v: T) { value = v }
    func get() -> T { lock.withLock { value } }
    func set(_ v: T) { lock.withLock { value = v } }
}
