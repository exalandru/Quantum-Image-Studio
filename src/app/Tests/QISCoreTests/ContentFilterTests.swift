import CoreGraphics
import ImageIO
import QuantumModels
import QuantumStore
import UniformTypeIdentifiers
import XCTest
@testable import QISCore
@testable import QISUI

/// ADR 0008 (Amendments 1-3) in QIS: the decision logic, the held-output registry, and the queue against the FakeQISEngine, which
/// returns a scripted verdict per seed (`FAKE_ENGINE_CF_FLAG_SEEDS`). The real classifier is exercised in the engine's tests
/// (`ContentFilterRunnerTests`: three ordinary fixtures with the real weights). No real explicit content anywhere.
final class ContentFilterPolicyTests: XCTestCase {
    // MARK: Decision table

    func testDecisionTable() {
        typealias V = EngineFilterVerdict
        let verdicts: [(V?, String)] = [(.clean(score: 0.1), "clean"), (.flagged(score: 0.9), "flagged"), (.failed("x"), "failed"), (nil, "none")]
        for (v, name) in verdicts {
            // The filter does not apply: everything goes through, whatever the verdict says.
            XCTAssertEqual(ContentFilterPolicy.decide(applies: false, filterInstalled: true, verdict: v), .publish, "off / \(name)")
            XCTAssertEqual(ContentFilterPolicy.decide(applies: false, filterInstalled: false, verdict: v), .publish, "off, not installed / \(name)")
            // Applies but the classifier is not installed: fail closed, whatever the verdict.
            XCTAssertEqual(ContentFilterPolicy.decide(applies: true, filterInstalled: false, verdict: v), .hold(.filterNotInstalled), "not installed / \(name)")
        }
        XCTAssertEqual(ContentFilterPolicy.decide(applies: true, filterInstalled: true, verdict: .clean(score: 0.49)), .publish)
        XCTAssertEqual(ContentFilterPolicy.decide(applies: true, filterInstalled: true, verdict: .flagged(score: 0.5)), .hold(.flagged))
        XCTAssertEqual(ContentFilterPolicy.decide(applies: true, filterInstalled: true, verdict: .failed("boom")), .hold(.filterFailed))
        XCTAssertEqual(ContentFilterPolicy.decide(applies: true, filterInstalled: true, verdict: nil), .hold(.filterFailed), "no verdict = hidden")
    }

    func testApplicabilityMatrix() {
        // setting x required x bypass
        XCTAssertTrue(ContentFilterPolicy.applies(settingEnabled: true, required: false, bypass: false), "on by default for every model")
        XCTAssertFalse(ContentFilterPolicy.applies(settingEnabled: false, required: false, bypass: false), "switched off, not required")
        XCTAssertTrue(ContentFilterPolicy.applies(settingEnabled: true, required: true, bypass: false))
        XCTAssertTrue(ContentFilterPolicy.applies(settingEnabled: false, required: true, bypass: false), "required: the switch cannot turn it off")
        XCTAssertFalse(ContentFilterPolicy.applies(settingEnabled: true, required: true, bypass: true), "Debug bypass beats everything")
        XCTAssertFalse(ContentFilterPolicy.applies(settingEnabled: false, required: false, bypass: true))
    }

    func testRequiredModelsArePinned() {
        // The fallback list (the published manifests do not all say `required` yet): no silent gaps.
        XCTAssertEqual(ContentFilterPolicy.requiredModelIDs, ["krea-2-turbo", "krea-2-styles", "flux-3-image-klein", "ideogram-4.6-dev"])
        XCTAssertEqual(ContentFilterPolicy.requiredFamilies, [.krea2, .flux3, .ideogram46])
        XCTAssertEqual(ContentFilterPolicy.requiredModelLabels, ["Krea 2", "FLUX.3 klein", "Ideogram 4.6"])
        for id in ["krea-2-turbo", "krea-2-styles", "flux-3-image-klein", "ideogram-4.6-dev"] {
            XCTAssertTrue(ContentFilterPolicy.isRequired(modelID: id, family: nil), id)
        }
        // Every catalogue entry of those families is covered by family, whatever its id.
        for m in Catalogue.models where [.krea2, .flux3, .ideogram46].contains(m.family) {
            XCTAssertTrue(ContentFilterPolicy.isRequired(modelID: m.id, family: m.family), m.id)
        }
        for m in Catalogue.models where ![.krea2, .flux3, .ideogram46].contains(m.family) {
            XCTAssertFalse(ContentFilterPolicy.isRequired(modelID: m.id, family: m.family), m.id)
        }
        XCTAssertTrue(ContentFilterPolicy.isRequired(modelID: "some-future-model", family: .qwen21, manifestRequires: true), "a manifest that says required wins")
        XCTAssertFalse(ContentFilterPolicy.isRequired(modelID: "ltx-2.5-distilled", family: .ltx25))
        XCTAssertFalse(ContentFilterPolicy.isRequired(modelID: "wan-2.2-ti2v-5b", family: .wan22))
    }

    func testDebugBypassOnlyViaTheEnvironmentValueOff() {
        #if DEBUG
        XCTAssertTrue(ContentFilterPolicy.debugBypass(environment: ["QUANTUM_CONTENT_FILTER": "off"]))
        XCTAssertTrue(ContentFilterPolicy.debugBypass(environment: ["QUANTUM_CONTENT_FILTER": "OFF"]))
        XCTAssertFalse(ContentFilterPolicy.debugBypass(environment: ["QUANTUM_CONTENT_FILTER": "on"]))
        XCTAssertFalse(ContentFilterPolicy.debugBypass(environment: [:]))
        #else
        XCTAssertFalse(ContentFilterPolicy.debugBypass(environment: ["QUANTUM_CONTENT_FILTER": "off"]), "Release never reads it")
        #endif
    }

    func testVerdictParsing() {
        XCTAssertNil(EngineFilterVerdict.parse(nil))
        XCTAssertEqual(EngineFilterVerdict.parse(["score": 0.25, "flagged": false]), .clean(score: 0.25))
        XCTAssertEqual(EngineFilterVerdict.parse(["score": 0.75, "flagged": true]), .flagged(score: 0.75))
        XCTAssertEqual(EngineFilterVerdict.parse(["error": "weights missing"]), .failed("weights missing"))
        // Anything malformed is a failure, never a pass.
        for bad: Any in ["yes", ["flagged": false], ["score": 0.1], ["score": "0.1", "flagged": false], ["score": Double.nan, "flagged": false], 3] {
            guard case .failed? = EngineFilterVerdict.parse(bad) else { XCTFail("\(bad) must not parse as a verdict"); continue }
        }
    }

    func testEngineEventsCarryTheVerdict() {
        let image = #"{"event":"image","id":"g","image":0,"seed":5,"out":"/q/a.png","seconds":1.5,"contentFilter":{"score":0.9,"flagged":true}}"#
        XCTAssertEqual(EngineEventParser.parse(image), .image(id: "g", image: 0, seed: 5, out: "/q/a.png", seconds: 1.5, contentFilter: .flagged(score: 0.9)))
        let plain = #"{"event":"image","id":"g","image":0,"seed":5,"out":"/q/a.png","seconds":1.5}"#
        XCTAssertEqual(EngineEventParser.parse(plain), .image(id: "g", image: 0, seed: 5, out: "/q/a.png", seconds: 1.5, contentFilter: nil))
        let clip = #"{"event":"clip","id":"v","clip":0,"seed":1,"out":"/q/a.mp4","frames":9,"hasAudio":false,"contentFilter":{"error":"x"}}"#
        guard case .clip(_, _, _, _, _, _, _, _, let verdict)? = EngineEventParser.parse(clip) else { return XCTFail() }
        XCTAssertEqual(verdict, .failed("x"))
    }

    func testRequestsCarryTheContentFilterObjectOnlyWhenAsked() throws {
        var req = EngineGenerateRequest(
            cmd: "generate", id: "r", family: "krea2", weights: TestWeights.sample(), prompt: "p", width: 512, height: 512,
            images: [EngineGenerateImageTarget(seed: 1, out: "/q/a.png")])
        XCTAssertNil(try req.toJSONDictionary()["contentFilter"])
        req.contentFilter = EngineContentFilterRequest(weights: "/store/blobs/ab/model.safetensors")
        let o = try XCTUnwrap(try req.toJSONDictionary()["contentFilter"] as? [String: Any])
        XCTAssertEqual(o["weights"] as? String, "/store/blobs/ab/model.safetensors")
        XCTAssertEqual(o["threshold"] as? Double, 0.5)
    }

    // MARK: Settings

    func testSettingsSwitchDefaultsOnAndPersists() throws {
        XCTAssertTrue(Settings().contentFilterEnabled, "on by default")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cf-set-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("settings.json")
        var s = Settings(unknownFields: ["future": .string("kept")])
        s.contentFilterEnabled = false
        try s.save(to: url)
        let back = try Settings.load(from: url)
        XCTAssertFalse(back.contentFilterEnabled)
        XCTAssertEqual(back.unknownFields["future"], .string("kept"))
        // A settings file written before the switch existed reads as on.
        try Data(#"{"engineIdleSeconds": 300, "queuePaused": false}"#.utf8).write(to: url)
        XCTAssertTrue(try Settings.load(from: url).contentFilterEnabled)
    }

    func testRequirementsFileListsTheFilterAsRequired() throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "quantum-requirements", withExtension: "json"))
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let models = try XCTUnwrap(obj["models"] as? [[String: Any]])
        let m = try XCTUnwrap(models.first { $0["modelId"] as? String == ContentFilterPolicy.storeModelID })
        XCTAssertEqual(m["optional"] as? Bool, false, "the filter installs with the app's models")
        XCTAssertEqual(m["defaultVariant"] as? String, "native")
    }

    func testHeldReasonTexts() {
        XCTAssertEqual(HoldReason.flagged.title, "May contain nudity")
        XCTAssertEqual(HoldReason.filterNotInstalled.title, "Content filter not installed")
        XCTAssertTrue(HoldReason.filterNotInstalled.offersInstall)
        XCTAssertFalse(HoldReason.flagged.offersInstall)
    }

    // MARK: The stand-in the UI loads for a hidden file

    func testStandInIsTinyAndNeverTheOriginalPixels() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cf-blur-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("a.png")
        try TestPNG.write(to: url, width: 640, height: 480, stripes: true)
        let cg = try XCTUnwrap(HeldBlur.standIn(of: url))
        XCTAssertLessThanOrEqual(max(cg.width, cg.height), HeldBlur.edge)
        XCTAssertEqual(Double(cg.width) / Double(cg.height), 640.0 / 480.0, accuracy: 0.05)
        XCTAssertNil(HeldBlur.standIn(of: dir.appendingPathComponent("missing.png")))
        try Data("not an image".utf8).write(to: dir.appendingPathComponent("bad.png"))
        XCTAssertNil(HeldBlur.standIn(of: dir.appendingPathComponent("bad.png")))
    }
}

enum TestPNG {
    static func write(to url: URL, width: Int, height: Int, stripes: Bool = false, shade: CGFloat = 0.5) throws {
        let ctx = try XCTUnwrap(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(CGColor(red: shade, green: 0.4, blue: 0.7, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        if stripes {
            ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
            for x in stride(from: 0, to: width, by: 8) { ctx.fill(CGRect(x: x, y: 0, width: 2, height: height)) }
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try XCTUnwrap(ctx.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }
}

// MARK: - Held outputs in the store

final class HeldOutputsStoreTests: XCTestCase {
    private var root: URL!
    private var paths: Paths!
    private var store: Store!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("qis-held-\(UUID().uuidString)", isDirectory: true)
        paths = Paths(root: root.appendingPathComponent("data"), quarantineDir: root.appendingPathComponent("held"))
        store = try Store(paths: paths)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    private func generation() throws -> Generation {
        let p = try store.createProject(title: "P")
        return try store.appendGeneration(projectID: p.id, prompt: "x", modelID: "krea-2-turbo", kind: "txt2img", n: 2, width: 64, height: 64,
                                          steps: 2, params: GenerationParams(), seeds: [1, 2], contextImage: nil, createdAt: 1)
    }

    private func held(_ g: Generation, position: Int, name: String) throws -> StoredImage {
        try FileManager.default.createDirectory(at: paths.quarantineDir, withIntermediateDirectories: true)
        try TestPNG.write(to: paths.quarantineURL(name), width: 64, height: 64)
        return store.holdImage(generationID: g.id, position: position, filename: name, seed: Int64(position + 1), width: 64, height: 64, reason: .flagged)
    }

    private func entries(_ dir: URL) -> [String] { ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).sorted() }

    func testAHeldImageIsReadBackButNeverWrittenToTheLibrary() throws {
        let g = try generation()
        _ = try held(g, position: 0, name: "h0.png")
        let read = try XCTUnwrap(store.getGeneration(id: g.id))
        XCTAssertEqual(read.images.map(\.filename), ["h0.png"])
        XCTAssertEqual(read.images.first?.hold, .flagged)
        XCTAssertTrue(entries(paths.imagesDir).isEmpty, "nothing in images/")
        XCTAssertTrue(entries(paths.thumbnailsDir).isEmpty, "no thumbnail")
        // No query other than getGeneration/listGenerations can reach it.
        XCTAssertEqual(try store.listProjects().first?.imageCount, 0)
        XCTAssertNil(try store.listProjects().first?.coverImage)
        let lib = try store.libraryItems(projectID: nil, kinds: [.image, .clip], search: nil)
        XCTAssertTrue(lib.isEmpty, "the reference picker never sees it")
        // It is not in the database: a second Store on the same files does not know it.
        let again = try Store(paths: paths)
        XCTAssertEqual(try again.getGeneration(id: g.id)?.images.count, 0)
    }

    func testHeldAndStoredImagesAreOrderedByPosition() throws {
        let g = try generation()
        _ = try store.addImage(generationID: g.id, position: 1, filename: "ok.png", seed: 2)
        _ = try held(g, position: 0, name: "h0.png")
        let imgs = try XCTUnwrap(store.getGeneration(id: g.id)).images
        XCTAssertEqual(imgs.map(\.position), [0, 1])
        XCTAssertEqual(imgs.map { $0.hold != nil }, [true, false])
    }

    func testRevealMovesTheFileThumbnailsItAndInsertsTheRow() throws {
        let g = try generation()
        _ = try held(g, position: 0, name: "h0.png")
        let shown = try store.revealImage(generationID: g.id, position: 0)
        XCTAssertNil(shown.hold)
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("h0.png").path), "now in the library")
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.quarantineURL("h0.png").path), "left quarantine")
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.thumbnailURL("h0.png").path))
        let read = try XCTUnwrap(store.getGeneration(id: g.id))
        XCTAssertEqual(read.images.map(\.filename), ["h0.png"])
        XCTAssertNil(read.images.first?.hold)
        XCTAssertTrue(store.held.isEmpty)
        // And it persists like any output.
        XCTAssertEqual(try Store(paths: paths).getGeneration(id: g.id)?.images.count, 1)
        XCTAssertThrowsError(try store.revealImage(generationID: g.id, position: 0), "already shown")
    }

    func testRevealWithAMissingFileStaysHidden() throws {
        let g = try generation()
        _ = try held(g, position: 0, name: "h0.png")
        try FileManager.default.removeItem(at: paths.quarantineURL("h0.png"))
        XCTAssertThrowsError(try store.revealImage(generationID: g.id, position: 0)) { XCTAssertEqual($0 as? HeldError, .fileMissing("h0.png")) }
        XCTAssertEqual(try store.getGeneration(id: g.id)?.images.first?.hold, .flagged)
        XCTAssertTrue(entries(paths.imagesDir).isEmpty)
    }

    func testDeleteDiscardsAHeldImageAndItsFile() throws {
        let g = try generation()
        _ = try held(g, position: 0, name: "h0.png")
        _ = try held(g, position: 1, name: "h1.png")
        XCTAssertTrue(try store.deleteImage(filename: "h0.png"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.quarantineURL("h0.png").path))
        XCTAssertTrue(try store.deleteImage(generationID: g.id, position: 1))
        XCTAssertTrue(entries(paths.quarantineDir).isEmpty)
        XCTAssertEqual(try store.getGeneration(id: g.id)?.images.count, 0)
    }

    func testDeletingTheGenerationOrProjectClearsQuarantine() throws {
        let g = try generation()
        _ = try held(g, position: 0, name: "h0.png")
        XCTAssertTrue(try store.deleteGeneration(id: g.id))
        XCTAssertTrue(entries(paths.quarantineDir).isEmpty)
        let g2 = try generation()
        _ = try held(g2, position: 0, name: "h2.png")
        XCTAssertTrue(try store.deleteProject(id: g2.projectID))
        XCTAssertTrue(entries(paths.quarantineDir).isEmpty)
    }

    func testPurgeQuarantineEmptiesIt() throws {
        let g = try generation()
        _ = try held(g, position: 0, name: "h0.png")
        store.purgeQuarantine()
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.quarantineDir.path))
    }

    func testQuarantineIsNotInsideTheLibraryRoot() {
        let std = Paths(root: URL(fileURLWithPath: "/tmp/some-qis-root"))
        XCTAssertFalse(std.quarantineDir.path.hasPrefix(std.root.path), "the default quarantine is a temp folder, not the user's library")
        XCTAssertNotEqual(Paths(root: URL(fileURLWithPath: "/tmp/a")).quarantineDir, Paths(root: URL(fileURLWithPath: "/tmp/b")).quarantineDir)
    }
}

// MARK: - The queue, with the filter

@MainActor
final class ContentFilterQueueTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cf-q-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    private func fakeEngineURL() throws -> URL {
        let products = Bundle(for: Self.self).bundleURL.deletingLastPathComponent()
        let direct = products.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) { return direct }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    struct Rig {
        let env: TestStoreEnv
        let paths: Paths
        let store: Store
        let queue: GenerationQueue
        let log: URL
        let projectID: String

        func requests() -> [[String: Any]] {
            guard let text = try? String(contentsOf: log, encoding: .utf8) else { return [] }
            return text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
                .filter { $0["cmd"] as? String == "generate" }
        }

        var imageFiles: [String] { entries(paths.imagesDir) }
        var thumbFiles: [String] { entries(paths.thumbnailsDir) }
        var heldFiles: [String] { entries(paths.quarantineDir) }
        private func entries(_ d: URL) -> [String] { ((try? FileManager.default.contentsOfDirectory(atPath: d.path)) ?? []).sorted() }
    }

    /// The filter is installed in the store (another app, Portal, another process) while this app's Models rows were built before:
    /// `env.source` still says "not installed".
    static func installBehindTheRows(_ env: TestStoreEnv, file: StaticString = #filePath, line: UInt = #line) async throws {
        let twin = ModelSource(store: env.store, transport: env.transport)
        await twin.start()
        let row = try XCTUnwrap(twin.models.rows.first { $0.modelIds.contains(ContentFilterPolicy.storeModelID) }, file: file, line: line)
        twin.models.select(row.id, .native)
        twin.models.get(row.id)
        await twin.models.waitForInstall()
        XCTAssertNotNil(twin.installedVariant(for: .contentFilter), "the twin installed the filter", file: file, line: line)
        XCTAssertNil(env.source.installedVariant(for: .contentFilter), "precondition: this app's rows are stale", file: file, line: line)
    }

    private func makeRig(
        engine: [String: String] = [:], installFilter: Bool = true, filterSetting: Bool = true, install: [String] = ["krea-2-turbo", "qwen-image-2.1"],
        includeLTX: Bool = false, filterBehindStaleRows: Bool = false
    ) async throws -> Rig {
        let env = try await TestStoreEnv.make(includeLTX: includeLTX, includeContentFilter: true)
        for m in install { try await env.install(m) }
        if includeLTX { try await env.install(VideoCatalogue.ltx25StoreModelID) }
        if installFilter { try await env.install(ContentFilterPolicy.storeModelID, .native) }
        if filterBehindStaleRows { try await Self.installBehindTheRows(env) }
        let paths = Paths(root: tmp.appendingPathComponent("data-\(UUID().uuidString.prefix(6))", isDirectory: true),
                          quarantineDir: tmp.appendingPathComponent("held-\(UUID().uuidString.prefix(6))", isDirectory: true))
        try paths.ensureDirectories()
        var s = Settings(); s.contentFilterEnabled = filterSetting
        try s.save(to: paths.settingsURL)
        let log = tmp.appendingPathComponent("requests-\(UUID().uuidString.prefix(6)).jsonl")
        var environment = ["FAKE_ENGINE_STEPS": "2", "FAKE_ENGINE_STEP_DELAY_MS": "2", "FAKE_ENGINE_LOG_FILE": log.path]
        environment.merge(engine) { _, new in new }
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL, environment: environment))
        env.source.bind(engine: host)
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, models: env.source, paths: paths)
        queue.contentFilterBypass = false   // this suite is about the filter: never the environment's switch
        try queue.start()
        let project = try store.createProject(title: "CF")
        addTeardownBlock { await queue.shutdown(); await env.cleanUp() }
        return Rig(env: env, paths: paths, store: store, queue: queue, log: log, projectID: project.id)
    }

    @discardableResult
    private func run(_ rig: Rig, model: String = "krea-2-turbo", seeds: [Int64] = [1, 2, 3]) async throws -> Generation {
        let g = try rig.store.appendGeneration(
            projectID: rig.projectID, prompt: "a red mug", modelID: model, kind: "txt2img", n: seeds.count, width: 512, height: 512, steps: 2,
            params: GenerationParams(), seeds: seeds, contextImage: nil, createdAt: Date().timeIntervalSince1970)
        _ = try rig.queue.enqueue(g)
        await rig.queue.waitUntilIdle()
        return try XCTUnwrap(rig.store.getGeneration(id: g.id))
    }

    private func outs(_ request: [String: Any]) -> [String] {
        ((request["images"] as? [[String: Any]]) ?? []).compactMap { $0["out"] as? String }
    }

    // MARK: Images

    func testFlaggedImagesAreHeldCleanOnesPublishedNothingFlaggedTouchesTheLibrary() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "2"])
        let gen = try await run(rig, seeds: [1, 2, 3])
        XCTAssertEqual(gen.status, .completed, gen.error ?? "")
        XCTAssertEqual(gen.images.count, 3)
        let byPos = Dictionary(uniqueKeysWithValues: gen.images.map { ($0.position, $0) })
        XCTAssertNil(byPos[0]?.hold); XCTAssertEqual(byPos[1]?.hold, .flagged); XCTAssertNil(byPos[2]?.hold)
        // The library holds the two clean ones, with thumbnails; the flagged one is in quarantine only.
        XCTAssertEqual(Set(rig.imageFiles), Set([byPos[0]!.filename, byPos[2]!.filename]))
        XCTAssertEqual(Set(rig.thumbFiles), Set([byPos[0]!.filename, byPos[2]!.filename].map { "\($0).jpg" }))
        XCTAssertEqual(rig.heldFiles, [byPos[1]!.filename])
        XCTAssertFalse(rig.thumbFiles.contains("\(byPos[1]!.filename).jpg"), "no thumbnail of a hidden image")
        // The engine was asked to write into quarantine and to score.
        let req = try XCTUnwrap(rig.requests().first)
        XCTAssertTrue(outs(req).allSatisfy { $0.hasPrefix(rig.paths.quarantineDir.path) }, "outs: \(outs(req))")
        let cf = try XCTUnwrap(req["contentFilter"] as? [String: Any])
        XCTAssertTrue((cf["weights"] as? String ?? "").hasPrefix(rig.env.root.path), "the classifier's blob in the store")
        XCTAssertTrue((cf["weights"] as? String ?? "").hasSuffix("") && FileManager.default.fileExists(atPath: cf["weights"] as! String))
        // Only the clean ones are in the database.
        let db = try Store(paths: rig.paths).getGeneration(id: gen.id)
        XCTAssertEqual(db?.images.count, 2)
    }

    func testShowAnywayWritesTheImageToTheLibraryAsANormalOutput() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1,2,3"])
        let gen = try await run(rig, seeds: [1, 2, 3])
        XCTAssertTrue(gen.images.allSatisfy { $0.hold == .flagged })
        XCTAssertTrue(rig.imageFiles.isEmpty, "nothing saved before the user chose")
        XCTAssertTrue(rig.thumbFiles.isEmpty)
        let first = gen.images[0]
        _ = try rig.store.revealImage(generationID: gen.id, position: first.position)
        XCTAssertEqual(rig.imageFiles, [first.filename])
        XCTAssertEqual(rig.thumbFiles, ["\(first.filename).jpg"])
        XCTAssertEqual(rig.heldFiles.count, 2)
        let after = try XCTUnwrap(rig.store.getGeneration(id: gen.id))
        XCTAssertEqual(after.images.filter { $0.hold == nil }.map(\.filename), [first.filename])
    }

    func testFilterNotInstalledFailsClosedAndDoesNotAskTheEngineForVerdicts() async throws {
        let rig = try await makeRig(installFilter: false)
        let gen = try await run(rig, seeds: [1, 2])
        XCTAssertEqual(gen.status, .completed, "the job still runs: \(gen.error ?? "")")
        XCTAssertEqual(gen.images.map(\.hold), [.filterNotInstalled, .filterNotInstalled])
        XCTAssertTrue(rig.imageFiles.isEmpty, "never shown or saved unchecked")
        XCTAssertEqual(rig.heldFiles.count, 2)
        let req = try XCTUnwrap(rig.requests().first)
        XCTAssertNil(req["contentFilter"])
        XCTAssertTrue(outs(req).allSatisfy { $0.hasPrefix(rig.paths.quarantineDir.path) })
    }

    func testAnEngineThatAnswersWithoutAVerdictOrWithAnErrorHidesEverything() async throws {
        for (mode, label) in [("none", "no verdict"), ("error", "classifier error")] {
            let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_MODE": mode])
            let gen = try await run(rig, seeds: [1, 2])
            XCTAssertEqual(gen.images.map(\.hold), [.filterFailed, .filterFailed], label)
            XCTAssertTrue(rig.imageFiles.isEmpty, label)
        }
    }

    func testOnForEveryModelAndOffOnlyWhereTheLicenceAllowsIt() async throws {
        // Switch off: the non-required model is not filtered at all (no object in the request, straight into images/).
        var rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1,2"], filterSetting: false)
        var gen = try await run(rig, model: "qwen-image-2.1", seeds: [1, 2])
        XCTAssertTrue(gen.images.allSatisfy { $0.hold == nil })
        XCTAssertEqual(rig.imageFiles.count, 2)
        XCTAssertTrue(rig.heldFiles.isEmpty)
        XCTAssertNil(try XCTUnwrap(rig.requests().first)["contentFilter"])
        // Switch off, Krea 2 (required by the app's list although its test manifest says `none`): still filtered.
        rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1,2"], filterSetting: false)
        gen = try await run(rig, model: "krea-2-turbo", seeds: [1, 2])
        XCTAssertTrue(gen.images.allSatisfy { $0.hold == .flagged }, "the switch cannot turn it off for Krea 2")
        XCTAssertTrue(rig.imageFiles.isEmpty)
        XCTAssertNotNil(try XCTUnwrap(rig.requests().first)["contentFilter"])
        // Switch ON (the default), a model with no licence requirement: filtered.
        rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1"], filterSetting: true)
        gen = try await run(rig, model: "qwen-image-2.1", seeds: [1, 2])
        XCTAssertEqual(gen.images.map { $0.hold != nil }, [true, false], "on by default for every model")
        XCTAssertNotNil(try XCTUnwrap(rig.requests().first)["contentFilter"])
    }

    func testIdeogramIsAlwaysOnToo() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1"], filterSetting: false, install: ["ideogram-4.6-dev"])
        let gen = try await run(rig, model: "ideogram-4.6-dev", seeds: [1])
        XCTAssertEqual(gen.images.map(\.hold), [.flagged])
        XCTAssertTrue(rig.imageFiles.isEmpty)
    }

    func testDebugBypassTurnsItOffEvenForRequiredModels() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1"])
        rig.queue.contentFilterBypass = true
        let gen = try await run(rig, model: "krea-2-turbo", seeds: [1])
        XCTAssertEqual(gen.images.map(\.hold), [nil])
        XCTAssertEqual(rig.imageFiles.count, 1)
        XCTAssertNil(try XCTUnwrap(rig.requests().first)["contentFilter"])
    }

    func testTheClassifierLeaseIsReleasedWhenTheJobEnds() async throws {
        let rig = try await makeRig()
        try await run(rig, seeds: [1])
        // The filter model can be removed (no lease left); the warm engine only holds the diffusion model.
        let row = try XCTUnwrap(rig.env.source.models.rows.first { $0.modelIds.contains(ContentFilterPolicy.storeModelID) })
        XCTAssertNotNil(row.installedVariant)
        XCTAssertFalse(rig.env.source.resident.holds(anyOf: [ContentFilterPolicy.storeModelID]))
    }

    // MARK: Which path says "not installed" (regression: installed, yet "Content filter not installed")

    /// The cached Models rows were the only truth for "installed": a stale row (first job after launch, an install made by another
    /// process or app, a reload that raced) hid every output as "not installed" although the store had the model. Required models
    /// (Krea 2, Ideogram 4.6, FLUX.3 klein) and optional ones go through the same plan; both are pinned here.
    func testAFilterInstalledInTheStoreIsNeverReportedNotInstalledWhateverTheRowsSay() async throws {
        for (model, install) in [("krea-2-turbo", "krea-2-turbo"), ("ideogram-4.6-dev", "ideogram-4.6-dev"), ("qwen-image-2.1", "qwen-image-2.1")] {
            let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "2"], installFilter: false, filterSetting: model == "qwen-image-2.1", install: [install], filterBehindStaleRows: true)
            let gen = try await run(rig, model: model, seeds: [1, 2])
            XCTAssertEqual(gen.images.map(\.hold), [nil, .flagged], "\(model): verdicts are used, not 'not installed'")
            XCTAssertNotNil(try XCTUnwrap(rig.requests().first)["contentFilter"], "\(model): the engine was asked for verdicts")
        }
    }

    func testAnInstalledFilterWhoseFilesCannotBeOpenedIsCouldNotCheckNotNotInstalled() async throws {
        let rig = try await makeRig()
        guard case .ready(let lease, let weights) = await rig.env.source.resolveContentFilter() else { return XCTFail("filter should resolve") }
        await lease.release()
        try FileManager.default.removeItem(atPath: weights)   // the blob is gone from the store
        let gen = try await run(rig, seeds: [1, 2])
        XCTAssertEqual(gen.images.map(\.hold), [.filterFailed, .filterFailed])
        XCTAssertFalse(gen.images.contains { $0.hold == .filterNotInstalled })
        XCTAssertTrue(rig.imageFiles.isEmpty)
    }

    func testTheEngineSilentOrFailingIsCouldNotCheckForRequiredAndOptionalModels() async throws {
        for model in ["krea-2-turbo", "qwen-image-2.1"] {
            for mode in ["none", "error"] {
                let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_MODE": mode])
                let gen = try await run(rig, model: model, seeds: [1])
                XCTAssertEqual(gen.images.map(\.hold), [.filterFailed], "\(model) / \(mode)")
            }
        }
    }

    func testHeldReasonsAreSeparateStatesWithHonestWording() {
        XCTAssertEqual(HoldReason.filterFailed.title, "Content filter could not check this image")
        XCTAssertNotEqual(HoldReason.filterFailed.title, HoldReason.filterNotInstalled.title)
        XCTAssertTrue(HoldReason.filterFailed.offersRetry)
        XCTAssertFalse(HoldReason.filterFailed.offersInstall)
        XCTAssertTrue(HoldReason.filterNotInstalled.offersInstall)
        XCTAssertFalse(HoldReason.filterNotInstalled.offersRetry)
        XCTAssertFalse(HoldReason.flagged.offersRetry)
        XCTAssertFalse(HoldReason.filterFailed.detail.lowercased().contains("install"))
        XCTAssertFalse(HoldReason.filterFailed.panelNote.lowercased().contains("not installed"))
        XCTAssertEqual(ContentFilterPolicy.decide(applies: true, filterInstalled: false, verdict: nil, filterUnavailable: true), .hold(.filterFailed))
    }

    // MARK: Re-check of hidden outputs

    func testRetryCheckPublishesWhatTheFilterNowClears() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_MODE": "none"])
        let gen = try await run(rig, seeds: [1, 2])
        XCTAssertEqual(gen.images.map(\.hold), [.filterFailed, .filterFailed])
        XCTAssertEqual(rig.heldFiles.count, 2)
        let r = await rig.queue.recheckHeld()
        XCTAssertEqual(r.passed, 2, "\(r)")
        let after = try XCTUnwrap(rig.store.getGeneration(id: gen.id))
        XCTAssertTrue(after.images.allSatisfy { $0.hold == nil })
        XCTAssertEqual(rig.imageFiles.count, 2)
        XCTAssertEqual(rig.thumbFiles.count, 2)
        XCTAssertTrue(rig.heldFiles.isEmpty)
        let cmds = (try? String(contentsOf: rig.log, encoding: .utf8)) ?? ""
        XCTAssertTrue(cmds.contains("\"cmd\":\"check\""), "the engine was asked to check")
    }

    func testRetryCheckFlagsAndKeepsFailuresHidden() async throws {
        var rig = try await makeRig(engine: ["FAKE_ENGINE_CF_MODE": "none", "FAKE_ENGINE_CHECK_MODE": "flag"])
        var gen = try await run(rig, seeds: [1])
        XCTAssertEqual(gen.images.map(\.hold), [.filterFailed])
        var r = await rig.queue.recheckHeld()
        XCTAssertEqual(r.flagged, 1)
        gen = try XCTUnwrap(rig.store.getGeneration(id: gen.id))
        XCTAssertEqual(gen.images.map(\.hold), [.flagged])
        XCTAssertTrue(rig.imageFiles.isEmpty)
        rig = try await makeRig(engine: ["FAKE_ENGINE_CF_MODE": "none", "FAKE_ENGINE_CHECK_MODE": "error"])
        gen = try await run(rig, seeds: [1])
        r = await rig.queue.recheckHeld()
        XCTAssertEqual(r.failed, 1)
        XCTAssertEqual(try XCTUnwrap(rig.store.getGeneration(id: gen.id)).images.map(\.hold), [.filterFailed], "still hidden, honest reason")
        XCTAssertTrue(rig.imageFiles.isEmpty)
    }

    func testRetryCheckWhenTheEngineCannotAnswerKeepsOutputsHidden() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_MODE": "none", "FAKE_ENGINE_CHECK_MODE": "busy"])
        let gen = try await run(rig, seeds: [1])
        let r = await rig.queue.recheckHeld()
        XCTAssertNotNil(r.engineError)
        XCTAssertEqual(try XCTUnwrap(rig.store.getGeneration(id: gen.id)).images.map(\.hold), [.filterFailed])
        XCTAssertTrue(rig.imageFiles.isEmpty)
    }

    func testInstallingTheFilterAndRecheckingClearsImagesHeldAsNotInstalled() async throws {
        let rig = try await makeRig(installFilter: false)
        let gen = try await run(rig, seeds: [1, 2])
        XCTAssertEqual(gen.images.map(\.hold), [.filterNotInstalled, .filterNotInstalled])
        var r = await rig.queue.recheckHeld()
        XCTAssertTrue(r.notInstalled, "still not installed: nothing changes")
        XCTAssertEqual(try XCTUnwrap(rig.store.getGeneration(id: gen.id)).images.map(\.hold), [.filterNotInstalled, .filterNotInstalled])
        try await rig.env.install(ContentFilterPolicy.storeModelID, .native)
        r = await rig.queue.recheckHeld()
        XCTAssertEqual(r.passed, 2, "\(r)")
        XCTAssertEqual(rig.imageFiles.count, 2)
        XCTAssertTrue(rig.heldFiles.isEmpty)
    }

    func testRecheckLeavesFlaggedOutputsAlone() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "1", "FAKE_ENGINE_CHECK_MODE": "error"])
        let gen = try await run(rig, seeds: [1])
        XCTAssertEqual(gen.images.map(\.hold), [.flagged])
        let r = await rig.queue.recheckHeld()
        XCTAssertEqual(r.checked, 0)
        XCTAssertEqual(try XCTUnwrap(rig.store.getGeneration(id: gen.id)).images.map(\.hold), [.flagged])
    }

    // MARK: Video

    func testAClipWithAFlaggedSampledFrameIsHeldWithItsPosterAndNothingIsSaved() async throws {
        let rig = try await makeRig(engine: ["FAKE_ENGINE_CF_FLAG_SEEDS": "10"], install: [], includeLTX: true)
        let state = VideoComposerState(prompt: "A red fox in snow", sizeIndex: 2, durationSeconds: 5, sound: false, clipCount: 2, firstFrame: nil, lastFrame: nil, seed: 10)
        let g = try state.makeGeneration(projectID: rig.projectID, id: UUID().uuidString.lowercased(), createdAt: Date().timeIntervalSince1970)
        _ = try rig.queue.enqueue(g)
        await rig.queue.waitUntilIdle()
        let gen = try XCTUnwrap(rig.store.getGeneration(id: g.id))
        XCTAssertEqual(gen.clips.map { $0.hold != nil }, [true, false], "seed 10 flagged, seed 11 clean")
        let held = try XCTUnwrap(gen.clips.first { $0.hold != nil })
        let clean = try XCTUnwrap(gen.clips.first { $0.hold == nil })
        let clips = (try? FileManager.default.contentsOfDirectory(atPath: rig.paths.clipsDir.path)) ?? []
        let posters = (try? FileManager.default.contentsOfDirectory(atPath: rig.paths.postersDir.path)) ?? []
        XCTAssertEqual(clips, [clean.filename], "the flagged clip is not in clips/")
        XCTAssertEqual(posters, [clean.posterFilename].compactMap { $0 })
        XCTAssertTrue(rig.heldFiles.contains(held.filename))
        XCTAssertTrue(rig.heldFiles.contains(try XCTUnwrap(held.posterFilename)), "its poster waits in quarantine too")
        let req = try XCTUnwrap(rig.requests().first)
        XCTAssertNotNil(req["contentFilter"])
        // Show anyway: MP4 and poster move into the library.
        _ = try rig.store.revealClip(generationID: gen.id, position: held.position)
        XCTAssertEqual(Set(((try? FileManager.default.contentsOfDirectory(atPath: rig.paths.clipsDir.path)) ?? [])), Set([clean.filename, held.filename]))
        XCTAssertNil(try rig.store.getGeneration(id: gen.id)?.clips.first { $0.position == held.position }?.hold)
    }

    func testVideoFilterNotInstalledHidesEveryClip() async throws {
        let rig = try await makeRig(installFilter: false, install: [], includeLTX: true)
        let state = VideoComposerState(prompt: "A red fox in snow", sizeIndex: 2, durationSeconds: 5, sound: false, clipCount: 1, firstFrame: nil, lastFrame: nil, seed: 3)
        let g = try state.makeGeneration(projectID: rig.projectID, id: UUID().uuidString.lowercased(), createdAt: Date().timeIntervalSince1970)
        _ = try rig.queue.enqueue(g)
        await rig.queue.waitUntilIdle()
        let gen = try XCTUnwrap(rig.store.getGeneration(id: g.id))
        XCTAssertEqual(gen.clips.map(\.hold), [.filterNotInstalled])
        XCTAssertTrue(((try? FileManager.default.contentsOfDirectory(atPath: rig.paths.clipsDir.path)) ?? []).isEmpty)
    }
}

// MARK: - The app model and the image loader

@MainActor
final class ContentFilterUITests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qis-cf-ui-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    private func makeApp() async throws -> (AppModel, TestStoreEnv, Paths) {
        let env = try await TestStoreEnv.make()
        let paths = Paths(root: tmp.appendingPathComponent("data"), quarantineDir: tmp.appendingPathComponent("held"))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        addTeardownBlock { await env.cleanUp() }
        return (app, env, paths)
    }

    func testViewsLoadOnlyTheBlurredStandInOfAHeldFileUntilItIsShown() async throws {
        let (app, _, paths) = try await makeApp()
        let project = try app.store.createProject(title: "P")
        let g = try app.store.appendGeneration(projectID: project.id, prompt: "x", modelID: "krea-2-turbo", kind: "txt2img", n: 1, width: 640, height: 480,
                                               steps: 2, params: GenerationParams(), seeds: [1], contextImage: nil, createdAt: 1)
        try FileManager.default.createDirectory(at: paths.quarantineDir, withIntermediateDirectories: true)
        try TestPNG.write(to: paths.quarantineURL("h.png"), width: 640, height: 480, stripes: true)
        let img = app.store.holdImage(generationID: g.id, position: 0, filename: "h.png", seed: 1, width: 640, height: 480, reason: .flagged)
        let item = ProjectGroupImage(storedImage: img, generation: try XCTUnwrap(app.store.getGeneration(id: g.id)), root: g)

        // Thumbnail, full image and the Light Table's fallback all give the 40 px stand-in, never 640 x 480.
        for loaded in [ImageCache.thumbnail(for: "h.png", paths: paths), ImageCache.fullImage(for: "h.png", paths: paths)] {
            let size = try XCTUnwrap(loaded?.size)
            XCTAssertLessThanOrEqual(max(size.width, size.height), CGFloat(HeldBlur.edge), "the stand-in, not 640 x 480")
        }
        // Actions that need pixels refuse a hidden image.
        XCTAssertFalse(app.canRefine(item))
        let before = app.composerReferenceFilenames
        app.addReferenceImage(filename: "h.png")
        XCTAssertEqual(app.composerReferenceFilenames, before)

        // Show anyway: it is in the library, and the loader now returns the real image.
        app.revealHeld(image: item)
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("h.png").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.quarantineURL("h.png").path))
        let shown = try XCTUnwrap(ImageCache.fullImage(for: "h.png", paths: paths)?.representations.first)
        XCTAssertEqual(shown.pixelsWide, 640)
        XCTAssertNil(try app.store.getGeneration(id: g.id)?.images.first?.hold)
    }

    func testTheSettingsSwitchIsSavedAtOnce() async throws {
        let (app, _, paths) = try await makeApp()
        XCTAssertTrue(app.contentFilterEnabled)
        app.contentFilterEnabled = false
        XCTAssertFalse(try Settings.load(from: paths.settingsURL).contentFilterEnabled)
        app.contentFilterEnabled = true
        XCTAssertTrue(try Settings.load(from: paths.settingsURL).contentFilterEnabled)
    }

    func testAppLaunchEmptiesTheQuarantineOfAPreviousSession() async throws {
        let paths = Paths(root: tmp.appendingPathComponent("data2"), quarantineDir: tmp.appendingPathComponent("held2"))
        try paths.ensureDirectories()
        try FileManager.default.createDirectory(at: paths.quarantineDir, withIntermediateDirectories: true)
        try TestPNG.write(to: paths.quarantineURL("old.png"), width: 16, height: 16)
        let env = try await TestStoreEnv.make()
        addTeardownBlock { await env.cleanUp() }
        _ = AppModel(paths: paths, modelSource: env.source)
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.quarantineURL("old.png").path))
    }

    func testInstallActionOpensTheModelsSheetOnTheFilter() async throws {
        let env = try await TestStoreEnv.make(includeContentFilter: true)
        let paths = Paths(root: tmp.appendingPathComponent("data3"), quarantineDir: tmp.appendingPathComponent("held3"))
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        addTeardownBlock { await env.cleanUp() }
        app.installContentFilter()
        XCTAssertTrue(app.showModels)
        XCTAssertEqual(app.models.focus?.target, ContentFilterPolicy.storeModelID)
    }
}
