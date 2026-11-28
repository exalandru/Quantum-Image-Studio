import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import SQLite3
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

final class RefineTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-r1") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func fakeEngineURL() throws -> URL {
        let bundleURL = Bundle(for: Self.self).bundleURL
        let productsDir = bundleURL.deletingLastPathComponent()
        let direct = productsDir.appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: direct.path) {
            return direct
        }
        let alt = productsDir.deletingLastPathComponent().appendingPathComponent("FakeQISEngine")
        if FileManager.default.isExecutableFile(atPath: alt.path) {
            return alt
        }
        throw XCTSkip("FakeQISEngine binary not found at \(direct.path)")
    }

    private func builtRealEngineURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("engine/.build/release/qis-engine")
    }

    private func writePNG(to url: URL, width: Int, height: Int, seed: UInt8 = 42) throws {
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 3
                rgb[idx + 0] = UInt8((x &+ Int(seed)) & 0xFF)
                rgb[idx + 1] = UInt8((y &+ Int(seed) * 2) & 0xFF)
                rgb[idx + 2] = UInt8(((x ^ y) &+ Int(seed)) & 0xFF)
            }
        }
        let data = Data(rgb)
        let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
        let cgImage = try XCTUnwrap(CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 24,
            bytesPerRow: width * 3,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }

    // MARK: 1. Params round trip with `init`

    func testGenerateRequestInitRoundTrip() throws {
        let weights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/tmp/converted/q8"))
        let targets = [EngineGenerateImageTarget(seed: 123, out: "/tmp/out.png")]
        let initImg = EngineGenerateInit(image: "/tmp/source.png", strength: 0.4)

        // Krea 2 round trip
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let kreaReq = try Catalogue.buildGenerateRequest(
            model: krea,
            parameters: GenerationParameters(
                requestID: "r1-krea",
                prompt: "neon synthwave highway",
                width: 1024,
                height: 1024,
                steps: 8,
                sampler: "er_sde",
                initImage: initImg,
                preview: true
            ),
            weights: weights,
            images: targets
        )
        let kreaData = try kreaReq.toJSONData()
        let kreaDict = try kreaReq.toJSONDictionary()
        let wireInit = try XCTUnwrap(kreaDict["init"] as? [String: Any])
        XCTAssertEqual(wireInit["image"] as? String, "/tmp/source.png")
        XCTAssertEqual(wireInit["strength"] as? Double ?? -1, 0.4, accuracy: 1e-9)
        let decodedKrea = try JSONDecoder().decode(EngineGenerateRequest.self, from: kreaData)
        XCTAssertEqual(decodedKrea, kreaReq)

        // Anima round trip
        let anima = try XCTUnwrap(Catalogue.model(id: "anima"))
        let animaReq = try Catalogue.buildGenerateRequest(
            model: anima,
            parameters: GenerationParameters(
                requestID: "r1-anima",
                prompt: "red fox in snow",
                negativePrompt: "blurry",
                guidance: 4.5,
                width: 1024,
                height: 1024,
                steps: 30,
                variant: "aesthetic",
                initImage: EngineGenerateInit(image: "/tmp/source.png", strength: 0.7),
                preview: true
            ),
            weights: weights,
            images: targets
        )
        let animaDecoded = try JSONDecoder().decode(EngineGenerateRequest.self, from: try animaReq.toJSONData())
        XCTAssertEqual(animaDecoded, animaReq)
        XCTAssertEqual(animaDecoded.initImage, EngineGenerateInit(image: "/tmp/source.png", strength: 0.7))

        // Refusal for non-img2img models
        for unsupportedID in ["qwen-image-2.1", "flux-3-image-klein", "ideogram-4", "h3-image"] {
            let entry = try XCTUnwrap(Catalogue.model(id: unsupportedID))
            XCTAssertThrowsError(
                try Catalogue.buildGenerateRequest(
                    model: entry,
                    parameters: GenerationParameters(
                        requestID: "refuse-\(unsupportedID)",
                        prompt: "test",
                        width: entry.capabilities.sizeRules.defaultWidth,
                        height: entry.capabilities.sizeRules.defaultHeight,
                        initImage: initImg
                    ),
                    weights: weights,
                    images: targets
                )
            ) { error in
                XCTAssertEqual(error as? CatalogueRequestError, .imageToImageUnsupported(modelID: unsupportedID))
            }
        }

        // Invalid init strength / relative path
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: krea,
                parameters: GenerationParameters(
                    requestID: "bad-strength",
                    prompt: "test",
                    width: 1024,
                    height: 1024,
                    initImage: EngineGenerateInit(image: "/tmp/source.png", strength: 1.5)
                ),
                weights: weights,
                images: targets
            )
        ) { error in
            XCTAssertEqual(error as? CatalogueRequestError, .invalidImageStrength(1.5))
        }

        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: krea,
                parameters: GenerationParameters(
                    requestID: "bad-path",
                    prompt: "test",
                    width: 1024,
                    height: 1024,
                    initImage: EngineGenerateInit(image: "relative.png", strength: 0.4)
                ),
                weights: weights,
                images: targets
            )
        ) { error in
            XCTAssertEqual(error as? CatalogueRequestError, .invalidInitImagePath("relative.png"))
        }

        // GenerationParams Codable round trip
        let gp = GenerationParams(
            sampler: "er_sde",
            variant: "turbo",
            guidance: 1.0,
            imageStrength: 0.4,
            sourceGenerationID: "gen-src-1",
            sourceImageFilename: "src-1.png"
        )
        let gpData = try JSONEncoder().encode(gp)
        let gpDecoded = try JSONDecoder().decode(GenerationParams.self, from: gpData)
        XCTAssertEqual(gpDecoded, gp)
    }

    // MARK: 2. Action visibility table per model

    func testActionVisibilityTablePerModel() {
        let expected: [(modelID: String, visible: Bool)] = [
            ("krea-2-turbo", true),
            ("anima", true),
            ("anima-turbo", true),
            ("qwen-image-2.1", false),
            ("flux-3-image-klein", false),
            ("ideogram-4", false),
            ("h3-image", false),
            ("realesrgan-x4plus", false),
            ("realesrgan-x4plus-anime", false),
            ("flux-2-klein", false),
            ("unknown-model", false),
        ]
        for row in expected {
            XCTAssertEqual(
                Catalogue.supportsImageToImage(modelID: row.modelID),
                row.visible,
                "Refine visibility mismatch for model '\(row.modelID)'"
            )
        }
    }

    // MARK: 3. Importer refinement fixture

    func testImporterRefinementFixture() throws {
        let tmp = try makeTempDir("qis-r1-import")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let qdsDir = tmp.appendingPathComponent("qds-playground", isDirectory: true)
        let qdsImages = qdsDir.appendingPathComponent("images", isDirectory: true)
        try FileManager.default.createDirectory(at: qdsImages, withIntermediateDirectories: true)

        try writePNG(to: qdsImages.appendingPathComponent("src.png"), width: 64, height: 64, seed: 10)
        try writePNG(to: qdsImages.appendingPathComponent("ctx-copy.png"), width: 64, height: 64, seed: 10)
        try writePNG(to: qdsImages.appendingPathComponent("refined-1.png"), width: 64, height: 64, seed: 20)
        try writePNG(to: qdsImages.appendingPathComponent("refined-2.png"), width: 64, height: 64, seed: 30)

        let dbPath = qdsDir.appendingPathComponent("playground.db").path
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbPath, &db), SQLITE_OK)
        defer { sqlite3_close(db) }

        let schema = """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE generations (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            group_id TEXT,
            prompt TEXT NOT NULL,
            model TEXT NOT NULL,
            kind TEXT NOT NULL,
            n INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            steps INTEGER NOT NULL,
            steps_from_preset INTEGER NOT NULL DEFAULT 0,
            seeds TEXT NOT NULL,
            image_strength REAL,
            context_image TEXT,
            status TEXT NOT NULL,
            error TEXT,
            created_at REAL NOT NULL,
            started_at REAL,
            finished_at REAL
        );
        CREATE TABLE generation_images (
            generation_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            filename TEXT NOT NULL,
            seed INTEGER NOT NULL
        );
        INSERT INTO sessions VALUES ('sess-1', 'Refine Test', 100.0, 200.0);
        INSERT INTO generations VALUES (
            'gen-src', 'sess-1', 'grp-1', 'a fox in snow', 'krea-2-turbo', 'txt2img',
            1, 1024, 1024, 8, 0, '[42]', NULL, NULL, 'completed', NULL, 101.0, 101.0, 105.0
        );
        INSERT INTO generation_images VALUES ('gen-src', 0, 'src.png', 42);
        INSERT INTO generations VALUES (
            'gen-ref-qds', 'sess-1', 'grp-1', 'a fox in snow', 'krea-2-turbo', 'txt2img',
            1, 1024, 1024, 8, 0, '[42]', 0.4, 'ctx-copy.png', 'completed', NULL, 110.0, 110.0, 113.0
        );
        INSERT INTO generation_images VALUES ('gen-ref-qds', 0, 'refined-1.png', 42);
        INSERT INTO generations VALUES (
            'gen-ref-img2img', 'sess-1', 'grp-2', 'a fox in snow', 'anima-turbo', 'img2img',
            1, 1024, 1024, 10, 0, '[99]', 0.4, 'src.png', 'completed', NULL, 120.0, 120.0, 123.0
        );
        INSERT INTO generation_images VALUES ('gen-ref-img2img', 0, 'refined-2.png', 99);
        """
        XCTAssertEqual(sqlite3_exec(db, schema, nil, nil, nil), SQLITE_OK)

        let paths = Paths(root: tmp.appendingPathComponent("qis-root", isDirectory: true))
        let store = try Store(paths: paths)
        let report = try Importer.importFromQDS(sourceDirectory: qdsDir, into: store)
        XCTAssertEqual(report.generationsImported, 3)

        let refQDS = try XCTUnwrap(try store.getGeneration(id: "gen-ref-qds"))
        XCTAssertTrue(refQDS.isRefinement)
        XCTAssertEqual(refQDS.params.imageStrength ?? -1, 0.4, accuracy: 1e-6)
        XCTAssertEqual(refQDS.params.sourceImageFilename, "src.png")
        XCTAssertEqual(refQDS.params.sourceGenerationID, "gen-src")
        XCTAssertEqual(refQDS.refineSourceFilename, "src.png")
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("ctx-copy.png").path))

        let refImg2Img = try XCTUnwrap(try store.getGeneration(id: "gen-ref-img2img"))
        XCTAssertEqual(refImg2Img.kind, "img2img")
        XCTAssertTrue(refImg2Img.isRefinement)
        XCTAssertEqual(refImg2Img.params.sourceImageFilename, "src.png")
        XCTAssertEqual(refImg2Img.params.sourceGenerationID, "gen-src")
        XCTAssertEqual(refImg2Img.refineSourceFilename, "src.png")
    }

    // MARK: 4. Queue sends `init` over protocol with FakeQISEngine

    func testRefineQueueSendsInitOverProtocol() async throws {
        let tmp = try makeTempDir("qis-r1-fake")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let paths = Paths(root: tmp.appendingPathComponent("qis-root", isDirectory: true))
        try paths.ensureDirectories()
        let store = try Store(paths: paths)

        // Create a valid fake converted krea-2-turbo/q8 directory
        let modelsDir = tmp.appendingPathComponent("models", isDirectory: true)
        let kreaDir = modelsDir.appendingPathComponent("krea-2-turbo/q8", isDirectory: true)
        let payload = Data([0x01, 0x02, 0x03, 0x04])
        let weightURL = kreaDir.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        try FileManager.default.createDirectory(at: weightURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try payload.write(to: weightURL)
        let sha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manifest = QISModelManifest(
            family: "krea2",
            modelId: "krea-2-turbo",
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
        try JSONEncoder().encode(manifest).write(to: kreaDir.appendingPathComponent(QISModelManifest.filename))
        let settings = Settings(modelsDirectory: modelsDir.path)
        try settings.save(to: paths.settingsURL)

        let reqLog = tmp.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_LOG_FILE": reqLog.path,
                "FAKE_ENGINE_STEP_DELAY_MS": "2",
            ],
            readyTimeoutSeconds: 15
        ))
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Refine Queue Test")
        let srcFilename = "src-64.png"
        try writePNG(to: paths.imageURL(srcFilename), width: 64, height: 64, seed: 7)

        let refGen = Generation(
            id: "gen-ref-1",
            projectID: proj.id,
            groupID: "gen-ref-1",
            prompt: "a refined fox",
            modelID: "krea-2-turbo",
            kind: "img2img",
            n: 1,
            width: 512,
            height: 512,
            steps: 8,
            params: GenerationParams(
                sampler: "er_sde",
                imageStrength: 0.4,
                sourceGenerationID: "gen-orig",
                sourceImageFilename: srcFilename
            ),
            seeds: [],
            contextImage: srcFilename,
            createdAt: Date().timeIntervalSince1970
        )

        try queue.enqueue(refGen)
        await queue.waitUntilIdle()

        let completed = try XCTUnwrap(try store.getGeneration(id: refGen.id))
        XCTAssertEqual(completed.status, .completed, "Fake refine failed: \(completed.error ?? "none")")
        XCTAssertTrue(completed.isRefinement)
        XCTAssertEqual(completed.refineSourceFilename, srcFilename)
        XCTAssertEqual(completed.images.count, 1)

        let logged = try String(contentsOf: reqLog, encoding: .utf8)
        let firstLine = try XCTUnwrap(logged.split(separator: "\n").first)
        let obj = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(firstLine.utf8)) as? [String: Any])
        let wireInit = try XCTUnwrap(obj["init"] as? [String: Any])
        XCTAssertEqual(wireInit["image"] as? String, paths.imageURL(srcFilename).path)
        XCTAssertEqual(wireInit["strength"] as? Double ?? -1, 0.4, accuracy: 1e-6)

        await queue.shutdown()
    }

    // MARK: 5. Real engine: refine a real Krea 2 1024x1024 image through the real queue

    func testRealEngineRefineKrea21024() async throws {
        let engineURL = builtRealEngineURL()
        try XCTSkipUnless(
            FileManager.default.isExecutableFile(atPath: engineURL.path),
            "Release qis-engine not built at \(engineURL.path)"
        )
        let modelsDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/models", isDirectory: true)
        let kreaManifest = modelsDir.appendingPathComponent("krea-2-turbo/q8/qis-model.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: kreaManifest.path),
            "Converted krea-2-turbo q8 not present at \(kreaManifest.path)"
        )

        let tmp = try makeTempDir("qis-r1-real")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let paths = Paths(root: tmp.appendingPathComponent("qis-root", isDirectory: true))
        try paths.ensureDirectories()
        let settings = Settings(modelsDirectory: modelsDir.path)
        try settings.save(to: paths.settingsURL)
        let store = try Store(paths: paths)
        let host = EngineHost(config: EngineHost.Config(
            executable: engineURL,
            logURL: paths.engineLogURL,
            environment: ["MLX_CONV_WINOGRAD": "0"],
            readyTimeoutSeconds: 30
        ))
        let queue = GenerationQueue(store: store, engine: host, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Real Refine R1")
        let srcGen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes",
            modelID: "krea-2-turbo",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 8,
            params: GenerationParams(sampler: "er_sde"),
            seeds: [42],
            createdAt: 1
        )
        try store.transitionGeneration(id: srcGen.id, to: .running, now: 2)
        let srcFilename = "krea2-src-1024.png"
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let realKrea1024 = repoRoot.appendingPathComponent("build/agents/s3-bench-1024x1024.png")
        if FileManager.default.fileExists(atPath: realKrea1024.path) {
            try FileManager.default.copyItem(at: realKrea1024, to: paths.imageURL(srcFilename))
        } else {
            try writePNG(to: paths.imageURL(srcFilename), width: 1024, height: 1024, seed: 42)
        }
        try store.addImage(
            generationID: srcGen.id,
            position: 0,
            filename: srcFilename,
            seed: 42,
            width: 1024,
            height: 1024,
            now: 3
        )
        try store.transitionGeneration(id: srcGen.id, to: .completed, now: 4)

        let refID = UUID().uuidString.lowercased()
        let refGen = Generation(
            id: refID,
            projectID: proj.id,
            groupID: refID,
            prompt: srcGen.prompt,
            modelID: "krea-2-turbo",
            kind: "img2img",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 8,
            params: GenerationParams(
                sampler: "er_sde",
                imageStrength: Catalogue.defaultRefineStrength,
                sourceGenerationID: srcGen.id,
                sourceImageFilename: srcFilename
            ),
            seeds: [],
            contextImage: srcFilename,
            createdAt: 10
        )

        let stepLock = NSLock()
        var observedMaxStep = 0
        var observedTotalSteps = 0
        let token = queue.addProgressObserver { prog in
            if let prog, prog.generationID == refGen.id, prog.step > 0 {
                stepLock.withLock {
                    observedMaxStep = max(observedMaxStep, prog.step)
                    observedTotalSteps = prog.steps
                }
            }
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        try queue.enqueue(refGen)
        await queue.waitUntilIdle()
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        queue.removeProgressObserver(token)

        let done = try XCTUnwrap(try store.getGeneration(id: refGen.id))
        XCTAssertEqual(done.status, .completed, "Real Krea 2 refine failed: \(done.error ?? "none")")
        XCTAssertTrue(done.isRefinement)
        XCTAssertEqual(done.refineSourceFilename, srcFilename)
        XCTAssertEqual(done.groupID, refGen.id, "Refine must create a new generation entry")
        XCTAssertEqual(done.images.count, 1)

        let img = try XCTUnwrap(done.images.first)
        XCTAssertEqual(img.width, 1024)
        XCTAssertEqual(img.height, 1024)
        let outURL = paths.imageURL(img.filename)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.thumbnailURL(img.filename).path))

        let srcBytes = try Data(contentsOf: paths.imageURL(srcFilename))
        let outBytes = try Data(contentsOf: outURL)
        XCTAssertNotEqual(srcBytes, outBytes, "Refined PNG must differ from source PNG")

        let (maxStep, totalSteps) = stepLock.withLock { (observedMaxStep, observedTotalSteps) }
        XCTAssertEqual(totalSteps, 5, "Krea 2 8 steps at strength 0.4 must run 5 steps")
        XCTAssertEqual(maxStep, 5)

        print(String(format: "[RealEngineR1] refine(krea2 q8, 1024^2, strength=0.4)=%.2fs steps=%d/%d", elapsed, maxStep, totalSteps))

        await queue.shutdown()
    }
}
