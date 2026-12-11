import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import SQLite3
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

@MainActor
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
        let weights = TestWeights.sample()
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
        let anima = try XCTUnwrap(Catalogue.model(id: "anima")).runnableCopy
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
        for unsupportedID in ["qwen-image-2.1", "flux-3-image-klein", "ideogram-4.6-dev", "h3-image"] {
            let entry = try XCTUnwrap(Catalogue.model(id: unsupportedID)).runnableCopy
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
        // Anima is available (converted on this Mac) and takes an init image; H3-Image is available but takes none.
        let expected: [(modelID: String, visible: Bool)] = [
            ("krea-2-turbo", true),
            ("anima", true),
            ("anima-turbo", true),
            ("qwen-image-2.1", false),
            ("flux-3-image-klein", false),
            ("ideogram-4.6-dev", false),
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

        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")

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
        let queue = GenerationQueue.unfiltered(store: store, engine: host, models: env.source, paths: paths)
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
}
