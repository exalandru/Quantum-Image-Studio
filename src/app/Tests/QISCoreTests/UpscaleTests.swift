import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import SQLite3
import UniformTypeIdentifiers
import XCTest
@testable import QISCore

@MainActor
final class UpscaleTests: XCTestCase {
    private func makeTempDir(_ prefix: String = "qis-u1") throws -> URL {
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


    private func writePNG(to url: URL, width: Int, height: Int, rgb: (UInt8, UInt8, UInt8) = (120, 180, 220)) throws {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let off = (y * width + x) * 4
                pixels[off] = UInt8((Int(rgb.0) + x) % 256)
                pixels[off + 1] = UInt8((Int(rgb.1) + y) % 256)
                pixels[off + 2] = rgb.2
                pixels[off + 3] = 255
            }
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = try XCTUnwrap(CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        let cg = try XCTUnwrap(ctx.makeImage())
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cg, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }

    // MARK: - 1. Upscaler Catalogue & Guard

    func testUpscalerCatalogueNotInGenerationCatalogueOrStatusBar() {
        // Not in generation catalogue (neither available nor planned)
        XCTAssertFalse(Catalogue.models.contains(where: { $0.family == .realesrgan }))
        XCTAssertFalse(Catalogue.models.contains(where: { $0.id.hasPrefix("realesrgan") }))
        let statusBarModels = Catalogue.models.filter { $0.status == .available }
        XCTAssertFalse(statusBarModels.contains(where: { $0.family == .realesrgan }))

        // Upscalers catalogue has photo & illustration with pinned revisions and expected sizes
        XCTAssertEqual(Upscalers.all.map(\.upscalerID), [.photo, .illustration])
        XCTAssertEqual(Upscalers.photo.storeModelId, "realesrgan-x4plus")
        XCTAssertEqual(Upscalers.photo.sizeMB, 34)

        XCTAssertEqual(Upscalers.illustration.storeModelId, "realesrgan-x4plus-anime-6b")
        XCTAssertEqual(Upscalers.illustration.sizeMB, 9)

        // History resolution still recognizes both QDS keys and native IDs with .realesrgan family
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "realesrgan-x4plus").family, .realesrgan)
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "realesrgan-x4plus-anime").family, .realesrgan)
        XCTAssertEqual(Upscalers.tagLabel(scale: 4, modelID: "realesrgan-x4plus"), "×4 · Photo")
        XCTAssertEqual(Upscalers.tagLabel(scale: 2, modelID: "illustration"), "×2 · Illustration")

        // Input-size guard matches engine exact message
        XCTAssertNil(Upscalers.validateInputSize(width: 1024, height: 1024))
        XCTAssertNil(Upscalers.validateInputSize(width: 2048, height: 2048))
        let err = Upscalers.validateInputSize(width: 2049, height: 2048)
        XCTAssertEqual(
            err,
            "input image 2049x2048 exceeds max render budget of 67108864 pixels (at x4 native scale)"
        )
    }

    // MARK: - 2. Default Model Choice Table

    func testDefaultModelChoiceTableAndRememberedPerKind() {
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "anima"), .illustration)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "anima-turbo"), .illustration)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "krea-2-turbo"), .photo)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "qwen-image-2.1"), .photo)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "flux-3-image-klein"), .photo)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "ideogram-4"), .photo)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "h3-image"), .photo)
        XCTAssertEqual(Upscalers.defaultModel(forSourceModelID: "sd35-large"), .photo)

        // Remembered choice per kind overrides default only for that kind
        let remembered = ["anima": "photo"]
        XCTAssertEqual(Upscalers.initialModel(forSourceModelID: "anima", rememberedByKind: remembered), .photo)
        XCTAssertEqual(Upscalers.initialModel(forSourceModelID: "krea-2-turbo", rememberedByKind: remembered), .photo)

        let rememberedOther = ["other": "illustration"]
        XCTAssertEqual(Upscalers.initialModel(forSourceModelID: "krea-2-turbo", rememberedByKind: rememberedOther), .illustration)
        XCTAssertEqual(Upscalers.initialModel(forSourceModelID: "anima", rememberedByKind: rememberedOther), .illustration)
    }

    // MARK: - 3. A job never downloads: a missing upscaler fails with the weights code and starts no engine

    func testUpscaleWithoutInstalledModelFailsAndNeverSpawnsEngine() async throws {
        let root = try makeTempDir("qis-u1-missing")
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let host = EngineHost(config: EngineHost.Config(executable: try fakeEngineURL(), logURL: paths.engineLogURL))
        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, models: env.source, paths: paths)
        try queue.start()
        let proj = try store.createProject(title: "No upscaler")
        let srcFilename = "source.png"
        try writePNG(to: paths.imageURL(srcFilename), width: 64, height: 64)
        let up = try store.appendGeneration(
            projectID: proj.id, prompt: "x", modelID: Upscalers.photo.qdsKey, kind: "upscale", n: 1, width: 256, height: 256, steps: 0,
            params: GenerationParams(upscaleScale: 4, upscaleModel: UpscalerID.photo.rawValue, sourceImageFilename: srcFilename),
            seeds: [1], contextImage: srcFilename, createdAt: 1)
        try queue.enqueue(up)
        await queue.waitUntilIdle()
        let after = try XCTUnwrap(store.getGeneration(id: up.id))
        XCTAssertEqual(after.status, .failed)
        let msg = try XCTUnwrap(after.error)
        XCTAssertTrue(msg.contains("code: weights") && msg.contains("not installed"), msg)
        XCTAssertEqual(host.starts, 0)
        await queue.shutdown()
    }

    // MARK: - 4. Queue Ordering with Mixed Generate / Upscale Jobs & Cancel

    func testQueueOrderingWithMixedGenerateAndUpscaleJobs() async throws {
        let root = try makeTempDir("qis-u1-queue")
        defer { try? FileManager.default.removeItem(at: root) }

        let paths = Paths(root: root.appendingPathComponent("data", isDirectory: true))
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        try await env.install("krea-2-turbo")
        try await env.install("realesrgan-x4plus")

        let reqLog = root.appendingPathComponent("requests.jsonl")
        let host = EngineHost(config: EngineHost.Config(
            executable: try fakeEngineURL(),
            logURL: paths.engineLogURL,
            environment: [
                "FAKE_ENGINE_STEPS": "2",
                "FAKE_ENGINE_STEP_DELAY_MS": "5",
                "FAKE_ENGINE_UPSCALE_TILES": "3",
                "FAKE_ENGINE_UPSCALE_DELAY_MS": "5",
                "FAKE_ENGINE_LOG_FILE": reqLog.path,
            ]
        ))

        let store = try Store(paths: paths)
        let queue = GenerationQueue(store: store, engine: host, models: env.source, paths: paths)
        try queue.start()

        let proj = try store.createProject(title: "Mixed Queue")
        // Seed an existing source image on disk for the upscale job
        let srcGen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "retro audio cassette",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 2,
            seeds: [10],
            createdAt: 1
        )
        try store.transitionGeneration(id: srcGen.id, to: .running, now: 2)
        let srcFilename = "source-cassette.png"
        try writePNG(to: paths.imageURL(srcFilename), width: 64, height: 64)
        try store.addImage(generationID: srcGen.id, position: 0, filename: srcFilename, seed: 10, width: 64, height: 64, now: 3)
        try store.transitionGeneration(id: srcGen.id, to: .completed, now: 4)

        // Pause queue so all 3 mixed jobs enter FIFO before execution starts
        try queue.pause()

        let g1 = try store.appendGeneration(
            projectID: proj.id,
            prompt: "first gen",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 2,
            seeds: [100],
            createdAt: 10
        )
        let up = try store.appendGeneration(
            projectID: proj.id,
            groupID: srcGen.groupID,
            prompt: "retro audio cassette",
            modelID: Upscalers.photo.qdsKey,
            kind: "upscale",
            n: 1,
            width: 256,
            height: 256,
            steps: 0,
            params: GenerationParams(
                upscaleScale: 4,
                upscaleModel: UpscalerID.photo.rawValue,
                sourceGenerationID: srcGen.id,
                sourceImageFilename: srcFilename
            ),
            seeds: [10],
            contextImage: srcFilename,
            createdAt: 20
        )
        let g2 = try store.appendGeneration(
            projectID: proj.id,
            prompt: "second gen",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 2,
            seeds: [200],
            createdAt: 30
        )

        let tileProgressLock = NSLock()
        var sawTileProgress: [(Int, Int)] = []
        let token = queue.addProgressObserver { prog in
            if let prog, prog.isUpscale, prog.tiles > 0 {
                tileProgressLock.withLock { sawTileProgress.append((prog.tile, prog.tiles)) }
            }
        }
        defer { queue.removeProgressObserver(token) }

        try queue.resume()
        await queue.waitUntilIdle()

        // Verify exact FIFO execution order in engine log: generate(g1), upscale(up), generate(g2)
        let logLines = try String(contentsOf: reqLog, encoding: .utf8)
            .split(separator: "\n")
            .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        XCTAssertEqual(logLines.count, 3)
        XCTAssertEqual(logLines[0]["cmd"] as? String, "generate")
        XCTAssertEqual(logLines[0]["id"] as? String, g1.id)
        XCTAssertEqual(logLines[1]["cmd"] as? String, "upscale")
        XCTAssertEqual(logLines[1]["id"] as? String, up.id)
        XCTAssertEqual(logLines[2]["cmd"] as? String, "generate")
        XCTAssertEqual(logLines[2]["id"] as? String, g2.id)

        // Verify upscale completed, downloaded weights once, emitted tile progress, and attached derived image
        let upDone = try XCTUnwrap(store.getGeneration(id: up.id))
        XCTAssertEqual(upDone.status, .completed, "Upscale failed: \(upDone.error ?? "none")")
        XCTAssertEqual(upDone.images.count, 1)
        XCTAssertEqual(upDone.images[0].sourceFilename, srcFilename)
        XCTAssertEqual(upDone.images[0].width, 256)
        XCTAssertEqual(upDone.images[0].height, 256)
        // The upscale job carried the installed store model: weights.models[0] with the blob path of model/model.safetensors
        let upWeights = try XCTUnwrap(logLines[1]["weights"] as? [String: Any])
        let upModels = try XCTUnwrap(upWeights["models"] as? [[String: Any]])
        XCTAssertEqual(upModels.count, 1)
        XCTAssertEqual(upModels[0]["modelId"] as? String, "realesrgan-x4plus")
        XCTAssertEqual(upModels[0]["variant"] as? String, "native")
        XCTAssertEqual(upModels[0]["bits"] as? Int, 0)
        XCTAssertEqual(upModels[0]["groupSize"] as? Int, 0)
        let upFiles = try XCTUnwrap(upModels[0]["files"] as? [String: String])
        XCTAssertTrue(try XCTUnwrap(upFiles["model/model.safetensors"]).hasPrefix(env.root.path))
        let tilesSeen = tileProgressLock.withLock { sawTileProgress }
        XCTAssertEqual(tilesSeen.map(\.0), [1, 2, 3])

        await queue.shutdown()
    }

    // MARK: - 5. Store Round Trip of Derived Image (+ Delete Alone, + Source Deletion Cascade)

    func testStoreDerivedImageRoundTripDeleteAloneAndSourceCascade() throws {
        let root = try makeTempDir("qis-u1-store")
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = Paths(root: root)
        let store = try Store(paths: paths)
        XCTAssertEqual(try store.schemaVersion(), Store.latestSchemaVersion)

        let proj = try store.createProject(title: "Derived Store")
        let srcGen = try store.appendGeneration(
            projectID: proj.id,
            prompt: "lighthouse",
            modelID: "krea-2-turbo",
            n: 1,
            width: 512,
            height: 512,
            steps: 8,
            seeds: [42],
            createdAt: 10
        )
        try writePNG(to: paths.imageURL("src.png"), width: 16, height: 16)
        try store.addImage(generationID: srcGen.id, position: 0, filename: "src.png", seed: 42, width: 512, height: 512)

        // Create two derived upscales attached to src.png in the same group
        let up1 = try store.appendGeneration(
            projectID: proj.id,
            groupID: srcGen.groupID,
            prompt: "lighthouse",
            modelID: Upscalers.photo.qdsKey,
            kind: "upscale",
            n: 1,
            width: 2048,
            height: 2048,
            steps: 0,
            params: GenerationParams(upscaleScale: 4, upscaleModel: "photo", sourceGenerationID: srcGen.id, sourceImageFilename: "src.png"),
            seeds: [42],
            contextImage: "src.png",
            createdAt: 20
        )
        try writePNG(to: paths.imageURL("up1.png"), width: 32, height: 32)
        try store.addImage(generationID: up1.id, position: 0, filename: "up1.png", seed: 42, width: 2048, height: 2048, sourceFilename: "src.png")

        let up2 = try store.appendGeneration(
            projectID: proj.id,
            groupID: srcGen.groupID,
            prompt: "lighthouse",
            modelID: Upscalers.illustration.qdsKey,
            kind: "upscale",
            n: 1,
            width: 1024,
            height: 1024,
            steps: 0,
            params: GenerationParams(upscaleScale: 2, upscaleModel: "illustration", sourceGenerationID: srcGen.id, sourceImageFilename: "src.png"),
            seeds: [42],
            contextImage: "src.png",
            createdAt: 30
        )
        try writePNG(to: paths.imageURL("up2.png"), width: 24, height: 24)
        try store.addImage(generationID: up2.id, position: 0, filename: "up2.png", seed: 42, width: 1024, height: 1024, sourceFilename: "src.png")

        // Round-trip check
        let fetchedUp1 = try XCTUnwrap(store.getGeneration(id: up1.id))
        XCTAssertEqual(fetchedUp1.params.upscaleScale, 4)
        XCTAssertEqual(fetchedUp1.params.upscaleModel, "photo")
        XCTAssertEqual(fetchedUp1.params.sourceGenerationID, srcGen.id)
        XCTAssertEqual(fetchedUp1.images.first?.sourceFilename, "src.png")

        // Delete derived image alone: up1 removed, src.png & up2 untouched
        XCTAssertTrue(try store.deleteImage(filename: "up1.png"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.imageURL("up1.png").path))
        XCTAssertNil(try store.getGeneration(id: up1.id), "Empty upscale generation row removed")
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("src.png").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("up2.png").path))

        // Delete source image: cascades and removes remaining derived image up2 + files
        XCTAssertTrue(try store.deleteImage(filename: "src.png"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.imageURL("src.png").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: paths.imageURL("up2.png").path))
        XCTAssertNil(try store.getGeneration(id: up2.id))
    }

    // MARK: - 6. Importer Test with a QDS Upscale Fixture

    func testImporterImportsQDSUpscaleFixtureWithLineageAndParams() throws {
        let srcDir = try makeTempDir("qds-u1-src")
        let dstDir = try makeTempDir("qis-u1-dst")
        defer {
            try? FileManager.default.removeItem(at: srcDir)
            try? FileManager.default.removeItem(at: dstDir)
        }

        let fm = FileManager.default
        try fm.createDirectory(at: srcDir.appendingPathComponent("images"), withIntermediateDirectories: true)
        try fm.createDirectory(at: srcDir.appendingPathComponent("thumbnails"), withIntermediateDirectories: true)

        let dbPath = srcDir.appendingPathComponent("playground.db").path
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbPath, &db), SQLITE_OK)
        let sql = """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY, title TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, password TEXT
        );
        CREATE TABLE generations (
            id TEXT PRIMARY KEY, session_id TEXT NOT NULL, group_id TEXT, prompt TEXT NOT NULL,
            negative_prompt TEXT, rewritten_prompt TEXT, rewrite_error TEXT, rewrite_pending INTEGER NOT NULL DEFAULT 0,
            model TEXT NOT NULL, kind TEXT NOT NULL, n INTEGER NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
            steps INTEGER NOT NULL, steps_from_preset INTEGER NOT NULL, seeds TEXT NOT NULL,
            image_strength REAL, context_image TEXT, status TEXT NOT NULL, error TEXT,
            created_at REAL NOT NULL, started_at REAL, finished_at REAL
        );
        CREATE TABLE generation_images (
            generation_id TEXT NOT NULL, position INTEGER NOT NULL, filename TEXT NOT NULL, seed INTEGER NOT NULL,
            PRIMARY KEY (generation_id, position)
        );
        INSERT INTO sessions VALUES ('s1', 'Synthwave', 100.0, 200.0, NULL);
        INSERT INTO generations VALUES (
            'g1', 's1', 'g1', 'retro audio cassette', NULL, NULL, NULL, 0,
            'krea-2-turbo', 'txt2img', 1, 1024, 1024, 8, 0, '[77]', NULL, NULL, 'completed', NULL, 101.0, 102.0, 110.0
        );
        INSERT INTO generation_images VALUES ('g1', 0, 'base.png', 77);
        INSERT INTO generations VALUES (
            'u1', 's1', 'g1', 'retro audio cassette', NULL, NULL, NULL, 0,
            'realesrgan-x4plus-anime', 'upscale', 1, 2048, 2048, 0, 0, '[77]', NULL, 'ctx-copy.png', 'completed', NULL, 120.0, 121.0, 125.0
        );
        INSERT INTO generation_images VALUES ('u1', 0, 'upscaled.png', 77);
        """
        XCTAssertEqual(sqlite3_exec(db, sql, nil, nil, nil), SQLITE_OK)
        sqlite3_close(db)

        try Data([1, 2, 3]).write(to: srcDir.appendingPathComponent("images/base.png"))
        try Data([4, 5, 6]).write(to: srcDir.appendingPathComponent("images/ctx-copy.png"))
        try Data([7, 8, 9]).write(to: srcDir.appendingPathComponent("images/upscaled.png"))

        let store = try Store(paths: Paths(root: dstDir))
        let report = try Importer.importFromQDS(sourceDirectory: srcDir, into: store, now: 500.0)
        XCTAssertEqual(report.projectsImported, 1)
        XCTAssertEqual(report.generationsImported, 2)
        XCTAssertEqual(report.imagesImported, 2)

        let importedUp = try XCTUnwrap(store.getGeneration(id: "u1"))
        XCTAssertEqual(importedUp.kind, "upscale")
        XCTAssertEqual(importedUp.groupID, "g1")
        XCTAssertEqual(importedUp.params.upscaleModel, "illustration")
        XCTAssertEqual(importedUp.params.upscaleScale, 2)
        XCTAssertEqual(importedUp.params.sourceGenerationID, "g1")
        XCTAssertEqual(importedUp.params.sourceImageFilename, "base.png")
        XCTAssertEqual(importedUp.images.first?.sourceFilename, "base.png")

        // Deleting base.png cascades to upscaled.png
        XCTAssertTrue(try store.deleteImage(filename: "base.png"))
        XCTAssertNil(try store.getGeneration(id: "u1"))
    }
}
