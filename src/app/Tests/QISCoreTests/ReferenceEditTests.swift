import Foundation
import SQLite3
import XCTest
@testable import QISCore

final class ReferenceEditTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-e1-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    // MARK: - 1. Params & Wire Request Round-Trip + Refusals + Too Many References

    func testGenerateRequestReferencesRoundTripAndRefusals() throws {
        let weights = TestWeights.sample()
        let outPNG = tempDir.appendingPathComponent("out.png").path
        let ref1 = tempDir.appendingPathComponent("ref1.png").path
        let ref2 = tempDir.appendingPathComponent("ref2.png").path

        // Qwen-Image 2.1, FLUX 3 Klein and Ideogram 4.6 Dev accept 1..10 references and serialize `"references"` cleanly.
        for modelID in ["qwen-image-2.1", "flux-3-image-klein", "ideogram-4.6-dev"] {
            let model = try XCTUnwrap(Catalogue.model(id: modelID)).runnableCopy
            let req = try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-\(modelID)",
                    prompt: "make it a poster",
                    width: 512,
                    height: 512,
                    references: [ref1, ref2],
                    preview: true
                ),
                weights: weights,
                images: [EngineGenerateImageTarget(seed: 42, out: outPNG)]
            )
            XCTAssertEqual(req.references, [ref1, ref2])
            let data = try req.toJSONData()
            let decoded = try JSONDecoder().decode(EngineGenerateRequest.self, from: data)
            XCTAssertEqual(decoded, req)
            let dict = try req.toJSONDictionary()
            XCTAssertEqual(dict["references"] as? [String], [ref1, ref2])
            XCTAssertNil(dict["init"])
        }

        // Too many references (> 10) refused for every edit model
        let elevenRefs = (1...11).map { tempDir.appendingPathComponent("r\($0).png").path }
        for modelID in ["qwen-image-2.1", "flux-3-image-klein", "ideogram-4.6-dev"] {
            let model = try XCTUnwrap(Catalogue.model(id: modelID)).runnableCopy
            XCTAssertThrowsError(
                try Catalogue.buildGenerateRequest(
                    model: model,
                    parameters: GenerationParameters(
                        requestID: "too-many-\(modelID)",
                        prompt: "poster",
                        width: 512,
                        height: 512,
                        references: elevenRefs
                    ),
                    weights: weights,
                    images: [EngineGenerateImageTarget(seed: 1, out: outPNG)]
                )
            ) { error in
                XCTAssertEqual(
                    error as? CatalogueRequestError,
                    .tooManyReferenceImages(count: 11, max: 10, modelID: modelID)
                )
            }
        }

        // Non-edit models refuse `references`
        for modelID in ["krea-2-turbo", "anima", "h3-image"] {
            let model = try XCTUnwrap(Catalogue.model(id: modelID)).runnableCopy
            XCTAssertThrowsError(
                try Catalogue.buildGenerateRequest(
                    model: model,
                    parameters: GenerationParameters(
                        requestID: "refuse-\(modelID)",
                        prompt: "poster",
                        width: 512,
                        height: 512,
                        references: [ref1]
                    ),
                    weights: weights,
                    images: [EngineGenerateImageTarget(seed: 1, out: outPNG)]
                )
            ) { error in
                XCTAssertEqual(
                    error as? CatalogueRequestError,
                    .referenceImagesUnsupported(modelID: modelID)
                )
            }
        }

        // Combining init + references is refused
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: krea,
                parameters: GenerationParameters(
                    requestID: "both",
                    prompt: "poster",
                    width: 512,
                    height: 512,
                    initImage: EngineGenerateInit(image: ref1, strength: 0.4),
                    references: [ref1]
                ),
                weights: weights,
                images: [EngineGenerateImageTarget(seed: 1, out: outPNG)]
            )
        ) { error in
            XCTAssertEqual(error as? CatalogueRequestError, .cannotCombineInitAndReferences)
        }
    }

    // MARK: - 2. Per-Model Hint & Behavior Table

    func testHintAndBehaviorTablePerModel() throws {
        let qwen = try XCTUnwrap(Catalogue.model(id: "qwen-image-2.1"))
        XCTAssertEqual(Catalogue.referenceImageBehavior(for: qwen), .edit(maxImages: 10))
        XCTAssertTrue(Catalogue.referenceImageHint(for: qwen, count: 2).contains("Qwen-Image 2.1 edits with up to 10 reference images"))
        XCTAssertTrue(Catalogue.referenceImageHint(for: qwen, count: 11).contains("at most 10"))

        let flux = try XCTUnwrap(Catalogue.model(id: "flux-3-image-klein")).runnableCopy
        XCTAssertEqual(Catalogue.referenceImageBehavior(for: flux), .edit(maxImages: 10))
        XCTAssertTrue(Catalogue.referenceImageHint(for: flux, count: 1).contains("FLUX 3 Image Klein edits with up to 10 reference images"))
        XCTAssertTrue(Catalogue.referenceImageHint(for: flux, count: 12).contains("at most 10"))

        for img2imgID in ["krea-2-turbo", "anima"] {
            let m = try XCTUnwrap(Catalogue.model(id: img2imgID))
            XCTAssertEqual(Catalogue.referenceImageBehavior(for: m), .imageToImage)
            XCTAssertEqual(Catalogue.referenceImageHint(for: m, count: 1), "Starts from this image (image-to-image)")
            XCTAssertTrue(Catalogue.referenceImageHint(for: m, count: 2).contains("first image"))
        }

        for unsupportedID in ["h3-image"] {
            let m = try XCTUnwrap(Catalogue.model(id: unsupportedID))
            XCTAssertEqual(Catalogue.referenceImageBehavior(for: m), .unsupported)
            XCTAssertEqual(Catalogue.referenceImageHint(for: m, count: 1), "This model ignores reference images")
        }
    }

    // MARK: - 3. Importer Fixture (QDS context_image + context_images)

    func testImporterEditContextImagesFixture() throws {
        let qdsDir = tempDir.appendingPathComponent("qds-source", isDirectory: true)
        let qdsImages = qdsDir.appendingPathComponent("images", isDirectory: true)
        try FileManager.default.createDirectory(at: qdsImages, withIntermediateDirectories: true)

        let pngBytes = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        for name in ["ctx_a.png", "ctx_b.png", "out_1.png", "out_2.png"] {
            try pngBytes.write(to: qdsImages.appendingPathComponent(name))
        }

        let dbURL = qdsDir.appendingPathComponent("playground.db")
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
        defer { sqlite3_close(db) }

        let schema = """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, created_at REAL, updated_at REAL);
        CREATE TABLE generations (
            id TEXT PRIMARY KEY, session_id TEXT, group_id TEXT, prompt TEXT,
            model TEXT, kind TEXT, n INTEGER, width INTEGER, height INTEGER,
            steps INTEGER, steps_from_preset INTEGER, seeds TEXT,
            image_strength REAL, context_image TEXT, context_images TEXT,
            status TEXT, error TEXT, created_at REAL, started_at REAL, finished_at REAL
        );
        CREATE TABLE generation_images (generation_id TEXT, position INTEGER, filename TEXT, seed INTEGER);
        INSERT INTO sessions VALUES ('s1', 'Edits', 100.0, 200.0);
        INSERT INTO generations VALUES (
            'g-single', 's1', 'g-single', 'edit one', 'qwen-image-2.1', 'edit', 1, 512, 512,
            40, 0, '[42]', NULL, 'ctx_a.png', NULL, 'completed', NULL, 110.0, 111.0, 120.0
        );
        INSERT INTO generation_images VALUES ('g-single', 0, 'out_1.png', 42);
        INSERT INTO generations VALUES (
            'g-multi', 's1', 'g-multi', 'edit two', 'qwen-image-2.1', 'edit', 1, 512, 512,
            40, 0, '[43]', NULL, 'ctx_a.png', '["ctx_a.png","ctx_b.png"]', 'completed', NULL, 130.0, 131.0, 140.0
        );
        INSERT INTO generation_images VALUES ('g-multi', 0, 'out_2.png', 43);
        """
        XCTAssertEqual(sqlite3_exec(db, schema, nil, nil, nil), SQLITE_OK)

        let libDir = tempDir.appendingPathComponent("qis-lib", isDirectory: true)
        let paths = Paths(root: libDir)
        try paths.ensureDirectories()
        let store = try Store(paths: paths)

        let report = try Importer.importFromQDS(sourceDirectory: qdsDir, into: store)
        XCTAssertEqual(report.generationsImported, 2)
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("ctx_a.png").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: paths.imageURL("ctx_b.png").path))

        let gSingle = try XCTUnwrap(try store.getGeneration(id: "g-single"))
        XCTAssertTrue(gSingle.isReferenceEdit)
        XCTAssertEqual(gSingle.referenceImageFilenames, ["ctx_a.png"])

        let gMulti = try XCTUnwrap(try store.getGeneration(id: "g-multi"))
        XCTAssertTrue(gMulti.isReferenceEdit)
        XCTAssertEqual(gMulti.referenceImageFilenames, ["ctx_a.png", "ctx_b.png"])
    }
}
