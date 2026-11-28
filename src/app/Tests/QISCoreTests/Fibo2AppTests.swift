import Foundation
import QISCore
import QISUI
import XCTest

final class Fibo2AppTests: XCTestCase {
    func testFibo2CatalogueVariantAndReferencesRoundTrip() throws {
        let fiboEntries = Catalogue.models.filter { $0.family == .fibo2 }
        XCTAssertEqual(fiboEntries.count, 1)
        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        XCTAssertEqual(fibo.label, "Fibo 2.0")
        XCTAssertEqual(fibo.status, .available)
        XCTAssertEqual(fibo.hfRepoID, "briaai/Fibo-2.0-dev")
        XCTAssertEqual(fibo.companionRepoID, "briaai/Fibo-2.0-edit-turbo")
        XCTAssertTrue(fibo.requiresCompanion)
        XCTAssertEqual(fibo.allowedPrecisions, [8, 6, 4])
        XCTAssertEqual(fibo.licenceName, "CC BY-NC 4.0")
        XCTAssertEqual(fibo.capabilities.variants, ["dev", "turbo"])
        XCTAssertEqual(fibo.capabilities.defaultVariant, "dev")
        XCTAssertEqual(fibo.capabilities.maxReferenceImages, 5)
        XCTAssertTrue(fibo.capabilities.supportsNegativePrompt)
        XCTAssertTrue(fibo.capabilities.supportsGuidance)
        XCTAssertFalse(fibo.capabilities.supportsImageToImage)

        // Context-row hint for references
        XCTAssertEqual(
            Catalogue.referenceImageBehavior(for: fibo),
            .edit(maxImages: 5)
        )
        XCTAssertEqual(
            Catalogue.referenceImageHint(for: fibo, count: 1),
            "Fibo 2.0 edits with up to 5 reference images"
        )
        XCTAssertTrue(
            Catalogue.referenceImageHint(for: fibo, count: 6).contains("at most 5")
        )

        let weights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/fibo-2/q8"))
        let target = [EngineGenerateImageTarget(seed: 42, out: "/tmp/fibo2.png")]

        // Dev defaults: 50 steps, guidance 5.0
        let reqDev = try Catalogue.buildGenerateRequest(
            model: fibo,
            parameters: GenerationParameters(
                requestID: "f-dev",
                prompt: "a red bicycle",
                width: 1024,
                height: 1024,
                variant: "dev",
                references: ["/tmp/ref1.png"],
                preview: true
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(reqDev.family, "fibo2")
        XCTAssertEqual(reqDev.variant, "dev")
        XCTAssertEqual(reqDev.steps, 50)
        XCTAssertEqual(reqDev.guidance, 5.0)
        XCTAssertEqual(reqDev.references, ["/tmp/ref1.png"])

        // Turbo defaults: 4 steps, guidance 1.0
        let reqTurbo = try Catalogue.buildGenerateRequest(
            model: fibo,
            parameters: GenerationParameters(
                requestID: "f-turbo",
                prompt: "change the sky to sunset",
                width: 512,
                height: 512,
                variant: "turbo",
                references: ["/tmp/ref1.png", "/tmp/ref2.png"],
                preview: true
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(reqTurbo.family, "fibo2")
        XCTAssertEqual(reqTurbo.variant, "turbo")
        XCTAssertEqual(reqTurbo.steps, 4)
        XCTAssertEqual(reqTurbo.guidance, 1.0)
        XCTAssertEqual(reqTurbo.references?.count, 2)

        // > 5 references rejected
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: fibo,
                parameters: GenerationParameters(
                    requestID: "f-too-many",
                    prompt: "edit",
                    width: 512,
                    height: 512,
                    variant: "turbo",
                    references: (1...6).map { "/tmp/r\($0).png" }
                ),
                weights: weights,
                images: target
            )
        )

        // Invalid variant rejected
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: fibo,
                parameters: GenerationParameters(
                    requestID: "f-bad-var",
                    prompt: "edit",
                    width: 512,
                    height: 512,
                    variant: "aesthetic"
                ),
                weights: weights,
                images: target
            )
        )
    }

    func testFibo2InstallRecommendationRows() throws {
        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        let table = try FootprintTable.loadBundled()

        // All three precisions present and estimated (~, measured == false)
        for bits in [8, 6, 4] {
            let fp = try XCTUnwrap(table.footprint(modelID: "fibo-2", bits: bits))
            XCTAssertFalse(fp.measured, "Fibo 2.0 q\(bits) footprint must be estimated (~)")
            XCTAssertGreaterThan(fp.convertedBytes, 10_000_000_000)
            XCTAssertGreaterThan(fp.peakMemoryGB, 8.0)
        }

        // Recommendation rows across RAM tiers
        let rec96 = InstallRecommendation.evaluate(model: fibo, footprints: table, physicalMemoryGB: 96.0)
        XCTAssertEqual(rec96.recommendedBits, 8)
        XCTAssertFalse(rec96.isFourBitFallback)
        XCTAssertTrue(rec96.options.contains(where: { $0.bits == 8 }))
        XCTAssertTrue(rec96.options.contains(where: { $0.bits == 6 }))

        let rec18 = InstallRecommendation.evaluate(model: fibo, footprints: table, physicalMemoryGB: 18.0)
        XCTAssertEqual(rec18.recommendedBits, 4)
        XCTAssertTrue(rec18.isFourBitFallback)
    }

    @MainActor
    func testEnhanceNotLockedForFibo2AndTargetTable() throws {
        let fibo = try XCTUnwrap(Catalogue.model(id: "fibo-2"))
        let ideogram = try XCTUnwrap(Catalogue.model(id: "ideogram-4"))
        // Ideogram is the only family with Enhance locked on; Fibo 2.0 plain text is a trained path
        XCTAssertEqual(ideogram.family, .ideogram4)
        XCTAssertEqual(fibo.family, .fibo2)
        XCTAssertEqual(fibo.family.rawValue, "fibo2")

        // Verify AppModel Enhance lock & variant switching
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-fibo2-app-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let paths = Paths(root: tempRoot)
        try paths.ensureDirectories()
        let app = AppModel(paths: paths)
        app.selectModel("fibo-2")
        XCTAssertFalse(app.isEnhanceLockedForSelectedModel, "Enhance must NOT be locked for Fibo 2.0")
        XCTAssertEqual(app.selectedVariant, "dev")
        XCTAssertEqual(app.steps, 50)
        XCTAssertEqual(app.guidance, 5.0)
        XCTAssertTrue(app.composerSettingsSummary.contains("Dev"))

        app.setSelectedVariant("turbo")
        XCTAssertEqual(app.selectedVariant, "turbo")
        XCTAssertEqual(app.steps, 4)
        XCTAssertEqual(app.guidance, 1.0)
        XCTAssertTrue(app.composerSettingsSummary.contains("Turbo"))

        app.selectModel("ideogram-4")
        XCTAssertTrue(app.isEnhanceLockedForSelectedModel)
    }
}
