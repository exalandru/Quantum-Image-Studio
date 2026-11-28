import Foundation
import QISCore
@testable import QISUI
import XCTest

final class MossAppTests: XCTestCase {
    func testMossCatalogueRowAndRequestValidation() throws {
        let mossEntries = Catalogue.models.filter { $0.family == .moss }
        XCTAssertEqual(mossEntries.count, 1)
        let moss = try XCTUnwrap(Catalogue.model(id: "moss-image"))
        XCTAssertEqual(moss.label, "MOSS-Image")
        XCTAssertEqual(moss.status, .available)
        XCTAssertEqual(moss.hfRepoID, "OpenMOSS-Team/MOSS-Image-SFT")
        XCTAssertEqual(moss.allowedPrecisions, [8, 6, 4])
        XCTAssertEqual(moss.licenceName, "Apache-2.0")
        XCTAssertTrue(moss.capabilities.supportsNegativePrompt)
        XCTAssertTrue(moss.capabilities.supportsGuidance)
        XCTAssertFalse(moss.capabilities.supportsImageToImage)
        XCTAssertEqual(moss.capabilities.maxReferenceImages, 0)
        XCTAssertEqual(moss.capabilities.defaultSteps, 50)
        XCTAssertEqual(moss.capabilities.stepsMin, 1)
        XCTAssertEqual(moss.capabilities.stepsMax, 218)
        XCTAssertEqual(moss.capabilities.defaultGuidance, 3.0)

        let weights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/moss-image/q8"))
        let target = [EngineGenerateImageTarget(seed: 42, out: "/tmp/moss.png")]

        // Defaults: 50 steps, guidance 3.0
        let req = try Catalogue.buildGenerateRequest(
            model: moss,
            parameters: GenerationParameters(
                requestID: "m-default",
                prompt: "a tea shop with sign \"MOSS TEA\"",
                negativePrompt: "blurry",
                width: 1024,
                height: 1024,
                preview: true
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(req.family, "moss")
        XCTAssertEqual(req.steps, 50)
        XCTAssertEqual(req.guidance, 3.0)
        XCTAssertEqual(req.negativePrompt, "blurry")

        // Steps > 218 rejected
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: moss,
                parameters: GenerationParameters(
                    requestID: "m-too-many-steps",
                    prompt: "lantern",
                    width: 512,
                    height: 512,
                    steps: 219
                ),
                weights: weights,
                images: target
            )
        )
    }

    func testMossInstallRecommendationRows() throws {
        let moss = try XCTUnwrap(Catalogue.model(id: "moss-image"))
        let table = try FootprintTable.loadBundled()

        // All three precisions present and estimated (~, measured == false)
        for bits in [8, 6, 4] {
            let fp = try XCTUnwrap(table.footprint(modelID: "moss-image", bits: bits))
            XCTAssertFalse(fp.measured, "MOSS-Image q\(bits) footprint must be estimated (~)")
            XCTAssertGreaterThan(fp.convertedBytes, 8_000_000_000)
            XCTAssertGreaterThan(fp.peakMemoryGB, 9.0)
        }

        // Recommendation rows across RAM tiers
        let rec96 = InstallRecommendation.evaluate(model: moss, footprints: table, physicalMemoryGB: 96.0)
        XCTAssertEqual(rec96.recommendedBits, 8)
        XCTAssertFalse(rec96.isFourBitFallback)
        XCTAssertTrue(rec96.options.contains(where: { $0.bits == 8 }))
        XCTAssertTrue(rec96.options.contains(where: { $0.bits == 6 }))

        let rec20 = InstallRecommendation.evaluate(model: moss, footprints: table, physicalMemoryGB: 20.0)
        XCTAssertEqual(rec20.recommendedBits, 4)
        XCTAssertTrue(rec20.isFourBitFallback)

        let rec16 = InstallRecommendation.evaluate(model: moss, footprints: table, physicalMemoryGB: 16.0)
        XCTAssertNil(rec16.recommendedBits)
    }

    @MainActor
    func testMossPickerLineAndEnhanceNotLocked() throws {
        let moss = try XCTUnwrap(Catalogue.model(id: "moss-image"))
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-moss-app-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let paths = Paths(root: tempRoot)
        try paths.ensureDirectories()
        let app = AppModel(paths: paths)
        let pickerLine = app.modelDescription(moss)
        XCTAssertTrue(pickerLine.contains("English"), "Picker line must mention English text: \(pickerLine)")
        XCTAssertTrue(pickerLine.contains("Chinese"), "Picker line must mention Chinese text: \(pickerLine)")

        app.selectModel("moss-image")
        XCTAssertFalse(app.isEnhanceLockedForSelectedModel, "Enhance must NOT be locked for MOSS-Image")
        XCTAssertEqual(app.steps, 50)
        XCTAssertEqual(app.guidance, 3.0)
    }
}
