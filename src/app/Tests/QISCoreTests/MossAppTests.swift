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
        XCTAssertTrue(moss.capabilities.supportsNegativePrompt)
        XCTAssertTrue(moss.capabilities.supportsGuidance)
        XCTAssertFalse(moss.capabilities.supportsImageToImage)
        XCTAssertEqual(moss.capabilities.maxReferenceImages, 0)
        XCTAssertEqual(moss.capabilities.defaultSteps, 50)
        XCTAssertEqual(moss.capabilities.stepsMin, 1)
        XCTAssertEqual(moss.capabilities.stepsMax, 218)
        XCTAssertEqual(moss.capabilities.defaultGuidance, 3.0)

        let weights = TestWeights.sample()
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
        let table = try FootprintTable.loadBundled()

        // All three precisions present and estimated (~, measured == false)
        for bits in [8, 6, 4] {
            let fp = try XCTUnwrap(table.footprint(modelID: "moss-image", bits: bits))
            XCTAssertFalse(fp.measured, "MOSS-Image q\(bits) footprint must be estimated (~)")
            XCTAssertGreaterThan(fp.convertedBytes, 8_000_000_000)
            XCTAssertGreaterThan(fp.peakMemoryGB, 9.0)
        }

        // Recommendation rows across RAM tiers
        let rec96 = PrecisionRecommendation.recommendedBits(storeModel: "moss-image-sft", offered: [8, 6, 4], physicalMemoryGB: 96, footprints: table)
        XCTAssertEqual(rec96, 8)
        let rec20 = PrecisionRecommendation.recommendedBits(storeModel: "moss-image-sft", offered: [8, 6, 4], physicalMemoryGB: 20, footprints: table)
        XCTAssertEqual(rec20, 4)
        let rec16 = PrecisionRecommendation.recommendedBits(storeModel: "moss-image-sft", offered: [8, 6, 4], physicalMemoryGB: 16, footprints: table)
        XCTAssertNil(rec16)
    }

    @MainActor
    func testMossPickerLineAndEnhanceNotLocked() async throws {
        let env = try await TestStoreEnv.make(); defer { env.cleanUp() }
        let moss = try XCTUnwrap(Catalogue.model(id: "moss-image"))
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-moss-app-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let paths = Paths(root: tempRoot)
        try paths.ensureDirectories()
        let app = AppModel(paths: paths, modelSource: env.source)
        let pickerLine = app.modelDescription(moss)
        XCTAssertTrue(pickerLine.contains("English"), "Picker line must mention English text: \(pickerLine)")
        XCTAssertTrue(pickerLine.contains("Chinese"), "Picker line must mention Chinese text: \(pickerLine)")

        app.selectModel("moss-image")
        XCTAssertFalse(app.isEnhanceLockedForSelectedModel, "Enhance must NOT be locked for MOSS-Image")
        XCTAssertEqual(app.steps, 50)
        XCTAssertEqual(app.guidance, 3.0)
    }
}
