import Foundation
import QISCore
import QISUI
import XCTest

final class AnimaOrientationPreviewTests: XCTestCase {
    // MARK: - 1. Anima Catalogue & Installer (no 4 bits, ever, any RAM)

    func testAnimaCatalogueEntryAndNoFourBitsAcrossAllRAMTiers() throws {
        // Single Anima entry in catalogue (no separate anima-turbo entry)
        let animaEntries = Catalogue.models.filter { $0.family == .anima }
        XCTAssertEqual(animaEntries.count, 1)
        let anima = try XCTUnwrap(Catalogue.model(id: "anima"))
        XCTAssertNil(Catalogue.model(id: "anima-turbo"))
        XCTAssertEqual(Catalogue.model(forQDSModelID: "anima-turbo")?.id, "anima")
        XCTAssertEqual(anima.status, .available)
        XCTAssertEqual(anima.allowedPrecisions, [8, 6])
        XCTAssertFalse(anima.allowedPrecisions.contains(4))
        XCTAssertEqual(anima.capabilities.variants, ["aesthetic", "turbo"])
        XCTAssertEqual(anima.capabilities.defaultVariant, "aesthetic")
        XCTAssertEqual(anima.capabilities.sizeRules.minDimension, 512)
        XCTAssertEqual(anima.capabilities.sizeRules.maxDimension, 1536)
        XCTAssertEqual(anima.capabilities.sizeRules.multiple, 16)
        XCTAssertTrue(anima.capabilities.supportsNegativePrompt)
        XCTAssertTrue(anima.capabilities.supportsGuidance)
        XCTAssertEqual(anima.hfRepoID, "circlestone-labs/Anima")
        XCTAssertEqual(anima.companionRepoID, "circlestone-labs/Anima-Base-v1.0-Diffusers")
        XCTAssertTrue(anima.requiresCompanion)

        // Footprints table has 8 and 6 (both measured overnight 2026-11-28), never 4
        let table = try FootprintTable.loadBundled()
        let fp8 = try XCTUnwrap(table.footprint(modelID: "anima", bits: 8))
        let fp6 = try XCTUnwrap(table.footprint(modelID: "anima", bits: 6))
        XCTAssertTrue(fp8.measured)
        XCTAssertTrue(fp6.measured)
        XCTAssertNil(table.footprint(modelID: "anima", bits: 4))

        // Recommendation table across EVERY RAM tier (including tiny RAM): 4 bits is NEVER offered
        for ramGB in [8.0, 12.0, 14.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0] {
            let rec = InstallRecommendation.evaluate(
                model: anima,
                footprints: table,
                physicalMemoryGB: ramGB
            )
            XCTAssertNotEqual(rec.recommendedBits, 4, "Anima must never recommend 4 bits at \(ramGB) GB")
            XCTAssertFalse(rec.options.contains(where: { $0.bits == 4 }), "Anima must never show 4-bit option at \(ramGB) GB")
            XCTAssertFalse(rec.isFourBitFallback)
            if ramGB >= 16.0 {
                // 7.13 + 8 = 15.13 <= 16 -> 8 bits fits even on 16 GB Mac!
                XCTAssertEqual(rec.recommendedBits, 8, "Expected 8 bits for Anima at \(ramGB) GB")
            } else if ramGB <= 14.0 {
                // 6.65 + 8 = 14.65 > 14 -> does not fit (never falls back to 4 bits!)
                XCTAssertNil(rec.recommendedBits, "Expected does-not-fit for Anima at \(ramGB) GB")
                XCTAssertEqual(rec.minimumMacMemoryGB, 16)
            }
        }
    }

    func testAnimaBuildGenerateRequestAndVariantValidation() throws {
        let anima = try XCTUnwrap(Catalogue.model(id: "anima"))
        let weights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/anima/q8"))
        let target = [EngineGenerateImageTarget(seed: 42, out: "/tmp/anima.png")]

        // Aesthetic defaults
        let reqA = try Catalogue.buildGenerateRequest(
            model: anima,
            parameters: GenerationParameters(
                requestID: "a-1",
                prompt: "a fox",
                negativePrompt: "blurry",
                width: 1024,
                height: 1024,
                variant: "aesthetic",
                preview: true
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(reqA.family, "anima")
        XCTAssertEqual(reqA.variant, "aesthetic")
        XCTAssertEqual(reqA.steps, 30)
        XCTAssertEqual(reqA.guidance, 4.5)
        XCTAssertEqual(reqA.negativePrompt, "blurry")
        XCTAssertEqual(reqA.preview, true)

        // Turbo defaults
        let reqT = try Catalogue.buildGenerateRequest(
            model: anima,
            parameters: GenerationParameters(
                requestID: "a-2",
                prompt: "a fox",
                width: 1536,
                height: 864,
                variant: "turbo",
                preview: true
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(reqT.variant, "turbo")
        XCTAssertEqual(reqT.steps, 10)
        XCTAssertEqual(reqT.guidance, 1.0)

        // Reject > 1536
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: anima,
                parameters: GenerationParameters(requestID: "a-3", prompt: "a fox", width: 1552, height: 1024, variant: "turbo"),
                weights: weights,
                images: target
            )
        )

        // Reject invalid variant
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: anima,
                parameters: GenerationParameters(requestID: "a-4", prompt: "a fox", width: 1024, height: 1024, variant: "fast"),
                weights: weights,
                images: target
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidVariant("fast", allowed: ["aesthetic", "turbo"]))
        }

        // Reject variant on non-anima model
        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: krea,
                parameters: GenerationParameters(requestID: "k-1", prompt: "a fox", width: 1024, height: 1024, variant: "turbo"),
                weights: weights,
                images: target
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .unsupportedParameter(parameter: "variant", family: .krea2))
        }
    }

    // MARK: - 2. Variant Defaults & Round-Trip Through Params + Reuse

    @MainActor
    func testAnimaVariantDefaultsAndReuseSettingsRoundTrip() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-a1-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let app = AppModel(paths: Paths(root: tmp))

        app.selectModel("anima")
        XCTAssertEqual(app.animaVariant, "aesthetic")
        XCTAssertEqual(app.steps, 30)
        XCTAssertEqual(app.guidance, 4.5)
        XCTAssertTrue(app.composerSettingsSummary.contains("Aesthetic"))

        app.setAnimaVariant("turbo")
        XCTAssertEqual(app.animaVariant, "turbo")
        XCTAssertEqual(app.steps, 10)
        XCTAssertEqual(app.guidance, 1.0)
        XCTAssertTrue(app.composerSettingsSummary.contains("Turbo"))

        app.setAnimaVariant("aesthetic")
        XCTAssertEqual(app.steps, 30)
        XCTAssertEqual(app.guidance, 4.5)

        // Round-trip through GenerationParams JSON
        let params = GenerationParams(variant: "turbo", aspect: "16:9", orientation: "portrait", guidance: 1.5)
        let encoded = try JSONEncoder().encode(params)
        let decoded = try JSONDecoder().decode(GenerationParams.self, from: encoded)
        XCTAssertEqual(decoded, params)

        // Reuse settings restores variant, steps, guidance, aspect, orientation
        let gen = Generation(
            id: "g1",
            projectID: "p1",
            groupID: "g1",
            prompt: "mountain sunrise",
            negativePrompt: "fog",
            modelID: "anima",
            kind: "txt2img",
            n: 2,
            width: 864,
            height: 1536,
            steps: 12,
            params: params,
            seeds: [1, 2],
            createdAt: 100
        )
        app.reuseSettings(from: gen)
        XCTAssertEqual(app.selectedModelID, "anima")
        XCTAssertEqual(app.animaVariant, "turbo")
        XCTAssertEqual(app.steps, 12)
        XCTAssertEqual(app.guidance, 1.5)
        XCTAssertEqual(app.negativePrompt, "fog")
        XCTAssertEqual(app.aspect, "16:9")
        XCTAssertEqual(app.orientation, .portrait)
        XCTAssertEqual(app.displayAspectLabel(app.aspect), "9:16")

        // Old generation without stored aspect/orientation derives them from width/height
        let legacyGen = Generation(
            id: "g2",
            projectID: "p1",
            groupID: "g2",
            prompt: "legacy portrait",
            modelID: "anima-turbo",
            kind: "txt2img",
            n: 1,
            width: 1088,
            height: 1920,
            steps: 10,
            params: GenerationParams(),
            seeds: [1],
            createdAt: 90
        )
        app.reuseSettings(from: legacyGen)
        XCTAssertEqual(app.selectedModelID, "anima")
        XCTAssertEqual(app.animaVariant, "turbo")
        XCTAssertEqual(app.aspect, "16:9")
        XCTAssertEqual(app.orientation, .portrait)
    }

    // MARK: - 3. Size Table (every aspect x orientation x MP incl. Auto & Anima cap)

    @MainActor
    func testSizeTableEveryAspectOrientationMPAndAnimaCap() throws {
        XCTAssertEqual(AppModel.aspectOptions, ["Auto", "1:1", "4:3", "3:2", "16:9", "21:9"])
        XCTAssertFalse(AppModel.aspectOptions.contains("9:16"))
        XCTAssertFalse(AppModel.aspectOptions.contains("2:3"))

        // Portrait label flipping
        XCTAssertEqual(AppModel.displayAspectLabel("Auto", orientation: .portrait), "Auto")
        XCTAssertEqual(AppModel.displayAspectLabel("1:1", orientation: .portrait), "1:1")
        XCTAssertEqual(AppModel.displayAspectLabel("4:3", orientation: .portrait), "3:4")
        XCTAssertEqual(AppModel.displayAspectLabel("3:2", orientation: .portrait), "2:3")
        XCTAssertEqual(AppModel.displayAspectLabel("16:9", orientation: .portrait), "9:16")
        XCTAssertEqual(AppModel.displayAspectLabel("21:9", orientation: .portrait), "9:21")

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let anima = try XCTUnwrap(Catalogue.model(id: "anima"))

        // Auto keeps each model's default size across all MPs and orientations
        for orient in ComposerOrientation.allCases {
            for mp in AppModel.resolutionOptions {
                let rk = AppModel.resolveSize(model: krea, aspect: "Auto", orientation: orient, resolutionMP: mp)
                XCTAssertEqual(rk.width, 1024)
                XCTAssertEqual(rk.height, 1024)
                XCTAssertFalse(rk.capped)

                let rh = AppModel.resolveSize(model: h3, aspect: "Auto", orientation: orient, resolutionMP: mp)
                XCTAssertEqual(rh.width, 2048)
                XCTAssertEqual(rh.height, 2048)
                XCTAssertFalse(rh.capped)

                let ra = AppModel.resolveSize(model: anima, aspect: "Auto", orientation: orient, resolutionMP: mp)
                XCTAssertEqual(ra.width, 1024)
                XCTAssertEqual(ra.height, 1024)
                XCTAssertFalse(ra.capped)
            }
        }

        // Mockup reference case: Krea 2, 16:9 portrait (9:16), 2 MP -> 1088x1920
        let kreaPortrait2MP = AppModel.resolveSize(model: krea, aspect: "16:9", orientation: .portrait, resolutionMP: 2.0)
        XCTAssertEqual(kreaPortrait2MP.width, 1088)
        XCTAssertEqual(kreaPortrait2MP.height, 1920)
        XCTAssertFalse(kreaPortrait2MP.capped)

        // Exhaustive validation: every aspect x orientation x MP produces valid dimensions for Krea & Anima
        for model in [krea, anima] {
            for aspect in AppModel.aspectOptions {
                for orient in ComposerOrientation.allCases {
                    for mp in AppModel.resolutionOptions {
                        let sz = AppModel.resolveSize(model: model, aspect: aspect, orientation: orient, resolutionMP: mp)
                        XCTAssertNoThrow(
                            try model.capabilities.sizeRules.validate(width: sz.width, height: sz.height),
                            "Invalid size \(sz.width)x\(sz.height) for \(model.id) \(aspect) \(orient) \(mp)MP"
                        )
                        if aspect != "Auto" && aspect != "1:1" {
                            if orient == .landscape {
                                XCTAssertGreaterThan(sz.width, sz.height)
                            } else {
                                XCTAssertLessThan(sz.width, sz.height)
                            }
                        }
                        if model.id == "anima" {
                            XCTAssertLessThanOrEqual(sz.width, 1536)
                            XCTAssertLessThanOrEqual(sz.height, 1536)
                            XCTAssertGreaterThanOrEqual(sz.width, 512)
                            XCTAssertGreaterThanOrEqual(sz.height, 512)
                        }
                    }
                }
            }
        }

        // Anima 1536 cap triggers at 2 MP 16:9 and 4 MP 1:1
        let anima2MP169 = AppModel.resolveSize(model: anima, aspect: "16:9", orientation: .landscape, resolutionMP: 2.0)
        XCTAssertTrue(anima2MP169.capped)
        XCTAssertEqual(anima2MP169.width, 1536)
        XCTAssertEqual(anima2MP169.height, 864)

        let anima4MP11 = AppModel.resolveSize(model: anima, aspect: "1:1", orientation: .landscape, resolutionMP: 4.0)
        XCTAssertTrue(anima4MP11.capped)
        XCTAssertEqual(anima4MP11.width, 1536)
        XCTAssertEqual(anima4MP11.height, 1536)
    }

    // MARK: - 4. Preview Blur Curve (verbatim cases from QDS preview-blur.test.ts)

    func testPreviewBlurStartsAtFullBlur() {
        for total in [8, 20, 30, 50] {
            XCTAssertEqual(PreviewBlur.previewBlurPx(step: 0, total: total), PreviewBlur.maxBlurPx, accuracy: 1e-6)
        }
    }

    func testPreviewBlurNeverIncreasesAsRunProgresses() {
        for total in [8, 12, 30, 50] {
            var previous = Double.infinity
            for step in 0...total {
                let blur = PreviewBlur.previewBlurPx(step: step, total: total)
                XCTAssertLessThanOrEqual(blur, previous)
                previous = blur
            }
        }
    }

    func testPreviewBlurKeepsShortRunSofterAtEndThanLongOne() {
        XCTAssertGreaterThan(PreviewBlur.previewBlurPx(step: 8, total: 8), PreviewBlur.previewBlurPx(step: 50, total: 50))
        XCTAssertGreaterThan(PreviewBlur.previewBlurPx(step: 8, total: 8), PreviewBlur.previewBlurPx(step: 30, total: 30))
        XCTAssertLessThan(PreviewBlur.previewBlurPx(step: 50, total: 50), 2.0)
    }

    func testPreviewBlurLandsOnFloorAtLastStep() {
        for total in [8, 30, 50] {
            XCTAssertEqual(
                PreviewBlur.previewBlurPx(step: total, total: total),
                PreviewBlur.floorFor(total: total),
                accuracy: 1e-6
            )
        }
    }

    func testPreviewBlurBoundedByFloorAndMaxEverywhere() {
        for total in [1, 8, 50, 100] {
            for step in 0...total {
                let blur = PreviewBlur.previewBlurPx(step: step, total: total)
                XCTAssertGreaterThanOrEqual(blur, PreviewBlur.floorFor(total: total))
                XCTAssertLessThanOrEqual(blur, PreviewBlur.maxBlurPx)
            }
        }
    }

    func testPreviewBlurFallsBackWhenNoStepCount() {
        XCTAssertEqual(PreviewBlur.previewBlurPx(step: 0, total: 0), PreviewBlur.maxBlurPx)
        XCTAssertEqual(PreviewBlur.previewBlurPx(step: 5, total: 0), PreviewBlur.maxBlurPx)
        XCTAssertEqual(PreviewBlur.previewBlurPx(step: 5, total: -1), PreviewBlur.maxBlurPx)
        XCTAssertEqual(PreviewBlur.previewBlurPx(step: 5.0, total: Double.nan), PreviewBlur.maxBlurPx)
    }

    func testPreviewBlurClampsStepPastTotal() {
        XCTAssertEqual(
            PreviewBlur.previewBlurPx(step: 99, total: 30),
            PreviewBlur.floorFor(total: 30),
            accuracy: 1e-6
        )
    }

    func testFloorForClampedAtBothEndsAndDecreasesWithTotal() {
        XCTAssertEqual(PreviewBlur.floorFor(total: 1), 6.0)
        XCTAssertEqual(PreviewBlur.floorFor(total: 1000), 0.5)
        XCTAssertGreaterThan(PreviewBlur.floorFor(total: 8), PreviewBlur.floorFor(total: 30))
        XCTAssertGreaterThan(PreviewBlur.floorFor(total: 30), PreviewBlur.floorFor(total: 50))
    }

    func testPreviewScaleInflatesMostWhenBlurWidest() {
        XCTAssertGreaterThan(PreviewBlur.previewScale(blurPx: PreviewBlur.maxBlurPx), PreviewBlur.previewScale(blurPx: 1.0))
        XCTAssertEqual(PreviewBlur.previewScale(blurPx: 0.0), 1.0)
    }
}
