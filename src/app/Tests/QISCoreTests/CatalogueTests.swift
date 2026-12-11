import XCTest
@testable import QISCore

final class CatalogueTests: XCTestCase {
    func testCatalogueContainsExpectedModelsAndStatuses() {
        let availableIDs = Catalogue.models.filter { $0.status == .available }.map(\.id)
        XCTAssertEqual(Set(availableIDs), ["krea-2-turbo", "qwen-image-2.1", "ideogram-4.6-dev", "flux-3-image-klein", "h3-image", "anima", "fibo-2", "moss-image"])

        // Nothing is planned: FLUX.3 klein is published; H3-Image and Anima convert on this Mac (LocalConverter).
        let plannedIDs = Catalogue.models.filter { $0.status == .planned }.map(\.id)
        XCTAssertEqual(Set(plannedIDs), [])
        XCTAssertNil(Catalogue.model(id: "realesrgan-x4plus"))
        XCTAssertNil(Catalogue.model(id: "realesrgan-x4plus-anime"))

        let retiredIDs = Catalogue.models.filter { $0.status == .retired }.map(\.id)
        XCTAssertEqual(Set(retiredIDs), ["qwen-image-2512", "sd35-large", "sd35-large-turbo"])

        // Allowed precisions
        XCTAssertNil(Catalogue.model(id: "anima-turbo"))
        XCTAssertEqual(Catalogue.model(forQDSModelID: "anima-turbo")?.id, "anima")

        // QDS id mapping & fallback for unknown retired models
        XCTAssertEqual(Catalogue.model(forQDSModelID: "krea-2-turbo")?.id, "krea-2-turbo")
        let unknown = Catalogue.resolveForHistory(modelID: "flux2-klein")
        XCTAssertEqual(unknown.status, .retired)
        XCTAssertEqual(unknown.id, "flux2-klein")
    }

    func testBuildGenerateRequestKrea2UsesConvertedWeights() throws {
        let model = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let weights = TestWeights.sample()

        let req = try Catalogue.buildGenerateRequest(
            model: model,
            parameters: GenerationParameters(
                requestID: "req-1",
                prompt: "a lighthouse at dusk",
                width: 1024,
                height: 1024
            ),
            weights: weights,
            images: [
                EngineGenerateImageTarget(seed: 42, out: "/tmp/out-0.png"),
                EngineGenerateImageTarget(seed: 43, out: "/tmp/out-1.png"),
            ]
        )
        XCTAssertEqual(req.cmd, "generate")
        XCTAssertEqual(req.family, "krea2")
        XCTAssertEqual(req.steps, 8)
        XCTAssertEqual(req.sampler, "er_sde")
        XCTAssertNil(req.preset)
        XCTAssertNil(req.minArea)
        XCTAssertNil(req.guidance)
        XCTAssertNil(req.negativePrompt)

        let dict = try req.toJSONDictionary()
        let wireWeights = try XCTUnwrap(dict["weights"] as? [String: Any])
        let wireModels = try XCTUnwrap(wireWeights["models"] as? [[String: Any]])
        XCTAssertEqual(wireModels.map { $0["modelId"] as? String }, ["krea-2-turbo"])
        XCTAssertEqual(wireModels.first?["bits"] as? Int, 8); XCTAssertEqual(wireModels.first?["groupSize"] as? Int, 64)
        XCTAssertNil(wireWeights["converted"], "the converted-directory form is gone")
        XCTAssertNil(wireWeights["root"])

        let singleTarget = [EngineGenerateImageTarget(seed: 1, out: "/tmp/out.png")]

        // Negative prompt refused on krea2
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-5", prompt: "hi", negativePrompt: "blurry", width: 1024, height: 1024
                ),
                weights: weights,
                images: singleTarget
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .negativePromptUnsupported(modelID: "krea-2-turbo"))
        }

        // Guidance refused on krea2
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-g", prompt: "hi", guidance: 3.5, width: 1024, height: 1024
                ),
                weights: weights,
                images: singleTarget
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .unsupportedParameter(parameter: "guidance", family: .krea2))
        }
    }

    func testBuildGenerateRequestQwen21AndFlux3() throws {
        let qwen = try XCTUnwrap(Catalogue.model(id: "qwen-image-2.1"))
        let qwenWeights = TestWeights.sample()
        let target = [EngineGenerateImageTarget(seed: 11, out: "/tmp/q.png")]

        let qReq = try Catalogue.buildGenerateRequest(
            model: qwen,
            parameters: GenerationParameters(
                requestID: "q-1",
                prompt: "alpine peaks",
                negativePrompt: "blurry, low quality",
                guidance: 4.0,
                width: 1024,
                height: 1024,
                steps: 30
            ),
            weights: qwenWeights,
            images: target
        )
        XCTAssertEqual(qReq.family, "qwen21")
        XCTAssertEqual(qReq.steps, 30)
        XCTAssertEqual(qReq.guidance, 4.0)
        XCTAssertEqual(qReq.negativePrompt, "blurry, low quality")

        // Qwen requires multiples of 32
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: qwen,
                parameters: GenerationParameters(requestID: "q-2", prompt: "hi", width: 1040, height: 1024),
                weights: qwenWeights,
                images: target
            )
        ) { err in
            guard case .invalidDimension = err as? CatalogueRequestError else {
                return XCTFail("Expected invalidDimension, got \(err)")
            }
        }

        // FLUX 3 Image Klein: 16 steps default, no guidance, no negative prompt, multiples of 16
        let flux = try XCTUnwrap(Catalogue.model(id: "flux-3-image-klein")).runnableCopy
        let fluxWeights = TestWeights.sample()
        let fReq = try Catalogue.buildGenerateRequest(
            model: flux,
            parameters: GenerationParameters(requestID: "f-1", prompt: "glass sphere", width: 1024, height: 1024),
            weights: fluxWeights,
            images: target
        )
        XCTAssertEqual(fReq.family, "flux3")
        XCTAssertEqual(fReq.steps, 16)
        XCTAssertNil(fReq.guidance)
        XCTAssertNil(fReq.negativePrompt)

        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: flux,
                parameters: GenerationParameters(requestID: "f-2", prompt: "hi", guidance: 2.0, width: 1024, height: 1024),
                weights: fluxWeights,
                images: target
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .unsupportedParameter(parameter: "guidance", family: .flux3))
        }
    }

    func testBuildGenerateRequestRejectsPlannedAndRetiredModels() throws {
        var planned = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        planned.id = "future-model"
        planned.status = .planned
        let retired = try XCTUnwrap(Catalogue.model(id: "sd35-large"))
        let weights = TestWeights.sample()
        let params = GenerationParameters(requestID: "r", prompt: "p", width: 1024, height: 1024)
        let target = [EngineGenerateImageTarget(seed: 1, out: "/tmp/a.png")]

        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(model: planned, parameters: params, weights: weights, images: target)
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .modelNotAvailable(id: "future-model", status: .planned))
        }

        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(model: retired, parameters: params, weights: weights, images: target)
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .modelNotAvailable(id: "sd35-large", status: .retired))
        }
    }
    func testIdeogram46RequestCarriesOnlyWhatTheEngineAccepts() throws {
        let model = try XCTUnwrap(Catalogue.model(id: "ideogram-4.6-dev"))
        XCTAssertEqual(model.family, .ideogram46)
        XCTAssertEqual(model.family.rawValue, "ideogram46", "the family code of the engine protocol")
        XCTAssertEqual(model.capabilities.presets, ["V4_6_TURBO_12"])
        XCTAssertFalse(model.capabilities.supportsImageToImage, "the engine refuses `init` for ideogram46")
        XCTAssertEqual(Catalogue.referenceImageBehavior(for: model), .edit(maxImages: 10))
        let weights = TestWeights.sample()
        let target = [EngineGenerateImageTarget(seed: 1, out: "/tmp/out.png")]
        func request(width: Int = 1024, height: Int = 1024, _ tweak: (inout GenerationParameters) -> Void = { _ in }) throws -> EngineGenerateRequest {
            var p = GenerationParameters(requestID: "r", prompt: "a poster that says OPEN", width: width, height: height)
            tweak(&p)
            return try Catalogue.buildGenerateRequest(model: model, parameters: p, weights: weights, images: target)
        }
        let req = try request()
        XCTAssertEqual(req.family, "ideogram46")
        XCTAssertEqual(req.preset, "V4_6_TURBO_12")
        XCTAssertNil(req.steps, "the preset sets the 12 steps")
        XCTAssertNil(req.negativePrompt)
        XCTAssertNil(req.guidance)
        XCTAssertEqual(try request { $0.references = ["/tmp/a.png"] }.references, ["/tmp/a.png"])
        // What the engine refuses, the request builder refuses first
        XCTAssertThrowsError(try request { $0.steps = 12 })
        XCTAssertThrowsError(try request { $0.negativePrompt = "blurry" })
        XCTAssertThrowsError(try request { $0.guidance = 3 })
        XCTAssertThrowsError(try request { $0.preset = "V4_DEFAULT_20" })
        XCTAssertThrowsError(try request { $0.initImage = EngineGenerateInit(image: "/tmp/a.png", strength: 0.5) })
        // Size rules of the engine: 256...8192 per side, multiples of 16, at most 4096 x 4096 pixels, at most 6:1
        XCTAssertNoThrow(try request(width: 4096, height: 4096))
        XCTAssertNoThrow(try request(width: 6144, height: 2048))
        XCTAssertThrowsError(try request(width: 8192, height: 4096), "more than 4096 x 4096 pixels")
        XCTAssertThrowsError(try request(width: 8192, height: 1024), "wider than 6:1")
        XCTAssertThrowsError(try request(width: 240, height: 1024), "below 256")
        XCTAssertThrowsError(try request(width: 1000, height: 1024), "not a multiple of 16")
    }

    func testEnhanceAppliesToEveryModelExceptAnIdeogram46Edit() throws {
        let ideogram = try XCTUnwrap(Catalogue.model(id: "ideogram-4.6-dev"))
        let qwen = try XCTUnwrap(Catalogue.model(id: "qwen-image-2.1"))
        XCTAssertTrue(Catalogue.enhanceApplies(to: ideogram, hasReferences: false))
        XCTAssertFalse(Catalogue.enhanceApplies(to: ideogram, hasReferences: true))
        XCTAssertTrue(Catalogue.enhanceApplies(to: qwen, hasReferences: true))
    }

    func testIdeogram4WasReplacedAndTheCatalogueNoLongerKnowsIt() {
        XCTAssertNil(Catalogue.model(id: "ideogram-4"))
        XCTAssertNil(Catalogue.model(forQDSModelID: "ideogram-4"))
        XCTAssertEqual(Catalogue.replacementNote(forModelID: "ideogram-4"), "Ideogram 4 was replaced by Ideogram 4.6 Dev")
        XCTAssertEqual(Catalogue.resolveForHistory(modelID: "ideogram-4").status, .retired, "a saved job keeps its place in the history")
        XCTAssertNil(ModelNeed.generation(Catalogue.resolveForHistory(modelID: "ideogram-4"), variant: nil))
    }
}
