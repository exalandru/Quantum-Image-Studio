import XCTest
@testable import QISCore

final class CatalogueAndWeightsTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-cat-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    func testCatalogueContainsExpectedModelsAndStatuses() {
        let availableIDs = Catalogue.models.filter { $0.status == .available }.map(\.id)
        XCTAssertEqual(Set(availableIDs), ["krea-2-turbo", "ideogram-4", "h3-image"])

        let plannedIDs = Catalogue.models.filter { $0.status == .planned }.map(\.id)
        XCTAssertEqual(
            Set(plannedIDs),
            ["qwen-image-2.1", "anima", "anima-turbo", "realesrgan-x4plus", "realesrgan-x4plus-anime"]
        )

        let retiredIDs = Catalogue.models.filter { $0.status == .retired }.map(\.id)
        XCTAssertEqual(Set(retiredIDs), ["qwen-image-2512", "sd35-large", "sd35-large-turbo"])

        // QDS id mapping & fallback for unknown retired models
        XCTAssertEqual(Catalogue.model(forQDSModelID: "krea-2-turbo")?.id, "krea-2-turbo")
        let unknown = Catalogue.resolveForHistory(modelID: "flux2-klein")
        XCTAssertEqual(unknown.status, .retired)
        XCTAssertEqual(unknown.id, "flux2-klein")
    }

    func testBuildGenerateRequestKrea2ValidAndInvalid() throws {
        let model = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let weights = ResolvedWeightPaths(root: URL(fileURLWithPath: "/models/krea2"))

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
        XCTAssertEqual(req.weights.root, "/models/krea2")
        XCTAssertNil(req.weights.textEncoder)
        XCTAssertEqual(req.images.count, 2)
        XCTAssertEqual(req.images[0], EngineGenerateImageTarget(seed: 42, out: "/tmp/out-0.png"))
        XCTAssertEqual(req.images[1], EngineGenerateImageTarget(seed: 43, out: "/tmp/out-1.png"))

        let dict = try req.toJSONDictionary()
        XCTAssertEqual(dict["cmd"] as? String, "generate")
        XCTAssertEqual(dict["family"] as? String, "krea2")
        XCTAssertEqual(dict["steps"] as? Int, 8)
        XCTAssertEqual(dict["sampler"] as? String, "er_sde")
        XCTAssertNil(dict["seed"])
        XCTAssertNil(dict["out"])
        let wireImages = try XCTUnwrap(dict["images"] as? [[String: Any]])
        XCTAssertEqual(wireImages.count, 2)
        XCTAssertEqual(wireImages[0]["seed"] as? UInt64, 42)
        XCTAssertEqual(wireImages[0]["out"] as? String, "/tmp/out-0.png")
        XCTAssertEqual(wireImages[1]["seed"] as? UInt64, 43)
        XCTAssertEqual(wireImages[1]["out"] as? String, "/tmp/out-1.png")

        let singleTarget = [EngineGenerateImageTarget(seed: 1, out: "/tmp/out.png")]

        // Empty images array refused
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(requestID: "req-empty", prompt: "hi", width: 1024, height: 1024),
                weights: weights,
                images: []
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidImageCount(0))
        }

        // > 16 images refused
        let seventeen = (0..<17).map { EngineGenerateImageTarget(seed: UInt64($0), out: "/tmp/out-\($0).png") }
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(requestID: "req-17", prompt: "hi", width: 1024, height: 1024),
                weights: weights,
                images: seventeen
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidImageCount(17))
        }

        // Duplicate output path refused
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(requestID: "req-dup", prompt: "hi", width: 1024, height: 1024),
                weights: weights,
                images: [
                    EngineGenerateImageTarget(seed: 1, out: "/tmp/dup.png"),
                    EngineGenerateImageTarget(seed: 2, out: "/tmp/dup.png"),
                ]
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .duplicateOutputPath("/tmp/dup.png"))
        }

        // Invalid sampler
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-2", prompt: "hi", width: 1024, height: 1024, sampler: "ddim"
                ),
                weights: weights,
                images: singleTarget
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidSampler("ddim", allowed: ["er_sde", "euler"]))
        }

        // Invalid steps
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-3", prompt: "hi", width: 1024, height: 1024, steps: 0
                ),
                weights: weights,
                images: singleTarget
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidSteps(0, min: 1, max: 50))
        }

        // Unsupported preset on krea2
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-4", prompt: "hi", width: 1024, height: 1024, preset: "V4_DEFAULT_20"
                ),
                weights: weights,
                images: singleTarget
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .unsupportedParameter(parameter: "preset", family: .krea2))
        }

        // Negative prompt refused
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

        // Non-absolute / non-png outPath
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "req-6", prompt: "hi", width: 1024, height: 1024
                ),
                weights: weights,
                images: [EngineGenerateImageTarget(seed: 1, out: "relative.jpg")]
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidOutputPath("relative.jpg"))
        }
    }

    func testBuildGenerateRequestIdeogram4ValidAndInvalid() throws {
        let model = try XCTUnwrap(Catalogue.model(id: "ideogram-4"))
        let weights = ResolvedWeightPaths(root: URL(fileURLWithPath: "/models/ideogram4"))
        let target = [EngineGenerateImageTarget(seed: 7, out: "/tmp/ideo.png")]

        let req = try Catalogue.buildGenerateRequest(
            model: model,
            parameters: GenerationParameters(
                requestID: "ideo-1",
                prompt: "a neon sign",
                width: 1024,
                height: 1024,
                preset: "V4_TURBO_12"
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(req.family, "ideogram4")
        XCTAssertEqual(req.preset, "V4_TURBO_12")
        XCTAssertNil(req.steps)
        XCTAssertNil(req.sampler)

        // Invalid preset
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "ideo-2", prompt: "hi", width: 1024, height: 1024, preset: "FAST"
                ),
                weights: weights,
                images: target
            )
        ) { err in
            XCTAssertEqual(
                err as? CatalogueRequestError,
                .invalidPreset("FAST", allowed: ["V4_TURBO_12", "V4_DEFAULT_20", "V4_QUALITY_48"])
            )
        }

        // Dimension out of range (> 2048)
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "ideo-3", prompt: "hi", width: 2560, height: 1024
                ),
                weights: weights,
                images: target
            )
        ) { err in
            guard case .invalidDimension = err as? CatalogueRequestError else {
                return XCTFail("Expected invalidDimension, got \(err)")
            }
        }

        // Steps unsupported on ideogram4
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "ideo-4", prompt: "hi", width: 1024, height: 1024, steps: 20
                ),
                weights: weights,
                images: target
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .unsupportedParameter(parameter: "steps", family: .ideogram4))
        }
    }

    func testBuildGenerateRequestH3ImageValidAndInvalid() throws {
        let model = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let weights = ResolvedWeightPaths(
            root: URL(fileURLWithPath: "/models/h3"),
            textEncoder: URL(fileURLWithPath: "/models/h3-te")
        )
        let target = [EngineGenerateImageTarget(seed: 99, out: "/tmp/h3.png")]

        let req = try Catalogue.buildGenerateRequest(
            model: model,
            parameters: GenerationParameters(
                requestID: "h3-1",
                prompt: "mountain ridge at dawn",
                width: 2048,
                height: 1024,
                minArea: 1024 * 1024
            ),
            weights: weights,
            images: target
        )
        XCTAssertEqual(req.family, "h3image")
        XCTAssertEqual(req.weights.root, "/models/h3")
        XCTAssertEqual(req.weights.textEncoder, "/models/h3-te")
        XCTAssertEqual(req.minArea, 1024 * 1024)
        XCTAssertNil(req.steps)
        XCTAssertNil(req.sampler)
        XCTAssertNil(req.preset)

        // Missing external textEncoder
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "h3-2", prompt: "hi", width: 1024, height: 1024
                ),
                weights: ResolvedWeightPaths(root: URL(fileURLWithPath: "/models/h3")),
                images: target
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .missingExternalTextEncoder(modelID: "h3-image"))
        }

        // Width not multiple of 32
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "h3-3", prompt: "hi", width: 1040, height: 1024
                ),
                weights: weights,
                images: target
            )
        ) { err in
            guard case .invalidDimension = err as? CatalogueRequestError else {
                return XCTFail("Expected invalidDimension, got \(err)")
            }
        }

        // minArea < 1024
        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(
                model: model,
                parameters: GenerationParameters(
                    requestID: "h3-4", prompt: "hi", width: 1024, height: 1024, minArea: 512
                ),
                weights: weights,
                images: target
            )
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .invalidMinArea(512, min: 1024))
        }
    }

    func testBuildGenerateRequestRejectsPlannedAndRetiredModels() throws {
        let planned = try XCTUnwrap(Catalogue.model(id: "qwen-image-2.1"))
        let retired = try XCTUnwrap(Catalogue.model(id: "sd35-large"))
        let weights = ResolvedWeightPaths(root: URL(fileURLWithPath: "/models/x"))
        let params = GenerationParameters(requestID: "r", prompt: "p", width: 1024, height: 1024)
        let target = [EngineGenerateImageTarget(seed: 1, out: "/tmp/a.png")]

        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(model: planned, parameters: params, weights: weights, images: target)
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .modelNotAvailable(id: "qwen-image-2.1", status: .planned))
        }

        XCTAssertThrowsError(
            try Catalogue.buildGenerateRequest(model: retired, parameters: params, weights: weights, images: target)
        ) { err in
            XCTAssertEqual(err as? CatalogueRequestError, .modelNotAvailable(id: "sd35-large", status: .retired))
        }
    }

    func testWeightsResolverOnFakeHFCacheTreeWithSymlinks() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let rev = try XCTUnwrap(krea.snapshotRevision)
        let repoDir = root.appendingPathComponent("hub/models--krea--Krea-2-Turbo", isDirectory: true)
        let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
        let snapDir = repoDir.appendingPathComponent("snapshots/\(rev)", isDirectory: true)
        let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true)

        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: refsDir, withIntermediateDirectories: true)
        try rev.write(to: refsDir.appendingPathComponent("main"), atomically: true, encoding: .utf8)

        // Create symlinked blob files for every required file
        var expectedBytes: Int64 = 0
        for (idx, rel) in krea.requiredFiles.enumerated() {
            let blob = blobsDir.appendingPathComponent("blob-\(idx)")
            let payload = Data(repeating: UInt8(idx & 0xFF), count: 100 + idx * 17)
            try payload.write(to: blob)
            expectedBytes += Int64(payload.count)

            let target = snapDir.appendingPathComponent(rel)
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(at: target, withDestinationURL: blob)
        }

        let settings = Settings(
            modelsDirectory: root.path,
            h3TextEncoderDirectory: root.appendingPathComponent("h3-te").path
        )

        let resolved = WeightsResolver.resolve(model: krea, settings: settings)
        XCTAssertTrue(resolved.snapshotExists)
        XCTAssertTrue(resolved.allFilesPresent)
        XCTAssertTrue(resolved.isRunnable)
        XCTAssertTrue(resolved.missingFiles.isEmpty)
        XCTAssertEqual(resolved.totalPresentBytes, expectedBytes)
        XCTAssertEqual(resolved.weightPaths?.root.path, snapDir.path)

        // Remove one required file -> no longer runnable
        try fm.removeItem(at: snapDir.appendingPathComponent("turbo.safetensors"))
        let incomplete = WeightsResolver.resolve(model: krea, settings: settings)
        XCTAssertFalse(incomplete.allFilesPresent)
        XCTAssertFalse(incomplete.isRunnable)
        XCTAssertEqual(incomplete.missingFiles.map(\.relativePath), ["turbo.safetensors"])

        // Planned model with all files present is still not runnable
        let esrgan = try XCTUnwrap(Catalogue.model(id: "realesrgan-x4plus"))
        let esrganRev = try XCTUnwrap(esrgan.snapshotRevision)
        let esrganSnap = root.appendingPathComponent("hub/models--mlx-community--Real-ESRGAN-x4plus/snapshots/\(esrganRev)", isDirectory: true)
        try fm.createDirectory(at: esrganSnap, withIntermediateDirectories: true)
        try Data([1, 2, 3, 4]).write(to: esrganSnap.appendingPathComponent("model.safetensors"))
        let resolvedPlanned = WeightsResolver.resolve(model: esrgan, settings: settings)
        XCTAssertTrue(resolvedPlanned.allFilesPresent)
        XCTAssertFalse(resolvedPlanned.isRunnable)
    }

    func testWeightsResolverH3RequiresExternalTextEncoder() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default

        let h3 = try XCTUnwrap(Catalogue.model(id: "h3-image"))
        let rev = try XCTUnwrap(h3.snapshotRevision)
        let snapDir = root.appendingPathComponent("hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/\(rev)", isDirectory: true)
        let teDir = root.appendingPathComponent("external-h3-te", isDirectory: true)

        for rel in h3.requiredFiles {
            let file = snapDir.appendingPathComponent(rel)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0xAA]).write(to: file)
        }

        let settings = Settings(modelsDirectory: root.path, h3TextEncoderDirectory: teDir.path)

        // Missing external text encoder -> not runnable
        let withoutTE = WeightsResolver.resolve(model: h3, settings: settings)
        XCTAssertTrue(withoutTE.snapshotExists)
        XCTAssertFalse(withoutTE.isRunnable)
        XCTAssertEqual(withoutTE.missingFiles.count, h3.externalTextEncoderFiles.count)

        // Populate external text encoder -> runnable
        for rel in h3.externalTextEncoderFiles {
            let file = teDir.appendingPathComponent(rel)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0xBB, 0xCC]).write(to: file)
        }
        let withTE = WeightsResolver.resolve(model: h3, settings: settings)
        XCTAssertTrue(withTE.isRunnable)
        XCTAssertEqual(withTE.weightPaths?.textEncoder?.path, teDir.path)
    }
}
