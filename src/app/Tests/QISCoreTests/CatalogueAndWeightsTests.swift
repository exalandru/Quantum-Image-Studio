import CryptoKit
import XCTest
@testable import QISCore

final class CatalogueAndWeightsTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-cat-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeFakeConvertedModel(
        model: ModelEntry,
        bits: Int,
        in modelsDir: URL
    ) throws -> URL {
        let fm = FileManager.default
        let dir = WeightsResolver.convertedDirectory(for: model, bits: bits, in: modelsDir)
        try fm.createDirectory(at: dir.appendingPathComponent("transformer", isDirectory: true), withIntermediateDirectories: true)
        let payload = Data("fake-weights-\(model.id)-q\(bits)".utf8)
        let weightURL = dir.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        try payload.write(to: weightURL)
        let sha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
        let manifest = QISModelManifest(
            family: model.family.rawValue,
            modelId: model.id,
            sourceRepo: model.hfRepoID,
            sourceRevision: model.snapshotRevision,
            bits: bits,
            components: [
                "transformer": QISComponentManifest(
                    quantized: true,
                    bits: bits,
                    groupSize: 64,
                    files: [QISManifestFile(path: "transformer/diffusion_pytorch_model.safetensors", bytes: Int64(payload.count), sha256: sha)],
                    totalBytes: Int64(payload.count)
                ),
            ]
        )
        let data = try JSONEncoder().encode(manifest)
        try data.write(to: dir.appendingPathComponent(QISModelManifest.filename))
        return dir
    }

    func testCatalogueContainsExpectedModelsAndStatuses() {
        let availableIDs = Catalogue.models.filter { $0.status == .available }.map(\.id)
        XCTAssertEqual(
            Set(availableIDs),
            ["krea-2-turbo", "qwen-image-2.1", "flux-3-image-klein", "ideogram-4", "h3-image", "anima", "fibo-2", "moss-image"]
        )

        let plannedIDs = Catalogue.models.filter { $0.status == .planned }.map(\.id)
        XCTAssertTrue(plannedIDs.isEmpty, "realesrgan-* must not be in the generation catalogue")
        XCTAssertNil(Catalogue.model(id: "realesrgan-x4plus"))
        XCTAssertNil(Catalogue.model(id: "realesrgan-x4plus-anime"))

        let retiredIDs = Catalogue.models.filter { $0.status == .retired }.map(\.id)
        XCTAssertEqual(Set(retiredIDs), ["qwen-image-2512", "sd35-large", "sd35-large-turbo"])

        // Allowed precisions
        XCTAssertEqual(Catalogue.model(id: "krea-2-turbo")?.allowedPrecisions, [8, 6, 4])
        XCTAssertEqual(Catalogue.model(id: "qwen-image-2.1")?.allowedPrecisions, [8, 6, 4])
        XCTAssertEqual(Catalogue.model(id: "flux-3-image-klein")?.allowedPrecisions, [8, 6, 4])
        XCTAssertEqual(Catalogue.model(id: "anima")?.allowedPrecisions, [8, 6])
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
        let weights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/krea-2-turbo/q8"))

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
        XCTAssertEqual(req.weights.converted, "/models/krea-2-turbo/q8")

        let dict = try req.toJSONDictionary()
        let wireWeights = try XCTUnwrap(dict["weights"] as? [String: Any])
        XCTAssertEqual(wireWeights["converted"] as? String, "/models/krea-2-turbo/q8")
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
        let qwenWeights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/qwen-image-2.1/q8"))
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
        XCTAssertEqual(qReq.weights.converted, "/models/qwen-image-2.1/q8")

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
        let flux = try XCTUnwrap(Catalogue.model(id: "flux-3-image-klein"))
        let fluxWeights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/flux-3-image-klein/q8"))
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
        let weights = ResolvedWeightPaths(converted: URL(fileURLWithPath: "/models/x/q8"))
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

    func testWeightsResolverRequiresValidConvertedManifest() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let settings = Settings(modelsDirectory: root.path)

        // Empty models directory -> not installed
        let empty = WeightsResolver.resolve(model: krea, settings: settings)
        XCTAssertFalse(empty.isInstalled)
        XCTAssertFalse(empty.isRunnable)
        XCTAssertNil(empty.installedBits)

        // Write valid converted q6 model -> installed at 6 bits
        let q6Dir = try writeFakeConvertedModel(model: krea, bits: 6, in: root)
        let resolved6 = WeightsResolver.resolve(model: krea, settings: settings)
        XCTAssertTrue(resolved6.isInstalled)
        XCTAssertTrue(resolved6.isRunnable)
        XCTAssertEqual(resolved6.installedBits, 6)
        XCTAssertEqual(resolved6.weightPaths?.converted.path, q6Dir.path)

        // SHA-256 verification succeeds
        _ = try WeightsResolver.verifyManifestSHA256(at: q6Dir, expectedFamily: .krea2, expectedBits: 6)

        // Corrupt a byte -> SHA-256 verification fails
        let weightURL = q6Dir.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        var corrupted = try Data(contentsOf: weightURL)
        corrupted[0] ^= 0xFF
        try corrupted.write(to: weightURL)
        XCTAssertThrowsError(try WeightsResolver.verifyManifestSHA256(at: q6Dir, expectedFamily: .krea2, expectedBits: 6)) { err in
            guard case ManifestVerificationError.sha256Mismatch = err else {
                return XCTFail("Expected sha256Mismatch, got \(err)")
            }
        }

        // Remove installed model -> directory gone
        let freed = try WeightsResolver.removeInstalled(model: krea, modelsDirectory: root)
        XCTAssertGreaterThan(freed, 0)
        XCTAssertFalse(WeightsResolver.resolve(model: krea, settings: settings).isInstalled)
    }

    func testSourceCacheResolutionWithSymlinks() throws {
        let root = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default

        let krea = try XCTUnwrap(Catalogue.model(id: "krea-2-turbo"))
        let rev = try XCTUnwrap(krea.snapshotRevision)
        let repoDir = root.appendingPathComponent("hub/models--krea--Krea-2-Turbo", isDirectory: true)
        let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
        let snapDir = repoDir.appendingPathComponent("snapshots/\(rev)", isDirectory: true)
        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)

        for (idx, rel) in krea.requiredFiles.enumerated() {
            let blob = blobsDir.appendingPathComponent("blob-\(idx)")
            try Data(repeating: UInt8(idx & 0xFF), count: 64).write(to: blob)
            let target = snapDir.appendingPathComponent(rel)
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.createSymbolicLink(at: target, withDestinationURL: blob)
        }

        let settings = Settings(
            modelsDirectory: root.appendingPathComponent("converted").path,
            sourceCacheDirectory: root.path
        )
        let cached = try XCTUnwrap(WeightsResolver.resolveSourceCache(model: krea, settings: settings))
        XCTAssertTrue(cached.isComplete)
        XCTAssertEqual(cached.snapshotDirectory?.path, snapDir.path)

        // Note: source cache alone does NOT make a model "On disk" (converted only!)
        XCTAssertFalse(WeightsResolver.resolve(model: krea, settings: settings).isInstalled)
    }
}
