import AVFoundation
import Foundation
import ImageIO
import MLX
import XCTest
@testable import QISEngine

/// LTX-2.5 inside the one engine: the store job contract, the residency rule (one generation family at a time), the stored-width
/// facts, the frame/size rules, the sampler constants, the poster and MP4 writers. Everything is synthetic and runs on the CPU
/// device: no weights, no GPU, no goldens.
final class LTXContractTests: XCTestCase {
    private var tempDir: URL!

    override func invokeTest() {
        Device.withDefaultDevice(.cpu) { super.invokeTest() }
    }

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("qis-ltx25-contract-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
    }

    // MARK: - the job

    private func loadFixture() throws -> [String: Any] {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/generate-ltx25.json")
        let text = try String(contentsOf: url, encoding: .utf8).replacingOccurrences(of: "$STORE", with: tempDir.path)
        let obj = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        for model in (obj["weights"] as? [String: Any])?["models"] as? [[String: Any]] ?? [] {
            for path in (model["files"] as? [String: String] ?? [:]).values {
                try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
                try Data("x".utf8).write(to: URL(fileURLWithPath: path))
            }
        }
        return obj
    }

    func testGoldenFixtureOpensAsAnLTXSource() throws {
        let request = try loadFixture()
        XCTAssertEqual(request["family"] as? String, "ltx25")
        let weights = try JobWeights.parse(try XCTUnwrap(request["weights"] as? [String: Any]))
        let source = try LTXSource(job: weights)
        XCTAssertEqual(source.bits, 8); XCTAssertEqual(source.groupSize, 64); XCTAssertFalse(source.official)
        XCTAssertEqual(source.transformerFiles.count, 3); XCTAssertEqual(source.textEncoderFiles.count, 2)
        // shards in logical order, whatever the blob names are
        XCTAssertEqual(source.transformerFiles, try ["00001", "00002", "00003"].map { try source.files.url("transformer/model-\($0).safetensors") })
        XCTAssertEqual(source.videoVAE, try source.files.url("video_vae/ltx-2.5-video-vae-conv-bf16.safetensors"))
        XCTAssertEqual(source.audioVAE, try source.files.url("audio_vae/ltx-2.5-audio-vae-bf16.safetensors"))
        XCTAssertEqual(source.videoVAE.pathExtension, "", "the store keeps blobs without an extension")
        XCTAssertEqual(QISStoreModel.requiredComponents(family: .ltx25), [.textEncoder, .transformer, .videoVae, .audioVae, .upscaler])
        // no manifest and no directory are involved: the same job opens from the file map alone
        XCTAssertEqual(source.files.logicalPaths.filter { $0.hasPrefix("tokenizer/") }.count, 3)
        XCTAssertEqual(LTXResidency.identity(source)?.model, "ltx25-q8")
    }

    func testLtx25IsAFamilyOfTheOneEngine() {
        XCTAssertTrue(QISModelFamily.allNames.contains("ltx25"))
        XCTAssertEqual(QISQuantizationPredicate.supportedBits(for: .ltx25), [8, 6, 4])
        // LTX is published, never converted on the device: the generic file-map converter does not know it
        XCTAssertNil(QISModelConverter.fileMapRequirements(for: .ltx25))
        XCTAssertThrowsError(try QISModelConverter.validateFileMap(family: .ltx25, files: ModelFiles([:])))
    }

    // MARK: - stored widths are facts about the tensors

    private func packed(bits: Int, rows: Int = 8, cols: Int = 128) -> (w: MLXArray, s: MLXArray, b: MLXArray) {
        let (wq, sc, bi) = QISQuantizationPredicate.quantizeWeight(MLXArray(0 ..< Int32(rows * cols)).reshaped(rows, cols).asType(.float32), bits: bits)
        return (wq, sc, bi)
    }

    func testStoredWidthIsDerivedFromShapesAndCheckedAgainstTheJob() throws {
        let q8 = packed(bits: 8), q6 = packed(bits: 6)
        XCTAssertEqual(LTXQuantFacts.bits(packed: q8.w.shape, scales: q8.s.shape, groupSize: 64), 8)
        XCTAssertEqual(LTXQuantFacts.bits(packed: q6.w.shape, scales: q6.s.shape, groupSize: 64), 6)
        XCTAssertNil(LTXQuantFacts.bits(packed: [8, 33], scales: [8, 2], groupSize: 64), "not an affine layout")

        let t8: [String: MLXArray] = ["a.weight": q8.w, "a.scales": q8.s, "a.biases": q8.b, "norm.weight": MLXArray.ones([4])]
        let t6: [String: MLXArray] = ["a.weight": q6.w, "a.scales": q6.s, "a.biases": q6.b]
        XCTAssertNoThrow(try LTXQuantFacts.verify(t8, component: "transformer", bits: 8, groupSize: 64))
        XCTAssertNoThrow(try LTXQuantFacts.verify(t6, component: "transformer", bits: 6, groupSize: 64))
        // a 6-bit model stores some kinds at 8 bits (mixed precision): allowed; the other way round is not
        XCTAssertNoThrow(try LTXQuantFacts.verify(t8, component: "text_encoder", bits: 6, groupSize: 64))
        XCTAssertThrowsError(try LTXQuantFacts.verify(t6, component: "transformer", bits: 8, groupSize: 64)) { e in
            XCTAssertTrue(e is QISWeightsError); XCTAssertTrue("\(e)".contains("a"), "\(e)")
        }
        // wrong group size, no quantized Linear in a "quantized" job, a quantized Linear in a native job
        XCTAssertThrowsError(try LTXQuantFacts.verify(t8, component: "transformer", bits: 8, groupSize: 32))
        XCTAssertThrowsError(try LTXQuantFacts.verify(["norm.weight": MLXArray.ones([4])], component: "text_encoder", bits: 8, groupSize: 64)) {
            XCTAssertTrue("\($0)".contains("no quantized Linear"), "\($0)")
        }
        XCTAssertThrowsError(try LTXQuantFacts.verify(t8, component: "transformer", bits: 0, groupSize: 0))
        XCTAssertNoThrow(try LTXQuantFacts.verify(["norm.weight": MLXArray.ones([4])], component: "transformer", bits: 0, groupSize: 0))
        XCTAssertThrowsError(try LTXQuantFacts.verify(["a.scales": q8.s], component: "transformer", bits: 8, groupSize: 64), "a triplet without its packed weight")
    }

    func testLoaderReadsAFileWithNoExtensionIntoThePrefixView() throws {
        let q = packed(bits: 8)
        let blob = tempDir.appendingPathComponent("blobs/4f6c9a")
        try writeSyntheticSafetensors(to: blob, entries: [
            (name: "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", dtype: .u32, array: q.w),
            (name: "model.diffusion_model.transformer_blocks.0.attn1.to_q.scales", dtype: .bf16, array: q.s),
            (name: "model.diffusion_model.transformer_blocks.0.attn1.to_q.biases", dtype: .bf16, array: q.b),
            (name: "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", dtype: .bf16, array: MLXArray.ones([4, 4]).asType(.bfloat16)),
        ])
        let store = try LTXWeights.load(files: [blob], prefix: "model.diffusion_model.", keep: { !$0.contains("_embeddings_connector.") })
        XCTAssertEqual(store.tensors.count, 3)
        let block = store.sub("transformer_blocks.0.")
        XCTAssertTrue(block.has("attn1.to_q.weight")); XCTAssertNil(block.optional("attn1.to_q.bias"))
        XCTAssertEqual(try block["attn1.to_q.weight"].dtype, .uint32)
        let lin = try LTXLinear(block, "attn1.to_q")
        XCTAssertEqual(lin.q?.bits, 8); XCTAssertEqual(lin.q?.groupSize, 64)
        // the shared WeightStore accounting still works under the view: the keys the module took are used, nothing else
        XCTAssertEqual(store.store.consumedCount, 3)
        XCTAssertNoThrow(try store.store.finish())
    }

    /// A truncated checkpoint (a tensor missing) is a typed load error naming the tensor, not a process stop.
    func testMissingTensorThrowsTypedErrorNamingTheKey() throws {
        let blob = tempDir.appendingPathComponent("blobs/truncated")
        try writeSyntheticSafetensors(to: blob, entries: [
            (name: "per_channel_statistics.mean-of-means", dtype: .bf16, array: MLXArray.ones([4]).asType(.bfloat16)),
        ])
        let store = try LTXWeights.load(files: [blob])
        XCTAssertThrowsError(try VideoLatentStats(vaeStore: store)) { error in
            guard case LTXError.missingWeight(let key) = error else { return XCTFail("wrong error \(error)") }
            XCTAssertEqual(key, "per_channel_statistics.std-of-means")
        }
        XCTAssertThrowsError(try store.sub("a.")["b.weight"]) { error in
            XCTAssertEqual("\(error)", "missing weight: a.b.weight")
        }
    }

    // MARK: - one generation family resident at a time

    private final class FakePipeline: ResidentReleasable {
        let name: String
        var released = 0
        init(_ name: String) { self.name = name }
        func releaseResidentComponents() { released += 1 }
    }

    private final class PlainObject {}

    func testLoadingAnotherFamilyReleasesTheResidentOneFirst() {
        let slot = FamilyResidency()
        var events: [String] = []
        var cleared = 0
        slot.clearCache = { cleared += 1 }
        slot.onResident = { events.append("\($0 ?? "nil"):\($1.rawValue)") }
        var built: [String] = []

        // image family loads
        let krea = slot.acquire(family: "krea2", key: "k8", model: "krea2-q8") { () -> FakePipeline in built.append("krea2"); return FakePipeline("krea2") }
        slot.announceLoaded(before: nil)
        XCTAssertEqual(slot.model, "krea2-q8"); XCTAssertEqual(events, ["krea2-q8:load"])

        // the same job again: the same object, nothing built, nothing announced
        let again = slot.acquire(family: "krea2", key: "k8", model: "krea2-q8") { () -> FakePipeline in built.append("krea2-again"); return FakePipeline("x") }
        XCTAssertTrue(again === krea); XCTAssertEqual(built, ["krea2"])
        slot.announceLoaded(before: "krea2-q8")
        XCTAssertEqual(events, ["krea2-q8:load"])

        // video family: the image family goes first (released, cache cleared, announced), then the video one is built
        let before = slot.model
        let ltx = slot.acquire(family: "ltx25", key: "l8", model: "ltx25-q8") { () -> FakePipeline in
            XCTAssertNil(slot.entry, "the previous family is gone before the new one is built")
            built.append("ltx25"); return FakePipeline("ltx25")
        }
        slot.announceLoaded(before: before)
        XCTAssertEqual(krea.released, 1); XCTAssertEqual(ltx.released, 0); XCTAssertEqual(cleared, 1)
        XCTAssertEqual(events, ["krea2-q8:load", "nil:model_change", "ltx25-q8:load"])

        // and back: video -> image releases the video components
        let before2 = slot.model
        _ = slot.acquire(family: "flux3", key: "f8", model: "flux3-q8") { () -> PlainObject in PlainObject() }
        slot.announceLoaded(before: before2)
        XCTAssertEqual(ltx.released, 1)
        XCTAssertEqual(events.suffix(2), ["nil:model_change", "flux3-q8:load"])
        XCTAssertEqual(slot.entry?.family, "flux3")
    }

    func testSameFamilyWithOtherWeightsAlsoReplacesAndUnloadAndPressureRelease() {
        let slot = FamilyResidency()
        var events: [String] = []
        slot.clearCache = {}
        slot.onResident = { events.append("\($0 ?? "nil"):\($1.rawValue)") }
        let a = slot.acquire(family: "ltx25", key: "q8", model: "ltx25-q8") { FakePipeline("a") }
        let b = slot.acquire(family: "ltx25", key: "q6", model: "ltx25-q6") { FakePipeline("b") }
        XCTAssertFalse(a === b); XCTAssertEqual(a.released, 1); XCTAssertEqual(events, ["nil:model_change"])

        XCTAssertTrue(slot.release(reason: .memoryPressure))
        XCTAssertEqual(b.released, 1); XCTAssertNil(slot.model)
        XCTAssertEqual(events.last, "nil:memory_pressure")
        XCTAssertFalse(slot.release(reason: .unload), "nothing resident: nothing announced")
        XCTAssertEqual(events.count, 2)

        // `announce: false` (pressure that arrived while a request ended) releases quietly
        _ = slot.acquire(family: "krea2", key: "k", model: "krea2-q8") { PlainObject() }
        XCTAssertTrue(slot.release(reason: .memoryPressure, announce: false))
        XCTAssertEqual(events.count, 2)

        // a model that is not kept (the official bf16 LTX snapshot) replaces what is resident and is not resident itself
        _ = slot.acquire(family: "krea2", key: "k", model: "krea2-q8") { PlainObject() }
        let official = slot.acquire(family: "ltx25", key: "official", model: "ltx25", keep: false) { FakePipeline("official") }
        XCTAssertNil(slot.entry); XCTAssertEqual(official.released, 0)
        XCTAssertEqual(events.last, "nil:model_change")
    }

    func testLTXResidencyIdentityAndEligibility() throws {
        func source(bits: Int, files: [String: String]? = nil) throws -> LTXSource {
            let blob = tempDir.appendingPathComponent("b-\(bits)"); try Data("x".utf8).write(to: blob)
            let keys = ["transformer/m.safetensors", "text_encoder/m.safetensors", "video_vae/v.safetensors", "audio_vae/a.safetensors",
                        "upscaler/u.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
            let model = JobModel(modelId: "ltx-2.5-distilled", variant: "q\(bits)", bits: bits, groupSize: 64, files: ModelFiles(Dictionary(uniqueKeysWithValues: keys.map { ($0, blob) })))
            return try LTXSource(job: JobWeights(models: [model]))
        }
        let q8 = try source(bits: 8), q6 = try source(bits: 6), q4 = try source(bits: 4)
        XCTAssertTrue(LTXResidency.isEligible(q8)); XCTAssertTrue(LTXResidency.isEligible(q6)); XCTAssertTrue(LTXResidency.isEligible(q4), "q4 is the smallest: resident like the others")
        XCTAssertEqual(LTXResidency.identity(q6)?.model, "ltx25-q6"); XCTAssertEqual(LTXResidency.identity(q4)?.model, "ltx25-q4")
        XCTAssertNotEqual(LTXResidency.identity(q8)?.fingerprint, LTXResidency.identity(q6)?.fingerprint)
        let official = LTXSource(officialRoot: tempDir, tokenizerDir: tempDir)
        XCTAssertTrue(official.official); XCTAssertEqual(official.bits, 0); XCTAssertFalse(LTXResidency.isEligible(official), "the bf16 snapshot is load-encode-free")

        // the resident model object drops its components through the shared protocol
        let resident = LTXResidentModel(source: q8)
        resident.residency.activate(for: q8)
        XCTAssertEqual(resident.residency.model, "ltx25-q8")
        resident.releaseResidentComponents()
        XCTAssertNil(resident.residency.model); XCTAssertFalse(resident.residency.hasComponents)
        // other files / width: activate() releases what was resident before taking the new identity
        resident.residency.activate(for: q8)
        resident.residency.activate(for: q6)
        XCTAssertEqual(resident.residency.model, "ltx25-q6")
        XCTAssertNil(LTXResidentModel(source: official).pipeline.residency, "the official snapshot gets no residency slots")
    }

    // MARK: - frame grid, sizes, sampler constants

    func testRequestRulesFrameGridAndSizes() throws {
        func ok(_ w: Int, _ h: Int, _ f: Int, fps: Double = 24, last: Bool = false, first: Bool = false) -> Bool {
            var r = LTXGenerationRequest(prompt: "p"); r.width = w; r.height = h; r.frames = f; r.fps = fps
            if first { r.firstFrame = URL(fileURLWithPath: "/a.png") }
            if last { r.lastFrame = URL(fileURLWithPath: "/b.png") }
            return (try? LTXDistilledPipeline.validate(r)) != nil
        }
        XCTAssertTrue(ok(768, 512, 121)); XCTAssertTrue(ok(64, 64, 9)); XCTAssertTrue(ok(1344, 768, 241))
        for f in [9, 17, 25, 73, 121, 193, 241] { XCTAssertTrue(ok(768, 512, f), "frames \(f) = 8k+1") }
        for f in [1, 8, 10, 120, 122, 0, -7] { XCTAssertFalse(ok(768, 512, f), "frames \(f) is not 8k+1 >= 9") }
        XCTAssertFalse(ok(100, 512, 121), "width a multiple of 64"); XCTAssertFalse(ok(768, 500, 121)); XCTAssertFalse(ok(0, 512, 121)); XCTAssertFalse(ok(768, -64, 121))
        XCTAssertFalse(ok(768, 512, 121, fps: 0.5), "fps >= 1")
        XCTAssertFalse(ok(768, 512, 121, last: true), "lastFrame requires firstFrame")
        XCTAssertTrue(ok(768, 512, 121, last: true, first: true))
    }

    func testDistilledScheduleAndChunking() {
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 16, tokensPerFrame: 16 * 24), 16, "the whole clip at 768x512 (16 x 24 latent positions)")
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 16, tokensPerFrame: 1008), 8, "8 latent frames at 1344x768")
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 16, tokensPerFrame: 100_000), 2, "never below 2")
        XCTAssertEqual(LTXDistilledPipeline.decodeChunk(latentFrames: 1, tokensPerFrame: 10), 2, "max(2, ...) as shipped")
        XCTAssertEqual(DistilledSchedule.stage1.count - 1, 8); XCTAssertEqual(DistilledSchedule.stage2.count - 1, 3)
        XCTAssertEqual(DistilledSchedule.stage1.first, 1.0); XCTAssertEqual(DistilledSchedule.stage1.last, 0)
        XCTAssertEqual(DistilledSchedule.stage2, [0.909375, 0.725, 0.421875, 0])
        XCTAssertEqual(DistilledSchedule.stage1.suffix(3), [0.725, 0.421875, 0], "stage 2 resumes where stage 1 ends")
        XCTAssertEqual(DistilledSchedule.stage1NoiseSeedOffset, 10000); XCTAssertEqual(DistilledSchedule.stage2NoiseSeedOffset, 20000)
        XCTAssertEqual(LTXLatents.audioFrames(videoFrames: 121, fps: 24), 126)
        XCTAssertEqual(LTXLatents.audioFrames(videoFrames: 241, fps: 24), 251)
    }

    func testEulerAncestralStepScalarChain() {
        let sample = MLXArray([1.0, 2.0, 3.0, 4.0] as [Float]), denoised = MLXArray([0.5, 0.5, 0.5, 0.5] as [Float]), noise = MLXArray([1.0, -1.0, 0.0, 2.0] as [Float])
        // terminal step: the denoised prediction, in the sample's dtype
        let last = LTXSampler.eulerAncestralStep(sample: sample.asType(.bfloat16), denoised: denoised, sigma: 0.421875, sigmaNext: 0, noise: noise)
        XCTAssertEqual(last.dtype, .bfloat16); XCTAssertEqual(maxAbs(last.asType(.float32), denoised), 0)
        // one step by hand (eta 1: sigma_down = sigma_next^2 / sigma ... the shipped chain)
        let sigma: Float = 0.725, next: Float = 0.421875
        let ratio: Float = 1.0 + (next / sigma - 1.0)
        let down: Float = next * ratio, downRatio: Float = down / sigma
        let alphaNext: Float = 1.0 - next, alphaDown: Float = 1.0 - down
        let a2: Float = (down * down) * (alphaNext * alphaNext) / (alphaDown * alphaDown)
        let renoise: Float = max(next * next - a2, 0).squareRoot()
        let want = (0 ..< 4).map { i -> Float in
            let s = [1.0, 2.0, 3.0, 4.0][i] as Float, n = [1.0, -1.0, 0.0, 2.0][i] as Float
            let x: Float = downRatio * s + (1.0 - downRatio) * 0.5
            return (alphaNext / alphaDown) * x + n * 1 * renoise
        }
        let got = LTXSampler.eulerAncestralStep(sample: sample, denoised: denoised, sigma: sigma, sigmaNext: next, noise: noise)
        for (g, w) in zip(got.asArray(Float.self), want) { XCTAssertEqual(g, w, accuracy: 1e-5) }
        // the noiser is a lerp whose two branches meet at 0.5
        let z = LatentState(latent: MLXArray.zeros([1, 2, 2]))
        XCTAssertEqual(LTXSampler.addNoise(z, noise: MLXArray.ones([1, 2, 2]), scale: 1.0).latent.asArray(Float.self), [1, 1, 1, 1])
        XCTAssertEqual(LTXSampler.addNoise(z, noise: MLXArray.ones([1, 2, 2]), scale: 0.0).latent.asArray(Float.self), [0, 0, 0, 0])
    }

    func testPreviewMapIsFittedAndProducesRGB() throws {
        XCTAssertEqual(PreviewMapData.a.count, 3 * 128); XCTAssertEqual(PreviewMapData.b.count, 3)
        XCTAssertGreaterThan(PreviewMapData.holdoutR2, 0.95)
        let x0 = MLXRandom.normal([1, 5 * 4 * 6, 128], key: MLXRandom.key(1))
        let r = try XCTUnwrap(PreviewMap.rgb(x0: x0, baseTokens: 120, grid: (5, 4, 6)))
        XCTAssertEqual(r.width, 6); XCTAssertEqual(r.height, 4); XCTAssertEqual(r.bytes.count, 6 * 4 * 3)
        XCTAssertTrue(QISSelfCheck.run().allSatisfy { !$0.contains("LTX-2.5") }, "self-check covers the LTX preview map")
    }

    // MARK: - poster and MP4 writers (ImageIO / AVFoundation, no model)

    func testPosterIsFrameZeroScaledDownAtomically() throws {
        let (w, h, frames) = (1280, 720, 2)
        var rgb = [UInt8](repeating: 0, count: w * h * 3 * frames)
        for i in stride(from: 0, to: w * h * 3, by: 3) { rgb[i] = 255 }  // frame 0 red
        for i in stride(from: w * h * 3, to: rgb.count, by: 3) { rgb[i + 2] = 255 }  // frame 1 blue
        let url = tempDir.appendingPathComponent("p/clip.jpg")
        try LTXJPEG.writePoster(rgb: rgb, width: w, height: h, to: url)
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path)); XCTAssertFalse(FileManager.default.fileExists(atPath: url.path + ".part"))
        let src = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any])
        XCTAssertEqual(props[kCGImagePropertyPixelWidth] as? Int, 640); XCTAssertEqual(props[kCGImagePropertyPixelHeight] as? Int, 360)
        let img = try XCTUnwrap(CGImageSourceCreateImageAtIndex(src, 0, nil))
        let data = try XCTUnwrap(img.dataProvider?.data as Data?)
        let px = [data[0], data[1], data[2]]
        XCTAssertGreaterThan(px[0], 200, "frame 0 is red"); XCTAssertLessThan(px[2], 60)
        // small frames are never scaled up; a wrong buffer size is an error, not a crash
        let small = tempDir.appendingPathComponent("p/small.jpg")
        try LTXJPEG.writePoster(rgb: [UInt8](repeating: 128, count: 64 * 32 * 3), width: 64, height: 32, to: small)
        let s2 = try XCTUnwrap(CGImageSourceCreateWithURL(small as CFURL, nil))
        XCTAssertEqual((CGImageSourceCopyPropertiesAtIndex(s2, 0, nil) as? [CFString: Any])?[kCGImagePropertyPixelWidth] as? Int, 64)
        XCTAssertThrowsError(try LTXJPEG.writePoster(rgb: [1, 2, 3], width: 64, height: 32, to: tempDir.appendingPathComponent("bad.jpg")))
        // the live preview: latent-resolution RGB enlarged x8
        let pv = tempDir.appendingPathComponent("preview.jpg")
        XCTAssertTrue(LTXJPEG.write(rgb: [UInt8](repeating: 90, count: 6 * 4 * 3), width: 6, height: 4, to: pv))
        let s3 = try XCTUnwrap(CGImageSourceCreateWithURL(pv as CFURL, nil))
        XCTAssertEqual((CGImageSourceCopyPropertiesAtIndex(s3, 0, nil) as? [CFString: Any])?[kCGImagePropertyPixelWidth] as? Int, 48)
        XCTAssertFalse(LTXJPEG.write(rgb: [1], width: 6, height: 4, to: pv.appendingPathExtension("x")))
    }

    func testMP4WriterWritesATinySyntheticClipWithAudio() async throws {
        let (w, h, frames, fps) = (64, 64, 9, 24)
        var rgb = [UInt8](repeating: 0, count: w * h * 3 * frames)
        for f in 0 ..< frames { for i in 0 ..< w * h { rgb[(f * w * h + i) * 3 + 1] = UInt8(30 + f * 20) } }
        let seconds = Double(frames) / Double(fps)
        let n = Int(48000 * seconds)
        var audio = [Float](); audio.reserveCapacity(n * 2)
        for i in 0 ..< n { let s = Float(sin(Double(i) * 2 * .pi * 440 / 48000)) * 0.2; audio.append(s); audio.append(s) }
        let url = tempDir.appendingPathComponent("clip.mp4")
        try MP4Writer.write(url: url, rgb: rgb, frames: frames, width: w, height: h, fps: fps, audio: audio, audioRate: 48000)
        let asset = AVURLAsset(url: url)
        let v = try await asset.loadTracks(withMediaType: .video), a = try await asset.loadTracks(withMediaType: .audio)
        XCTAssertEqual(v.count, 1); XCTAssertEqual(a.count, 1)
        let size = try await v[0].load(.naturalSize)
        XCTAssertEqual(Int(size.width), w); XCTAssertEqual(Int(size.height), h)
        let dur = try await asset.load(.duration).seconds
        XCTAssertEqual(dur, seconds, accuracy: 0.15)
        // without audio: video only
        let silent = tempDir.appendingPathComponent("silent.mp4")
        try MP4Writer.write(url: silent, rgb: rgb, frames: frames, width: w, height: h, fps: fps, audio: nil)
        let none = try await AVURLAsset(url: silent).loadTracks(withMediaType: .audio)
        XCTAssertEqual(none.count, 0)
    }
}
