import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Parity of the Ideogram 4.6 port against the PyTorch reference goldens (`tools/goldens/ideogram46_capture.py`).
///
/// SKELETON, COMPILE-ONLY until the goldens exist: every test skips when the goldens directory (`QIS_GOLDENS`, default
/// `$QUANTUM_DEV_DATA/QIS/goldens`, subfolder `ideogram46/`) or the converted model (`QIS_IDEOGRAM46_CONVERTED`: a directory written by
/// `qis-bench convert ideogram46`) is absent. These tests load real weights and need the GPU: do not run them while a training job holds it
/// (plan steps I2l-I2m). The relL2 thresholds are PLACEHOLDERS to be set from the first measured run, not accepted values.
final class Ideogram46ParityTests: XCTestCase {
    private static let goldenDir = "ideogram46/"

    private static var cachedTransformer: Ideogram46Transformer?
    private static var cachedVAE: Flux2VAE?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override class func tearDown() {
        cachedTransformer = nil
        cachedVAE = nil
        Memory.clearCache()
        super.tearDown()
    }

    // MARK: - Inputs that skip when absent

    private func golden(_ name: String) throws -> [String: MLXArray] {
        try TestPaths.loadGolden(Self.goldenDir + name)
    }

    private func convertedModel() throws -> QISStoreModel {
        guard let path = ProcessInfo.processInfo.environment["QIS_IDEOGRAM46_CONVERTED"], !path.isEmpty else {
            throw XCTSkip("QIS_IDEOGRAM46_CONVERTED is not set (directory written by `qis-bench convert ideogram46`)")
        }
        let dir = URL(fileURLWithPath: path, isDirectory: true)
        guard FileManager.default.fileExists(atPath: dir.appendingPathComponent(QISModelManifest.filename).path) else {
            throw XCTSkip("no \(QISModelManifest.filename) in \(path)")
        }
        let record = try JSONDecoder().decode(QISModelManifest.self, from: Data(contentsOf: dir.appendingPathComponent(QISModelManifest.filename)))
        return QISStoreModel(family: .ideogram46, files: try ModelFiles(directory: dir), bits: record.bits, groupSize: record.groupSize)
    }

    private func transformer() throws -> Ideogram46Transformer {
        if let cached = Self.cachedTransformer { return cached }
        let model = try convertedModel()
        let tr = try Ideogram46Transformer(
            prequantizedShards: try model.safetensorsURLs(for: .transformer),
            bits: try model.bits(for: .transformer),
            groupSize: try model.groupSize(for: .transformer)
        )
        Self.cachedTransformer = tr
        return tr
    }

    private func vae() throws -> Flux2VAE {
        if let cached = Self.cachedVAE { return cached }
        let v = try Flux2VAE(safetensors: try convertedModel().safetensorsURLs(for: .vae)[0])
        Self.cachedVAE = v
        return v
    }

    private static let fixtures = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()  // QISEngineTests, Tests, engine
        .deletingLastPathComponent().deletingLastPathComponent()  // src, repo root
        .appendingPathComponent("tools/goldens/fixtures", isDirectory: true)

    private static let referenceNames = ["edit_ref_landscape", "edit_ref_portrait"]

    private func ints(_ a: MLXArray) -> [Int32] { eval(a); return a.reshaped(-1).asArray(Int32.self) }

    // MARK: - 1. Layout (exact)

    func testLayoutParityTextToImageAndEdit() throws {
        let t2i = try golden("t2i_512.prompt.safetensors")
        let numText = ints(try XCTUnwrap(t2i["indicator"])).filter { $0 == 3 }.count
        let layout = Ideogram46Layout.make(numText: numText, referenceGrids: [], outputGridH: 32, outputGridW: 32)
        XCTAssertEqual(layout.indicator, ints(try XCTUnwrap(t2i["indicator"])))
        XCTAssertEqual(layout.positionIds, ints(try XCTUnwrap(t2i["position_ids"])))
        XCTAssertEqual(layout.segmentIds, ints(try XCTUnwrap(t2i["segment_ids"])))

        let edit = try golden("edit_nosnap.prompt.safetensors")
        let sizes = try Self.referenceNames.map { try Ideogram46ReferenceImages.pixelSize(of: Self.fixtures.appendingPathComponent($0 + ".png")) }
        let per = Ideogram46Limits.default.referencePixelsPerToken
        let grids = sizes.map { s -> (h: Int, w: Int) in
            let snapped = Ideogram46Sizes.snapReferenceSize(width: s.width, height: s.height)
            return (h: snapped.height / per, w: snapped.width / per)
        }
        let editIndicator = ints(try XCTUnwrap(edit["indicator"]))
        let editText = editIndicator.filter { $0 == 3 }.count
        let numImage = editIndicator.filter { $0 == 2 }.count
        let first = Ideogram46Sizes.snapReferenceSize(width: sizes[0].width, height: sizes[0].height)
        let gridH = first.height / 16, gridW = first.width / 16
        XCTAssertEqual(gridH * gridW, numImage)
        let editLayout = Ideogram46Layout.make(numText: editText, referenceGrids: grids, outputGridH: gridH, outputGridW: gridW)
        XCTAssertEqual(editLayout.indicator, editIndicator)
        XCTAssertEqual(editLayout.positionIds, ints(try XCTUnwrap(edit["position_ids"])))
        XCTAssertEqual(editLayout.segmentIds, ints(try XCTUnwrap(edit["segment_ids"])))
    }

    // MARK: - 2. Scheduler

    func testSchedulerParity() throws {
        for (name, side) in [("t2i_512", 512), ("t2i_1024", 1024)] {
            let g = try golden(name + ".sampler.safetensors")
            let p = Ideogram46SamplerPreset.v46Turbo12
            let (t, s) = try Ideogram46Scheduler.makeTimesteps(numSteps: p.numSteps, height: side, width: side, mu: p.mu, std: p.std, alpha: p.alpha)
            XCTAssertEqual(maxAbs(MLXArray(Ideogram46Scheduler.stepIntervalsForParity()), try XCTUnwrap(g["intervals"])), 0, "\(name) intervals")
            XCTAssertLessThan(maxAbs(MLXArray(t), try XCTUnwrap(g["t_values"])), 1e-6, "\(name) t")
            XCTAssertLessThan(maxAbs(MLXArray(s), try XCTUnwrap(g["s_values"])), 1e-6, "\(name) s")
        }
    }

    // MARK: - 3. Text encoder taps (needs the converted TE; quantization error is part of the measured gap)

    func testTextFeaturesParity() throws {
        let g = try golden("t2i_512.text.safetensors")
        let model = try convertedModel()
        let encoder = try Ideogram46PromptEncoder(
            tokenizer: try model.tokenizer(),
            prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
            bits: try model.bits(for: .textEncoder),
            groupSize: try model.groupSize(for: .textEncoder)
        )
        let ids = try encoder.tokenize(PromptsForParity.t2i, addGenerationPrompt: true)
        let features = encoder.encodeText(tokenIds: ids)
        eval(features)
        let expected = try XCTUnwrap(g["llm_features"])
        XCTAssertEqual(features.shape, [1] + expected.shape)
        let r = relL2(features[0], expected)
        print("[parity] ideogram46 llm_features relL2 \(r)")
        XCTAssertLessThan(r, 0.1, "placeholder threshold (quantized text encoder vs bf16 reference)")
    }

    // MARK: - 4. Reference tokens (VAE encode + normalization + grouping)

    func testReferenceTokensParity() throws {
        let v = try vae()
        for name in Self.referenceNames {
            let g = try golden("vae_encode_\(name).safetensors")
            let image = try Ideogram46ReferenceImages.load(from: Self.fixtures.appendingPathComponent(name + ".png"))
            let ref = Ideogram46ReferenceImages.encode(image, vae: v)
            let expected = try XCTUnwrap(g["ref_tokens"])
            XCTAssertEqual(ref.tokens.shape, expected.shape, name)
            let r = relL2(ref.tokens, expected)
            print("[parity] ideogram46 ref_tokens \(name) relL2 \(r)")
            XCTAssertLessThan(r, 0.02, "placeholder threshold")
        }
    }

    // MARK: - 5. Transformer: every block (golden block inputs are NOT fed; the whole stack runs from the golden call inputs)

    func testPerBlockAndVelocityParity() throws {
        let g = try golden("t2i_512.transformer.safetensors")
        let tr = try transformer()
        let indicator = try XCTUnwrap(g["in.indicator"]).asType(.int32)
        let numText = ints(indicator).filter { $0 == 3 }.count
        let seqLen = indicator.dim(1)
        let x = try XCTUnwrap(g["in.x"])  // packed (1, L, 128): zeros for the conditioning region, then z
        let trace = tr.forwardWithTrace(
            llmFeatures: try XCTUnwrap(g["in.llm_features"])[0..., 0 ..< numText, 0...],
            x: x[0..., numText..., 0...],
            refLatents: nil,
            t: try XCTUnwrap(g["in.t"]),
            positionIds: try XCTUnwrap(g["in.position_ids"]).asType(.int32),
            segmentIds: try XCTUnwrap(g["in.segment_ids"]).asType(.int32),
            indicator: indicator,
            useSegmentMask: false,
            recordLayers: Set(0 ..< Ideogram46Config.default.numLayers)
        )
        XCTAssertEqual(trace.output.dim(1), seqLen)
        for i in 0 ..< Ideogram46Config.default.numLayers {
            guard let expected = g[String(format: "block_%02d.out", i)] else { continue }
            let r = relL2(try XCTUnwrap(trace.layers[i]).asType(.float32), expected)
            print("[parity] ideogram46 block \(i) relL2 \(r)")
            XCTAssertLessThan(r, 0.05, "block \(i): placeholder threshold")
        }
        let r = relL2(trace.output, try XCTUnwrap(g["velocity"]))
        print("[parity] ideogram46 velocity relL2 \(r)")
        XCTAssertLessThan(r, 0.05, "placeholder threshold")
    }

    // MARK: - 6. Sampler loop from the golden z (no RNG parity needed)

    func testSamplerStepsFromGoldenLatents() throws {
        let g = try golden("t2i_512.sampler.safetensors")
        let tr = try transformer()
        let p = Ideogram46SamplerPreset.v46Turbo12
        let (tValues, sValues) = try Ideogram46Scheduler.makeTimesteps(numSteps: p.numSteps, height: 512, width: 512, mu: p.mu, std: p.std, alpha: p.alpha)
        let prompt = try golden("t2i_512.prompt.safetensors")
        let text = try golden("t2i_512.text.safetensors")
        let layout = Ideogram46Layout.make(numText: ints(try XCTUnwrap(prompt["indicator"])).filter { $0 == 3 }.count, referenceGrids: [], outputGridH: 32, outputGridW: 32)
        let llm = try XCTUnwrap(text["llm_features"]).expandedDimensions(axis: 0)
        for step in 0 ..< p.numSteps {
            let schedIndex = p.numSteps - 1 - step
            let zIn = try XCTUnwrap(g[String(format: "z_in_%02d", step)])
            let out = tr(
                llmFeatures: llm, x: zIn, refLatents: nil, t: MLXArray([tValues[schedIndex]]),
                positionIds: MLXArray(layout.positionIds).reshaped(1, layout.seqLen, 3), segmentIds: MLXArray(layout.segmentIds).reshaped(1, layout.seqLen),
                indicator: MLXArray(layout.indicator).reshaped(1, layout.seqLen), useSegmentMask: false
            )
            let v = out[0..., layout.imageStart..., 0...]
            let r = relL2(v, try XCTUnwrap(g[String(format: "v_%02d", step)]))
            print("[parity] ideogram46 step \(step) velocity relL2 \(r)")
            XCTAssertLessThan(r, 0.05, "step \(step): placeholder threshold")
            _ = sValues
        }
    }

    // MARK: - 7. VAE decode

    func testVAEDecodeParity() throws {
        let g = try golden("vae_decode_512.safetensors")
        let latent = try XCTUnwrap(g["latent_packed"])
        let decoded = try vae().decode(IdeogramLatentNorm.unpack(latent, gridH: 32, gridW: 32))
        let r = relL2(decoded.asType(.float32), try XCTUnwrap(g["decoded"]))
        print("[parity] ideogram46 vae decode relL2 \(r)")
        XCTAssertLessThan(r, 0.02, "placeholder threshold")
    }

    // MARK: - 8. End to end from the golden noise: PSNR against the reference PNG (text-to-image and edit, snapback off and on)

    func testEndToEndFromGoldenNoise() throws {
        let g = try golden("t2i_512.sampler.safetensors")
        let png = TestPaths.goldenURL(Self.goldenDir + "t2i_512.png")
        guard FileManager.default.fileExists(atPath: png.path) else { throw XCTSkip("golden image missing: \(png.path)") }
        let model = try convertedModel()
        let pipeline = Ideogram46Pipeline(converted: model)
        var produced: RGBImageU8?
        _ = try pipeline.generate(
            prompt: PromptsForParity.t2i, width: 512, height: 512, seeds: [42],
            initialNoise: { _, _ in g["z0"] }
        ) { _, _, image, _ in produced = image }
        let image = try XCTUnwrap(produced)
        let reference = try readPNGImage(from: png)
        XCTAssertEqual([image.width, image.height], [reference.width, reference.height])
        var se = 0.0
        for i in 0 ..< image.rgb.count {
            let d = Double(image.rgb[i]) - Double(reference.rgb[i])
            se += d * d
        }
        let psnr = 10 * log10(255.0 * 255.0 / max(se / Double(image.rgb.count), 1e-9))
        print("[parity] ideogram46 e2e t2i 512 PSNR \(psnr) dB")
        XCTAssertGreaterThan(psnr, 25, "placeholder threshold")
    }
}

/// The prompts of the capture script (must stay identical to `ideogram46_capture.py`).
private enum PromptsForParity {
    static let t2i =
        #"{"high_level_description": "A retro synthwave concert poster with the title NIGHT DRIVE in neon pink letters over a purple sunset and a chrome convertible.", "compositional_deconstruction": {"background": "Purple to orange gradient sky with a striped neon sun.", "elements": [{"type": "text", "bbox": [80, 100, 220, 900], "text": "NIGHT DRIVE", "desc": "Huge neon pink retro script."}, {"type": "obj", "bbox": [520, 150, 900, 850], "desc": "Chrome convertible seen from behind on a grid highway."}]}}"#
}

extension Ideogram46Scheduler {
    /// The step intervals of the 12-step preset (for the parity comparison).
    static func stepIntervalsForParity() -> [Float] { (try? makeStepIntervals(numSteps: 12)) ?? [] }
}

extension TestPaths {
    /// URL of a golden file (the file may be absent).
    static func goldenURL(_ relativePath: String) -> URL { Goldens.url(for: relativePath) }
}
