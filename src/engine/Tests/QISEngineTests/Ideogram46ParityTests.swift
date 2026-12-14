import Foundation
import MLX
import XCTest
import QISTestSupport
@testable import QISEngine

/// Parity of the Ideogram 4.6 port against the PyTorch reference (`tools/goldens/ideogram46_capture.py`).
///
/// Two kinds of tests, both loading the converted q8 model (`QIS_IDEOGRAM46_CONVERTED`, a directory written by `qis-bench convert
/// ideogram46`; default `$QUANTUM_DEV_DATA/QIS/converted/ideogram46-parity`: the family is not published, so there is no store model) and
/// goldens (`QIS_GOLDENS`, default `$QUANTUM_DEV_DATA/QIS/goldens`, subfolder `ideogram46/`); each skips when one is absent
/// (fails with `QIS_REQUIRE_WEIGHTS=1` or `=ideogram46`).
/// They load real weights and need the GPU: do not run them while a training job holds it.
///  - `...ExactAgainstQ8Twin` (float32 compute, relative L2 1e-5, the Ideogram 4 precedent's tolerance for exact weights): the port against the
///    official reference run in float32 on the CPU with the weights of the converted model (`golden/exact/`). This is the proof of correctness:
///    both sides hold identical weights and inputs, so only float32 rounding remains.
///  - the others (bf16 compute, the production dtype) against the official bf16 goldens (MPS): regression guards whose bounds are the measured
///    bf16 noise of the official run itself (see the `...NoiseBound` constants); layout, scheduler and end to end are exact or visual checks.
final class Ideogram46ParityTests: XCTestCase {
    private static let goldenDir = "ideogram46/"

    /// `$QIS_IDEOGRAM46_CONVERTED`, else the q8 parity conversion `qis-bench convert ideogram46` wrote.
    static var convertedDirectory: URL {
        let path = ProcessInfo.processInfo.environment["QIS_IDEOGRAM46_CONVERTED"].flatMap { $0.isEmpty ? nil : $0 }
            ?? RealWeights.devData("QIS/converted/ideogram46-parity")
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    private static var cachedTransformer: Ideogram46Transformer?
    private static var cachedVAE: Flux2VAE?
    fileprivate static var cachedFloat32Transformer: Ideogram46Transformer?
    fileprivate static var cachedFloat32VAE: Flux2VAE?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override class func tearDown() {
        cachedTransformer = nil
        cachedVAE = nil
        cachedFloat32Transformer = nil
        cachedFloat32VAE = nil
        Memory.clearCache()
        super.tearDown()
    }

    // MARK: - Inputs that skip when absent

    private func golden(_ name: String) throws -> [String: MLXArray] {
        try TestPaths.loadGolden(Self.goldenDir + name)
    }

    private func convertedModel() throws -> QISStoreModel {
        let dir = Self.convertedDirectory
        try RealWeights.require("ideogram46", "converted q8 model (\(QISModelManifest.filename))",
                                dir.appendingPathComponent(QISModelManifest.filename), variable: "QIS_IDEOGRAM46_CONVERTED")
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

    // Bounds of the bf16 regression tests (the production dtype): 1.25 x the worst measured distance between the OFFICIAL bf16 golden (PyTorch,
    // MPS) and the exact float32 reference holding the same q8 weights (`exact/`, `ideogram46_capture.py --part exact-*`) over the tensors of
    // the group. Two bf16 evaluations of this network differ by that much; a bf16 port above it is noisier than the official bf16 run. They
    // guard the bf16 compute noise of the production dtype, NOT correctness: correctness is proven by the `...ExactAgainstQ8Twin` tests
    // (float32, relative L2 1e-5); a defect below these bounds is invisible here.
    private static let referenceTokenNoiseBound: Float = 0.0200  // measured 0.01604 (landscape), 0.01361 (portrait)
    private static let blockNoiseBound: Float = 0.0829  // measured 0.0040 (block 0) ... 0.0663 (block 33), text-to-image 512 px
    private static let velocityNoiseBound: Float = 0.0712  // measured 0.0570
    private static let samplerStepNoiseBound: Float = 0.0832  // measured 0.0224 ... 0.0666 over the 12 steps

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
            XCTAssertLessThan(r, Self.referenceTokenNoiseBound, "bf16 compute noise bound of the production dtype")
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
            XCTAssertLessThan(r, Self.blockNoiseBound, "block \(i): bf16 compute noise bound of the production dtype")
        }
        let r = relL2(trace.output, try XCTUnwrap(g["velocity"]))
        print("[parity] ideogram46 velocity relL2 \(r)")
        XCTAssertLessThan(r, Self.velocityNoiseBound, "bf16 compute noise bound of the production dtype")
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
            XCTAssertLessThan(r, Self.samplerStepNoiseBound, "step \(step): bf16 compute noise bound of the production dtype")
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
        let png = try RealWeights.golden("ideogram46", Self.goldenDir + "t2i_512.png")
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

// MARK: - Exact parity against the q8 twin (float32 compute)

/// The port in float32 with the converted q8 model against the official reference in float32 on the CPU holding the same weights (the
/// "twin", `ideogram46_capture.py --part exact-*`, files under `ideogram46/exact/`). Both sides hold identical weights and identical
/// inputs, so what remains is float32 rounding: the tolerance is the Ideogram 4 precedent's for exact-weight comparisons.
extension Ideogram46ParityTests {
    private static let exactTolerance: Float = 1e-5
    private static let blockCount = 34
    // Chained comparisons (34 blocks run one after the other, float32): they bound the ACCUMULATION of float32 rounding, not the port's
    // arithmetic, which is asserted block by block at `exactTolerance` (testPerBlockExactAgainstQ8Twin, every block fed the reference's own
    // input). Measured sensitivity of the reference itself (`ideogram46_capture.py --part exact-sensitivity`): multiplying the input of
    // block 0 by 1 + 6e-8 N(0, 1) (about half a float32 ulp) moves the reference's block 33 output by 1.45e-5 (edit call) and the velocity of
    // sampler step 02 by 9.6e-6.
    private static let chainedBlockTolerance: Float = 3e-5
    private static let chainedVelocityTolerance: Float = 2e-5

    private func exact(_ name: String) throws -> [String: MLXArray] {
        try TestPaths.loadGolden(Self.goldenDir + "exact/" + name)
    }

    private func float32Transformer() throws -> Ideogram46Transformer {
        if let cached = Self.cachedFloat32Transformer { return cached }
        let model = try convertedModel()
        let tr = try Ideogram46Transformer(
            prequantizedShards: try model.safetensorsURLs(for: .transformer),
            bits: try model.bits(for: .transformer),
            groupSize: try model.groupSize(for: .transformer),
            computeDType: .float32
        )
        Self.cachedFloat32Transformer = tr
        return tr
    }

    private func float32VAE() throws -> Flux2VAE {
        if let cached = Self.cachedFloat32VAE { return cached }
        let v = try Flux2VAE(safetensors: try convertedModel().safetensorsURLs(for: .vae)[0], computeDType: .float32)
        Self.cachedFloat32VAE = v
        return v
    }

    private func assertExact(_ name: String, _ actual: MLXArray, _ expected: MLXArray, tolerance: Float = Ideogram46ParityTests.exactTolerance) {
        XCTAssertEqual(actual.shape, expected.shape, "\(name): shape")
        guard actual.shape == expected.shape else { return }
        let r = relL2(actual, expected)
        let m = maxAbs(actual, expected)
        print(String(format: "[exact] ideogram46 %@ relL2=%.3e maxAbs=%.3e", name, r, m))
        XCTAssertLessThan(r, tolerance, "\(name): relL2 exceeds the precedent's \(tolerance)")
    }

    /// The golden call inputs of one transformer call, split the way the port takes them (`[text][reference][image]`).
    private struct CallInputs {
        let llmFeatures: MLXArray, x: MLXArray, refLatents: MLXArray?, t: MLXArray
        let positionIds: MLXArray, segmentIds: MLXArray, indicator: MLXArray
        let numText: Int, numRef: Int
    }

    private func callInputs(_ name: String) throws -> CallInputs {
        let g = try golden(name + ".transformer.safetensors")
        let indicator = try XCTUnwrap(g["in.indicator"]).asType(.int32)
        let ind = ints(indicator)
        let numText = ind.filter { $0 == 3 }.count
        let numRef = ind.filter { $0 == 5 }.count
        XCTAssertEqual(Array(ind[0 ..< numText]), [Int32](repeating: 3, count: numText), "\(name): text positions are not leading")
        XCTAssertEqual(Array(ind[numText ..< numText + numRef]), [Int32](repeating: 5, count: numRef), "\(name): reference positions do not follow the text")
        let segments = ints(try XCTUnwrap(g["in.segment_ids"]))
        XCTAssertEqual(Set(segments).count, 1, "\(name): one segment expected (the engine builds no segment mask)")
        return CallInputs(
            llmFeatures: try XCTUnwrap(g["in.llm_features"])[0..., 0 ..< numText, 0...],
            x: try XCTUnwrap(g["in.x"])[0..., (numText + numRef)..., 0...],
            refLatents: numRef > 0 ? try XCTUnwrap(g["in.ref_latents"])[0..., numText ..< numText + numRef, 0...] : nil,
            t: try XCTUnwrap(g["in.t"]),
            positionIds: try XCTUnwrap(g["in.position_ids"]).asType(.int32),
            segmentIds: try XCTUnwrap(g["in.segment_ids"]).asType(.int32),
            indicator: indicator,
            numText: numText, numRef: numRef
        )
    }

    private func prepared(_ tr: Ideogram46Transformer, _ c: CallInputs) -> Ideogram46Transformer.Prepared {
        tr.prepare(
            llmFeatures: c.llmFeatures, x: c.x, refLatents: c.refLatents, t: c.t, positionIds: c.positionIds,
            segmentIds: c.segmentIds, indicator: c.indicator, useSegmentMask: false
        )
    }

    private static let transformerCalls = ["t2i_512", "edit_nosnap"]

    /// Embedding stage: `llm_cond_proj`, `ref_latent_proj`, `input_proj` and the indicator embeddings, per region, against the input of block 0.
    func testEmbeddingStageExactAgainstQ8Twin() throws {
        let tr = try float32Transformer()
        for name in Self.transformerCalls {
            let c = try callInputs(name)
            let twin = try XCTUnwrap(try exact(name + ".transformer.safetensors")["block_00.in"])
            let h = prepared(tr, c).hidden
            eval(h)
            let a = c.numText, b = c.numText + c.numRef
            assertExact("\(name) embedding text region", h[0..., 0 ..< a, 0...], twin[0..., 0 ..< a, 0...])
            if c.numRef > 0 {
                assertExact("\(name) embedding reference-token projection", h[0..., a ..< b, 0...], twin[0..., a ..< b, 0...])
            }
            assertExact("\(name) embedding image region", h[0..., b..., 0...], twin[0..., b..., 0...])
        }
    }

    /// Every one of the 34 blocks fed the twin's own input of that block (no accumulation), then the final layer fed the twin's last block output.
    func testPerBlockExactAgainstQ8Twin() throws {
        let tr = try float32Transformer()
        for name in Self.transformerCalls {
            let c = try callInputs(name)
            let twin = try exact(name + ".transformer.safetensors")
            let p = prepared(tr, c)
            for i in 0 ..< Self.blockCount {
                let out = tr.applyBlock(i, try XCTUnwrap(twin[String(format: "block_%02d.in", i)]), p)
                eval(out)
                assertExact(String(format: "%@ block %02d (twin input)", name, i), out, try XCTUnwrap(twin[String(format: "block_%02d.out", i)]))
            }
            let velocity = tr.finish(try XCTUnwrap(twin[String(format: "block_%02d.out", Self.blockCount - 1)]), p)
            eval(velocity)
            assertExact("\(name) final layer (twin input)", velocity, try XCTUnwrap(twin["velocity"]))
        }
    }

    /// The whole stack chained from the golden call inputs: every block output and the velocity.
    func testChainedBlocksAndVelocityExactAgainstQ8Twin() throws {
        let tr = try float32Transformer()
        for name in Self.transformerCalls {
            let c = try callInputs(name)
            let twin = try exact(name + ".transformer.safetensors")
            let trace = tr.forwardWithTrace(
                llmFeatures: c.llmFeatures, x: c.x, refLatents: c.refLatents, t: c.t, positionIds: c.positionIds,
                segmentIds: c.segmentIds, indicator: c.indicator, useSegmentMask: false,
                recordLayers: Set(0 ..< Self.blockCount)
            )
            for i in 0 ..< Self.blockCount {
                assertExact(String(format: "%@ chained block %02d", name, i), try XCTUnwrap(trace.layers[i]), try XCTUnwrap(twin[String(format: "block_%02d.out", i)]), tolerance: Self.chainedBlockTolerance)
            }
            assertExact("\(name) chained velocity", trace.output, try XCTUnwrap(twin["velocity"]), tolerance: Self.chainedVelocityTolerance)
        }
    }

    /// The rotary tables (`cos`, `sin` of the position angles, image positions start at 65536) against the reference's.
    func testRotaryTablesExactAgainstQ8Twin() throws {
        let tr = try float32Transformer()
        for name in Self.transformerCalls {
            let twin = try exact(name + ".transformer.safetensors")
            let p = prepared(tr, try callInputs(name))
            eval(p.cos, p.sin)
            assertExact("\(name) rotary cos", p.cos, try XCTUnwrap(twin["rotary.cos"]))
            assertExact("\(name) rotary sin", p.sin, try XCTUnwrap(twin["rotary.sin"]))
        }
    }

    /// The 12 sampler calls of the 512 px text-to-image run, each fed the golden latent of its step: velocity of the image tokens.
    func testSamplerStepsExactAgainstQ8Twin() throws {
        let tr = try float32Transformer()
        let g = try golden("t2i_512.sampler.safetensors")
        let twin = try exact("t2i_512.sampler.safetensors")
        let p = Ideogram46SamplerPreset.v46Turbo12
        let (tValues, _) = try Ideogram46Scheduler.makeTimesteps(numSteps: p.numSteps, height: 512, width: 512, mu: p.mu, std: p.std, alpha: p.alpha)
        let prompt = try golden("t2i_512.prompt.safetensors")
        let text = try golden("t2i_512.text.safetensors")
        let layout = Ideogram46Layout.make(numText: ints(try XCTUnwrap(prompt["indicator"])).filter { $0 == 3 }.count, referenceGrids: [], outputGridH: 32, outputGridW: 32)
        let llm = try XCTUnwrap(text["llm_features"]).expandedDimensions(axis: 0)
        for step in 0 ..< p.numSteps {
            let out = tr(
                llmFeatures: llm, x: try XCTUnwrap(g[String(format: "z_in_%02d", step)]), refLatents: nil, t: MLXArray([tValues[p.numSteps - 1 - step]]),
                positionIds: MLXArray(layout.positionIds).reshaped(1, layout.seqLen, 3), segmentIds: MLXArray(layout.segmentIds).reshaped(1, layout.seqLen),
                indicator: MLXArray(layout.indicator).reshaped(1, layout.seqLen), useSegmentMask: false
            )
            let velocity = out[0..., layout.imageStart..., 0...]
            let expected = try XCTUnwrap(twin[String(format: "v_%02d", step)])
            assertExact(String(format: "sampler step %02d velocity", step), velocity, expected, tolerance: Self.chainedVelocityTolerance)
        }
    }

    /// The snapped reference pixels (Pillow's bicubic resize of the fixture, recovered from the reference's encoder input) are reproduced exactly.
    func testReferenceResizeExactAgainstQ8Twin() throws {
        for name in Self.referenceNames {
            let input = try XCTUnwrap(try exact("vae_encode_\(name).safetensors")["input"])  // (1, 3, H, W), pixels / 127.5 - 1
            let expected = round((input + 1) * 127.5).reshaped(3, -1)
            eval(expected)
            let pixels = expected.asType(.int32).asArray(Int32.self)
            let image = try Ideogram46ReferenceImages.load(from: Self.fixtures.appendingPathComponent(name + ".png"))
            let target = Ideogram46Sizes.snapReferenceSize(width: image.width, height: image.height)
            XCTAssertEqual([1, 3, target.height, target.width], input.shape, name)
            let resized = Ideogram46ReferenceImages.resizeBicubic(image, width: target.width, height: target.height)
            let n = target.width * target.height
            var differing = 0
            for i in 0 ..< n {
                for c in 0 ..< 3 where Int32(resized.rgb[i * 3 + c]) != pixels[c * n + i] { differing += 1 }
            }
            print("[exact] ideogram46 \(name) resized pixels differing: \(differing) of \(3 * n)")
            XCTAssertEqual(differing, 0, "\(name): resized pixels differ from Pillow's")
        }
    }

    /// Reference tokens of both fixtures: VAE encoder in float32, normalization, 4 x 4 grouping.
    func testReferenceTokensExactAgainstQ8Twin() throws {
        let v = try float32VAE()
        for name in Self.referenceNames {
            let twin = try exact("vae_encode_\(name).safetensors")
            let image = try Ideogram46ReferenceImages.load(from: Self.fixtures.appendingPathComponent(name + ".png"))
            let ref = Ideogram46ReferenceImages.encode(image, vae: v)
            assertExact("\(name) reference tokens", ref.tokens, try XCTUnwrap(twin["ref_tokens"]))
        }
    }

    /// VAE decode of the fixed 512 px latent and VAE encode (mean of the moments) of both fixtures, official unquantized weights.
    func testVAEDecodeAndEncodeExactAgainstQ8Twin() throws {
        let v = try float32VAE()
        let d = try exact("vae_decode_512.safetensors")
        let decoded = v.decode(IdeogramLatentNorm.unpack(try XCTUnwrap(d["latent_packed"]), gridH: 32, gridW: 32, dtype: .float32))
        eval(decoded)
        assertExact("vae decode 512", decoded, try XCTUnwrap(d["decoded"]))
        for name in Self.referenceNames {
            let twin = try exact("vae_encode_\(name).safetensors")
            let mean = v.encode(try XCTUnwrap(twin["input"]))
            eval(mean)
            assertExact("vae encode \(name)", mean, try XCTUnwrap(twin["moments"])[0..., 0 ..< 32, 0..., 0...])
        }
    }

    /// Qwen3-VL language tower in float32 with the converted q8 weights: embedding output, the 13 taps and the stacked features.
    func testTextTapsExactAgainstQ8Twin() throws {
        let model = try convertedModel()
        let encoder = try Ideogram46PromptEncoder(
            tokenizer: try model.tokenizer(),
            prequantizedShards: try model.safetensorsURLs(for: .textEncoder),
            bits: try model.bits(for: .textEncoder),
            groupSize: try model.groupSize(for: .textEncoder),
            computeDType: .float32
        )
        let lm = try XCTUnwrap(encoder.encoder)
        for name in Self.transformerCalls {
            let prompt = try golden(name + ".prompt.safetensors")
            let twin = try exact(name + ".text.safetensors")
            let indicator = ints(try XCTUnwrap(prompt["indicator"]))
            let numText = indicator.filter { $0 == 3 }.count
            let ids = Array(ints(try XCTUnwrap(prompt["token_ids"]))[0 ..< numText])
            if name == "t2i_512" {
                XCTAssertEqual(try encoder.tokenize(PromptsForParity.t2i, addGenerationPrompt: true), ids, "tokenizer ids")
            }
            let n = ids.count
            let states = lm.hiddenStates(
                inputIds: MLXArray(ids).reshaped(1, n), attentionMask: MLXArray.ones([1, n], dtype: .int32),
                positionIds: MLXArray(Array(0 ..< Int32(n))).reshaped(1, n)
            )
            assertExact("\(name) text embedding", states[0][0], try XCTUnwrap(twin["embed"]))
            for layer in Ideogram46PromptEncoder.tapLayers {
                assertExact(String(format: "%@ text tap %02d", name, layer), states[layer + 1][0], try XCTUnwrap(twin[String(format: "tap_%02d", layer)]))
            }
            let features = encoder.encodeText(tokenIds: ids)
            eval(features)
            assertExact("\(name) text features", features[0], try XCTUnwrap(twin["llm_features"]))
        }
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

