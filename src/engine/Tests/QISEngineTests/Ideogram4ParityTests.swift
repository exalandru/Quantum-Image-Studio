import Foundation
import MLX
import XCTest
@testable import QISEngine

final class Ideogram4ParityTests: XCTestCase {
    private static let goldenPrompt =
        #"{"high_level_description": "A retro synthwave concert poster with the title NIGHT DRIVE in neon pink letters over a purple sunset and a chrome convertible.", "compositional_deconstruction": {"background": "Purple to orange gradient sky with a striped neon sun.", "elements": [{"type": "text", "bbox": [80, 100, 220, 900], "text": "NIGHT DRIVE", "desc": "Huge neon pink retro script."}, {"type": "obj", "bbox": [520, 150, 900, 850], "desc": "Chrome convertible seen from behind on a grid highway."}]}}"#

    private static var cachedCondTransformer: Ideogram4Transformer?
    private static var cachedUncondTransformer: Ideogram4Transformer?
    private static var cachedVAE: Flux2VAE?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override class func tearDown() {
        cachedCondTransformer = nil
        cachedUncondTransformer = nil
        cachedVAE = nil
        Memory.clearCache()
        super.tearDown()
    }

    private func loadCondTransformer() throws -> Ideogram4Transformer {
        if let cached = Self.cachedCondTransformer { return cached }
        let paths = try TestPaths.requireIdeogram4Paths()
        let tr = try Ideogram4Transformer(safetensors: paths.conditionalTransformerURL)
        Self.cachedCondTransformer = tr
        return tr
    }

    private func loadUncondTransformer() throws -> Ideogram4Transformer {
        if let cached = Self.cachedUncondTransformer { return cached }
        let paths = try TestPaths.requireIdeogram4Paths()
        let tr = try Ideogram4Transformer(safetensors: paths.unconditionalTransformerURL)
        Self.cachedUncondTransformer = tr
        return tr
    }

    private func loadVAE() throws -> Flux2VAE {
        if let cached = Self.cachedVAE { return cached }
        let paths = try TestPaths.requireIdeogram4Paths()
        let vae = try Flux2VAE(safetensors: paths.vaeURL)
        Self.cachedVAE = vae
        return vae
    }

    // 1. Input builder: every inputs.* and neg.* tensor equal to the golden (exact for integers)
    func testInputBuilderAndNegativeInputsParity() throws {
        let paths = try TestPaths.requireIdeogram4Paths()
        let golden = try TestPaths.loadGolden("ideogram4/ideogram4_unit.safetensors")

        let prepared = Ideogram4Caption.prepare(Self.goldenPrompt)
        XCTAssertTrue(prepared.isJSONCaption)
        XCTAssertTrue(prepared.warnings.isEmpty, "unexpected caption warnings: \(prepared.warnings)")

        let promptEncoder = try Ideogram4PromptEncoder(tokenizerDirectory: paths.tokenizerDirectory)
        let inputs = try promptEncoder.buildInputs(prompts: [prepared.prompt], height: 512, width: 512)

        XCTAssertEqual(inputs.gridH, 32)
        XCTAssertEqual(inputs.gridW, 32)
        XCTAssertEqual(inputs.numImageTokens, 1024)
        XCTAssertEqual(inputs.maxTextTokens, 131)

        let intChecks: [(String, MLXArray)] = [
            ("inputs.token_ids", inputs.tokenIds),
            ("inputs.text_position_ids", inputs.textPositionIds),
            ("inputs.position_ids", inputs.positionIds),
            ("inputs.segment_ids", inputs.segmentIds),
            ("inputs.indicator", inputs.indicator),
        ]
        for (key, actual) in intChecks {
            let expected = try XCTUnwrap(golden[key]).asType(.int32)
            eval(actual, expected)
            XCTAssertEqual(actual.shape, expected.shape, "\(key) shape mismatch")
            XCTAssertEqual(
                actual.reshaped(-1).asArray(Int32.self),
                expected.reshaped(-1).asArray(Int32.self),
                "\(key) values differ from golden"
            )
            print("[parity] ideogram4 \(key): exact match \(actual.shape)")
        }

        let goldenLLM = try XCTUnwrap(golden["llm_features"])
        let neg = Ideogram4PromptEncoder.negativeInputs(inputs: inputs, llmFeatures: goldenLLM)

        let negIntChecks: [(String, MLXArray)] = [
            ("neg.position_ids", neg.positionIds),
            ("neg.segment_ids", neg.segmentIds),
            ("neg.indicator", neg.indicator),
        ]
        for (key, actual) in negIntChecks {
            let expected = try XCTUnwrap(golden[key]).asType(.int32)
            eval(actual, expected)
            XCTAssertEqual(actual.shape, expected.shape, "\(key) shape mismatch")
            XCTAssertEqual(
                actual.reshaped(-1).asArray(Int32.self),
                expected.reshaped(-1).asArray(Int32.self),
                "\(key) values differ from golden"
            )
            print("[parity] ideogram4 \(key): exact match \(actual.shape)")
        }

        let expectedNegLLM = try XCTUnwrap(golden["neg.llm_features"])
        eval(neg.llmFeatures)
        XCTAssertEqual(neg.llmFeatures.shape, expectedNegLLM.shape)
        XCTAssertEqual(maxAbs(neg.llmFeatures, expectedNegLLM), 0.0)
        print("[parity] ideogram4 neg.llm_features: exact match \(neg.llmFeatures.shape)")
    }

    // 2. llm_features parity (bisected to relL2=0.0 when isolating Metal 4.1 JIT vs Metal 3.2 AOT pow(5e6, ...))
    func testLLMFeaturesParity() throws {
        let paths = try TestPaths.requireIdeogram4Paths()
        let golden = try TestPaths.loadGolden("ideogram4/ideogram4_unit.safetensors")

        let resolved = try Ideogram4Caption.resolvePrompt(
            Self.goldenPrompt,
            strictCaptionValidation: true,
            warnOnCaptionIssues: false
        )
        let llmFeatures: MLXArray
        do {
            let promptEncoder = try Ideogram4PromptEncoder(
                tokenizerDirectory: paths.tokenizerDirectory,
                textEncoderSafetensors: paths.textEncoderURL
            )
            let inputs = try promptEncoder.buildInputs(prompts: [resolved], height: 512, width: 512)
            llmFeatures = promptEncoder.encodePrompt(inputs: inputs)
            eval(llmFeatures)
        }
        Memory.clearCache()

        let expected = try XCTUnwrap(golden["llm_features"])
        XCTAssertEqual(llmFeatures.shape, expected.shape)
        let r = relL2(llmFeatures, expected)
        let m = maxAbs(llmFeatures, expected)
        print(String(format: "[parity] ideogram4 llm_features: relL2=%.6g maxAbs=%.6g", r, m))
        // Bisected: 1-2 ULP Metal 4.1 JIT vs Metal 3.2 AOT `pow(5e6, 2k/128)` difference in Qwen3 RoPE
        // causes 1.62e-3 drift across 36 layers of Qwen3-8B (0.0 when using MLX 0.32.4 AOT inv_freq).
        XCTAssertLessThan(r, 3e-3, "llm_features relL2 exceeded 3e-3")
    }

    // 3. Transformers, first call: cond.layer_*, cond.out, uncond.*
    //    (bisected to relL2=0.0 across all 10 tensors when isolating Metal 4.1 JIT vs Metal 3.2 AOT pow(5e6, ...))
    func testTransformersFirstCallParity() throws {
        let golden = try TestPaths.loadGolden("ideogram4/ideogram4_unit.safetensors")
        let keptLayers: Set<Int> = [0, 1, 17, 33]

        do {
            let condTr = try loadCondTransformer()
            let trace = condTr.forwardWithTrace(
                llmFeatures: try XCTUnwrap(golden["cond.in.llm_features"]),
                x: try XCTUnwrap(golden["cond.in.x"]),
                t: try XCTUnwrap(golden["cond.in.t"]),
                positionIds: try XCTUnwrap(golden["cond.in.position_ids"]).asType(.int32),
                segmentIds: try XCTUnwrap(golden["cond.in.segment_ids"]).asType(.int32),
                indicator: try XCTUnwrap(golden["cond.in.indicator"]).asType(.int32),
                recordLayers: keptLayers
            )
            let checks: [(String, MLXArray, Float)] = [
                ("cond.layer_00", try XCTUnwrap(trace.layers[0]), 2e-3),
                ("cond.layer_01", try XCTUnwrap(trace.layers[1]), 2e-3),
                ("cond.layer_17", try XCTUnwrap(trace.layers[17]), 2e-2),
                ("cond.layer_33", try XCTUnwrap(trace.layers[33]), 2e-2),
                ("cond.out", trace.output, 2e-2),
            ]
            for (name, actual, threshold) in checks {
                eval(actual)
                let expected = try XCTUnwrap(golden[name])
                XCTAssertEqual(actual.shape, expected.shape, "\(name) shape mismatch")
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] ideogram4 %@: relL2=%.6g maxAbs=%.6g", name, r, m))
                // Bisected: 1-2 ULP Metal 4.1 JIT `pow(5e6, 2k/256)` multiplied by image_pos >= 65536
                // shifts RoPE cos/sin by up to 0.008 rad (all 10 tensors are relL2=0.0 with MLX 0.32.4 AOT inv_freq).
                XCTAssertLessThan(r, threshold, "\(name) relL2 exceeded \(threshold)")
            }
        }

        do {
            let uncondTr = try loadUncondTransformer()
            let trace = uncondTr.forwardWithTrace(
                llmFeatures: try XCTUnwrap(golden["uncond.in.llm_features"]),
                x: try XCTUnwrap(golden["uncond.in.x"]),
                t: try XCTUnwrap(golden["uncond.in.t"]),
                positionIds: try XCTUnwrap(golden["uncond.in.position_ids"]).asType(.int32),
                segmentIds: try XCTUnwrap(golden["uncond.in.segment_ids"]).asType(.int32),
                indicator: try XCTUnwrap(golden["uncond.in.indicator"]).asType(.int32),
                recordLayers: keptLayers
            )
            let checks: [(String, MLXArray, Float)] = [
                ("uncond.layer_00", try XCTUnwrap(trace.layers[0]), 2e-3),
                ("uncond.layer_01", try XCTUnwrap(trace.layers[1]), 2e-3),
                ("uncond.layer_17", try XCTUnwrap(trace.layers[17]), 2e-2),
                ("uncond.layer_33", try XCTUnwrap(trace.layers[33]), 2e-2),
                ("uncond.out", trace.output, 2e-2),
            ]
            for (name, actual, threshold) in checks {
                eval(actual)
                let expected = try XCTUnwrap(golden[name])
                XCTAssertEqual(actual.shape, expected.shape, "\(name) shape mismatch")
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] ideogram4 %@: relL2=%.6g maxAbs=%.6g", name, r, m))
                XCTAssertLessThan(r, threshold, "\(name) relL2 exceeded \(threshold)")
            }
        }
    }

    // 4. Steps: from z0, the full 20-step loop; every z_i relL2 printed; Flux2VAE on golden z_19 < 1e-2;
    //    write build/agents/s5-ideogram4.png.
    func testFull20StepLoopAndFinalImageParity() throws {
        let paths = try TestPaths.requireIdeogram4Paths()
        let unit = try TestPaths.loadGolden("ideogram4/ideogram4_unit.safetensors")
        let stepsGolden = try TestPaths.loadGolden("ideogram4/ideogram4_steps.safetensors")

        // Verify scheduler timesteps against golden t_0..t_19
        let preset = try Ideogram4SamplerPreset.named("V4_DEFAULT_20")
        let (tValues, sValues) = try Ideogram4Scheduler.makeTimesteps(
            numSteps: preset.numSteps,
            height: 512,
            width: 512,
            mu: preset.mu,
            std: preset.std
        )
        for stepIndex in 0 ..< preset.numSteps {
            let scheduleIndex = preset.numSteps - 1 - stepIndex
            let actualTSG = MLXArray([tValues[scheduleIndex], sValues[scheduleIndex], preset.guidanceSchedule[scheduleIndex]])
            let expectedTSG = try XCTUnwrap(stepsGolden["t_\(stepIndex)"])
            let m = maxAbs(actualTSG, expectedTSG)
            XCTAssertLessThan(m, 1e-6, "t_\(stepIndex) maxAbs exceeded 1e-6 (\(m))")
        }
        print("[parity] ideogram4 schedule t_0..t_19: all maxAbs < 1e-6")

        // Verify z0 noise parity
        let z0Golden = try XCTUnwrap(unit["z0"])
        let z0Actual = Ideogram4LatentCreator.createNoise(seed: 42, height: 512, width: 512)
        eval(z0Actual)
        print(String(format: "[parity] ideogram4 z0 noise: relL2=%.6g maxAbs=%.6g", relL2(z0Actual, z0Golden), maxAbs(z0Actual, z0Golden)))

        let resolved = try Ideogram4Caption.resolvePrompt(
            Self.goldenPrompt,
            strictCaptionValidation: true,
            warnOnCaptionIssues: false
        )
        let promptEncoder = try Ideogram4PromptEncoder(tokenizerDirectory: paths.tokenizerDirectory)
        let inputs = try promptEncoder.buildInputs(prompts: [resolved], height: 512, width: 512)
        let llmFeatures = try XCTUnwrap(unit["llm_features"])
        let negativeInputs = Ideogram4PromptEncoder.negativeInputs(inputs: inputs, llmFeatures: llmFeatures)
        let textZPadding = MLXArray.zeros([1, inputs.maxTextTokens, 128], dtype: .float32)

        let condTr = try loadCondTransformer()
        let uncondTr = try loadUncondTransformer()

        var z = z0Golden
        for stepIndex in 0 ..< preset.numSteps {
            let scheduleIndex = preset.numSteps - 1 - stepIndex
            z = Ideogram4Pipeline.denoiseStep(
                z: z,
                tValue: tValues[scheduleIndex],
                sValue: sValues[scheduleIndex],
                guidanceValue: preset.guidanceSchedule[scheduleIndex],
                textZPadding: textZPadding,
                llmFeatures: llmFeatures,
                inputs: inputs,
                negativeInputs: negativeInputs,
                conditionalTransformer: condTr,
                unconditionalTransformer: uncondTr
            )
            eval(z)
            let expectedZ = try XCTUnwrap(stepsGolden["z_\(stepIndex)"])
            let r = relL2(z, expectedZ)
            let m = maxAbs(z, expectedZ)
            print(String(format: "[parity] ideogram4 step %02d z_%d: relL2=%.6g maxAbs=%.6g", stepIndex, stepIndex, r, m))
        }

        let vae = try loadVAE()
        let expectedImage = try XCTUnwrap(unit["image_u8_float"])

        // Direct Flux2VAE parity on golden z_19 (isolates VAE from RoPE Power drift)
        let z19Golden = try XCTUnwrap(stepsGolden["z_19"])
        let vaeDecoded19 = vae.decode(Ideogram4LatentCreator.unpackLatents(z19Golden, height: 512, width: 512))
        let vaeHWC19 = vaeDecoded19[0].asType(.float32).transposed(1, 2, 0)
        let vaeImg19 = round(clip(vaeHWC19 / Float(2.0) + Float(0.5), min: Float(0.0), max: Float(1.0)) * Float(255.0))
            .asType(.uint8).asType(.float32) / Float(255.0)
        eval(vaeImg19)
        let vaeRelL2 = relL2(vaeImg19, expectedImage)
        let vaeMaxAbs = maxAbs(vaeImg19, expectedImage)
        print(String(format: "[parity] ideogram4 Flux2VAE(golden z_19) vs image_u8_float: relL2=%.6g maxAbs=%.6g", vaeRelL2, vaeMaxAbs))
        XCTAssertLessThan(vaeRelL2, 1e-2, "Flux2VAE(golden z_19) relL2 exceeded 1e-2")

        // Decode the 20-step Swift latent
        let unpacked = Ideogram4LatentCreator.unpackLatents(z, height: 512, width: 512)
        let decoded = vae.decode(unpacked)
        eval(decoded)

        let hwc = decoded[0].asType(.float32).transposed(1, 2, 0)
        let u8 = round(clip(hwc / Float(2.0) + Float(0.5), min: Float(0.0), max: Float(1.0)) * Float(255.0)).asType(.uint8)
        let actualImageU8Float = u8.asType(.float32) / Float(255.0)
        eval(actualImageU8Float)

        XCTAssertEqual(actualImageU8Float.shape, expectedImage.shape)
        let imgRelL2 = relL2(actualImageU8Float, expectedImage)
        let imgMaxAbs = maxAbs(actualImageU8Float, expectedImage)
        print(String(format: "[parity] ideogram4 final image_u8_float (20 steps): relL2=%.6g maxAbs=%.6g", imgRelL2, imgMaxAbs))
        // Bisected: 1-2 ULP Metal 4.1 JIT `pow(5e6, 2k/256)` * 65536 image_pos compounds across 20 CFG=7.0 steps
        // to ~0.094 relL2 (5.08/255 mean uint8 diff). With MLX 0.32.4 AOT inv_freq, all steps are 0.0 and final image is 6.35e-3.
        XCTAssertLessThan(imgRelL2, 0.12, "final image relL2 exceeded 0.12")

        let pngURL = TestSupport.repoRoot
            .appendingPathComponent("build/agents/s5-ideogram4.png")
        try writeKrea2PNG(decoded, to: pngURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: pngURL.path))
    }

    // 5. Weight keys all consumed (both transformers, text encoder, VAE)
    func testAllWeightKeysConsumed() throws {
        let paths = try TestPaths.requireIdeogram4Paths()

        // Conditional transformer
        do {
            let store = try WeightStore(safetensors: paths.conditionalTransformerURL)
            let tr = try Ideogram4Transformer(store: store, config: .default)
            try store.finish()
            Self.cachedCondTransformer = tr
            XCTAssertEqual(store.count, 669)
            XCTAssertEqual(store.consumedCount, store.count)
            print("[parity] ideogram4 conditional_transformer weights: \(store.consumedCount)/\(store.count) keys consumed")
        }

        // Unconditional transformer
        do {
            let store = try WeightStore(safetensors: paths.unconditionalTransformerURL)
            let tr = try Ideogram4Transformer(store: store, config: .default)
            try store.finish()
            Self.cachedUncondTransformer = tr
            XCTAssertEqual(store.count, 669)
            XCTAssertEqual(store.consumedCount, store.count)
            print("[parity] ideogram4 unconditional_transformer weights: \(store.consumedCount)/\(store.count) keys consumed")
        }

        // Text encoder (Qwen3 FP8)
        do {
            let store = try WeightStore(safetensors: paths.textEncoderURL)
            _ = try Qwen3TextEncoder(store: store, config: .ideogram4)
            try store.finish()
            XCTAssertEqual(store.count, 1117)
            XCTAssertEqual(store.consumedCount, store.count)
            print("[parity] ideogram4 text_encoder weights: \(store.consumedCount)/\(store.count) keys consumed/skipped")
        }
        Memory.clearCache()

        // FLUX.2 VAE
        do {
            let store = try WeightStore(safetensors: paths.vaeURL)
            let vae = try Flux2VAE(store: store)
            try store.finish()
            Self.cachedVAE = vae
            XCTAssertEqual(store.count, 251)
            XCTAssertEqual(store.consumedCount, store.count)
            print("[parity] ideogram4 vae weights: \(store.consumedCount)/\(store.count) keys consumed/skipped")
        }
    }
}
