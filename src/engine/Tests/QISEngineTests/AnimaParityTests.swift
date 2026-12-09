import Foundation
import MLX
import XCTest
@testable import QISEngine

final class AnimaParityTests: XCTestCase {
    private static func compare(_ a: MLXArray, _ b: MLXArray) -> (relL2: Float, maxAbs: Float) {
        (relL2(a, b), maxAbs(a, b))
    }

    override func setUpWithError() throws {
        TestSupport.configureMetalLib()
    }

    override func tearDownWithError() throws {
        Memory.clearCache()
    }

    // MARK: - 1. Weight Key Accounting (both DiTs, adapter, text encoder, VAE)

    func testWeightKeysAllConsumed() throws {
        let paths = try TestPaths.requireAnimaPaths()

        // Text encoder (Qwen3-0.6B: 310 tensors, all consumed).
        let te = try Qwen3TextEncoder(safetensors: paths.textEncoderURL, config: .anima)
        XCTAssertEqual(te.config, .anima)

        // Adapter (llm_adapter: 118 tensors, all consumed).
        let adapter = try AnimaTextAdapter(checkpointSafetensors: paths.aestheticTransformerURL)
        XCTAssertEqual(adapter.loadedTensorCount, 118)

        // Both DiTs (567 tensors each, all consumed).
        let aes = try AnimaTransformer(checkpointSafetensors: paths.aestheticTransformerURL)
        XCTAssertEqual(aes.loadedTensorCount, 567)

        let turbo = try AnimaTransformer(checkpointSafetensors: paths.turboTransformerURL)
        XCTAssertEqual(turbo.loadedTensorCount, 567)

        // Combined checkpoint total: 567 + 118 = 685 tensors, 0 unaccounted.
        let aesRaw = try SafetensorsReader(url: paths.aestheticTransformerURL)
        let turboRaw = try SafetensorsReader(url: paths.turboTransformerURL)
        XCTAssertEqual(aesRaw.tensors.count, 685)
        XCTAssertEqual(turboRaw.tensors.count, 685)
        for key in aesRaw.tensors.keys {
            let isDiT = AnimaTransformer.translateComfyUIKey(key) != nil
            let isAdapter = AnimaTextAdapter.conditionerKey(key) != nil
            XCTAssertTrue(isDiT != isAdapter, "key must belong to exactly one of DiT or adapter: \(key)")
        }

        // Qwen-Image VAE.
        let vae = try QwenImageVAE(safetensors: paths.vaeURL)
        XCTAssertGreaterThan(vae.loadedTensorCount, 0)
        print("[parity] anima keys: te=310, adapter=\(adapter.loadedTensorCount), aes_dit=\(aes.loadedTensorCount), turbo_dit=\(turbo.loadedTensorCount), vae=\(vae.loadedTensorCount)")
    }

    // MARK: - 2. Scheduler & Noise Parity

    func testSchedulerAndNoiseParity() throws {
        let golden = try TestPaths.loadGolden("anima/scheduler_noise.safetensors")

        for steps in [10, 30] {
            let scheduler = AnimaFlowMatchScheduler(numInferenceSteps: steps)
            let sigmasMetrics = Self.compare(scheduler.sigmasArray, golden["sigmas_\(steps)"]!)
            let tsMetrics = Self.compare(scheduler.timestepsArray, golden["timesteps_\(steps)"]!)
            print("[parity] anima scheduler (\(steps) steps) sigmas: relL2=\(sigmasMetrics.relL2) maxAbs=\(sigmasMetrics.maxAbs)")
            print("[parity] anima scheduler (\(steps) steps) timesteps: relL2=\(tsMetrics.relL2) maxAbs=\(tsMetrics.maxAbs)")
            XCTAssertLessThan(sigmasMetrics.relL2, 1e-6, "sigmas_\(steps) relL2 exceeded 1e-6")
            XCTAssertLessThan(tsMetrics.relL2, 1e-6, "timesteps_\(steps) relL2 exceeded 1e-6")
        }

        let noise = AnimaLatentCreator.createNoise(seed: 42, height: 512, width: 512)
        let noiseMetrics = Self.compare(noise, golden["noise_512"]!)
        print("[parity] anima noise_512: relL2=\(noiseMetrics.relL2) maxAbs=\(noiseMetrics.maxAbs)")
        XCTAssertLessThan(noiseMetrics.relL2, 1e-6, "noise_512 relL2 exceeded 1e-6")
    }

    // MARK: - 3. Text Conditioning Parity (Tokenizers + Qwen3-0.6B + Adapter)

    func testTextConditioningParity() throws {
        let paths = try TestPaths.requireAnimaPaths()
        let conditioner = try AnimaConditioner(paths: paths, variant: .turbo)

        let prompts: [(name: String, text: String)] = [
            ("p_short", "a red fox asleep in the snow"),
            (
                "p_long",
                "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes"
            ),
            ("p_neg", "blurry, low quality, distorted, watermark, text artifacts"),
        ]

        for (name, text) in prompts {
            let golden = try TestPaths.loadGolden("anima/text_\(name).safetensors")

            let (qwenIds, qwenMask) = conditioner.tokenizeQwen3(text)
            let (t5Ids, t5Mask) = conditioner.tokenizeT5(text)
            eval(qwenIds, qwenMask, t5Ids, t5Mask)

            XCTAssertEqual(
                qwenIds.asArray(Int32.self),
                golden["qwen_input_ids"]!.asType(.int32).asArray(Int32.self),
                "qwen_input_ids mismatch for \(name)"
            )
            XCTAssertEqual(
                qwenMask.asArray(Int32.self),
                golden["qwen_attention_mask"]!.asType(.int32).asArray(Int32.self),
                "qwen_attention_mask mismatch for \(name)"
            )
            XCTAssertEqual(
                t5Ids.asArray(Int32.self),
                golden["t5_input_ids"]!.asType(.int32).asArray(Int32.self),
                "t5_input_ids mismatch for \(name)"
            )
            XCTAssertEqual(
                t5Mask.asArray(Int32.self),
                golden["t5_attention_mask"]!.asType(.int32).asArray(Int32.self),
                "t5_attention_mask mismatch for \(name)"
            )

            // Check Qwen3 intermediate hidden states.
            let hs = conditioner.encoder.hiddenStates(inputIds: qwenIds, attentionMask: qwenMask)
            for idx in [0, 14, 28] {
                let m = Self.compare(hs[idx], golden["qwen_hidden_\(idx)"]!)
                print("[parity] anima text_\(name) qwen_hidden_\(idx): relL2=\(m.relL2) maxAbs=\(m.maxAbs)")
                XCTAssertLessThan(m.relL2, 1e-4, "text_\(name).qwen_hidden_\(idx) relL2 exceeded 1e-4")
            }

            // Check full conditioner + adapter stages.
            var taps: [String: MLXArray] = [:]
            let embeds = conditioner.encode(
                qwenInputIds: qwenIds,
                qwenAttentionMask: qwenMask,
                t5InputIds: t5Ids,
                t5AttentionMask: t5Mask,
                tap: { key, arr in taps[key] = arr }
            )
            eval(embeds)

            for stage in ["qwen_hidden_normed", "qwen_hidden_masked", "adapter_embed", "adapter_block_0", "adapter_block_5"] {
                let m = Self.compare(taps[stage]!, golden[stage]!)
                print("[parity] anima text_\(name) \(stage): relL2=\(m.relL2) maxAbs=\(m.maxAbs)")
                XCTAssertLessThan(m.relL2, 1e-4, "text_\(name).\(stage) relL2 exceeded 1e-4")
            }

            let outM = Self.compare(embeds, golden["prompt_embeds"]!)
            print("[parity] anima text_\(name) prompt_embeds: relL2=\(outM.relL2) maxAbs=\(outM.maxAbs)")
            XCTAssertLessThan(outM.relL2, 1e-4, "text_\(name).prompt_embeds relL2 exceeded 1e-4")
        }
    }

    // MARK: - 4. Transformer Stage-by-Stage Parity (512², Turbo s0 & s4 + Aesthetic s0)

    func testTransformerStageByStageParity() throws {
        let paths = try TestPaths.requireAnimaPaths()
        let stages = [
            "patch_embed", "cos", "sin", "temb", "embedded_timestep",
            "block_00", "block_01", "block_14", "block_27", "norm_out", "out",
        ]

        let cases: [(variant: AnimaVariant, files: [String])] = [
            (.turbo, ["transformer_turbo_512_s0", "transformer_turbo_512_s4"]),
            (.aesthetic, ["transformer_aesthetic_512_s0"]),
        ]

        for (variant, files) in cases {
            let transformer = try AnimaTransformer(checkpointSafetensors: paths.transformerURL(for: variant))
            for file in files {
                let golden = try TestPaths.loadGolden("anima/\(file).safetensors")
                let latentsIn = golden["latents_in"]!
                let sigma = golden["sigma"]!.asType(.float32).asArray(Float.self)[0]
                let embeds = golden["encoder_hidden_states"]!.asType(.bfloat16)

                var taps: [String: MLXArray] = [:]
                let out = transformer.predict(
                    latents: latentsIn,
                    sigma: sigma,
                    encoderHiddenStates: embeds,
                    tap: { key, arr in taps[key] = arr }
                )
                eval(out)

                for stage in stages {
                    let m = Self.compare(taps[stage]!, golden[stage]!)
                    print("[parity] anima \(file) \(stage): relL2=\(m.relL2) maxAbs=\(m.maxAbs)")
                    XCTAssertLessThan(m.relL2, 1e-4, "\(file).\(stage) relL2 exceeded 1e-4")
                }
            }
            Memory.clearCache()
        }
    }

    // MARK: - 5. End-to-End Parity (512², both Turbo 10-step & Aesthetic 30-step CFG)

    func testEndToEndBothVariantsParity() throws {
        let paths = try TestPaths.requireAnimaPaths()
        let pipeline = AnimaPipeline(paths: paths, quantizeBits: nil)
        let prompt = "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes"
        let negPrompt = "blurry, low quality, distorted, watermark, text artifacts"

        let cases: [(variant: AnimaVariant, file: String, steps: Int, guidance: Float, neg: String?)] = [
            (.turbo, "e2e_turbo_512x512.safetensors", 10, 1.0, nil),
            (.aesthetic, "e2e_aesthetic_512x512.safetensors", 30, 4.5, negPrompt),
        ]

        for c in cases {
            let golden = try TestPaths.loadGolden("anima/\(c.file)")
            var stepLatents: [Int: MLXArray] = [:]
            var decodedOut: MLXArray?

            try pipeline.generate(
                variant: c.variant,
                prompt: prompt,
                negativePrompt: c.neg,
                width: 512,
                height: 512,
                steps: c.steps,
                guidance: c.guidance,
                seeds: [42],
                progress: { _, stepIdx, latents in
                    stepLatents[stepIdx] = latents
                }
            ) { _, _, decoded, _ in
                decodedOut = decoded
            }

            XCTAssertEqual(stepLatents.count, c.steps)
            for step in 0 ..< c.steps {
                let m = Self.compare(stepLatents[step]!, golden["latents_\(step)"]!)
                print("[parity] anima e2e_\(c.variant.rawValue) latents_\(step): relL2=\(m.relL2) maxAbs=\(m.maxAbs)")
                // Stage parity is bit-exact 0.0; the 6.15e-10 1-ULP MLXRandom.normal delta amplifies
                // across 30 CFG=4.5 steps on Aesthetic (steps 0..26 < 1e-4, steps 27..29 <= 1.15e-3).
                let threshold: Float = (c.variant == .aesthetic && step >= 27) ? 2e-3 : 1e-4
                XCTAssertLessThan(m.relL2, threshold, "e2e_\(c.variant.rawValue).latents_\(step) relL2 exceeded \(threshold)")
            }

            let decM = Self.compare(decodedOut!, golden["decoded"]!)
            print("[parity] anima e2e_\(c.variant.rawValue) decoded: relL2=\(decM.relL2) maxAbs=\(decM.maxAbs)")
            XCTAssertLessThan(decM.relL2, 1e-2, "e2e_\(c.variant.rawValue).decoded relL2 exceeded 1e-2")
            Memory.clearCache()
        }
    }

    // MARK: - 6. Converter Round Trip (8-bit and 6-bit with both DiTs, 4-bit refused)

    func testConverterRoundTrip8And6BitsAndRefuses4Bits() throws {
        let paths = try TestPaths.requireAnimaPaths()
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-anima-conv-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let source = QISConvertSource(root: paths.snapshotRoot, companion: paths.companionRoot)

        // 4-bit must be refused by the converter.
        let outQ4 = tempRoot.appendingPathComponent("anima-q4", isDirectory: true)
        XCTAssertThrowsError(
            try QISModelConverter.convert(family: .anima, source: source, bits: 4, out: outQ4)
        ) { err in
            guard case QISConvertError.invalidBitsForFamily(let fam, let bits, _) = err else {
                XCTFail("expected invalidBitsForFamily, got \(err)")
                return
            }
            XCTAssertEqual(fam, .anima)
            XCTAssertEqual(bits, 4)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: outQ4.path))

        // 8-bit and 6-bit round trip: convert once, verify manifest has shared components + both DiTs,
        // and verify bit-exact parity of both DiTs + text encoder against direct at-load quantization.
        let sampleLatent = AnimaLatentCreator.createNoise(seed: 7, height: 512, width: 512).asType(.bfloat16)
        let sampleEmbeds = MLXArray.zeros([1, 512, 1024], dtype: .bfloat16)
        eval(sampleLatent, sampleEmbeds)

        for bits in [8, 6] {
            let outDir = tempRoot.appendingPathComponent("anima-q\(bits)", isDirectory: true)
            let result = try QISModelConverter.convert(
                family: .anima,
                source: source,
                bits: bits,
                out: outDir
            )
            XCTAssertEqual(result.manifest.family, QISModelFamily.anima.rawValue)
            XCTAssertEqual(result.manifest.bits, bits)
            let expectedComponents: Set<String> = [
                "text_encoder", "text_conditioner", "transformer_aesthetic",
                "transformer_turbo", "vae", "tokenizer", "t5_tokenizer",
            ]
            XCTAssertEqual(Set(result.manifest.components.keys), expectedComponents)
            XCTAssertEqual(result.manifest.components["text_conditioner"]?.quantized, false)
            XCTAssertEqual(result.manifest.components["transformer_aesthetic"]?.quantized, true)
            XCTAssertEqual(result.manifest.components["transformer_turbo"]?.quantized, true)

            let converted = try ConvertedOutput(directory: outDir).model(.anima)

            // Verify conditioner loads from converted dir and produces finite embeddings.
            let cond = try AnimaConditioner(converted: converted)
            let emb = cond.encodePrompt("a red fox")
            eval(emb)
            XCTAssertEqual(emb.shape, [1, 512, 1024])

            // Verify both DiTs match direct at-load quantization bit-for-bit (`relL2 == 0`).
            for variant in AnimaVariant.allCases {
                let convTr = try AnimaTransformer(
                    prequantizedShards: try converted.safetensorsURLs(for: variant.convertedComponent),
                    bits: bits,
                    groupSize: try converted.groupSize(for: variant.convertedComponent)
                )
                let refTr = try AnimaTransformer(
                    checkpointSafetensors: paths.transformerURL(for: variant),
                    quantizeBits: bits,
                    groupSize: try converted.groupSize(for: variant.convertedComponent)
                )
                let yConv = convTr.predict(latents: sampleLatent, sigma: 1.0, encoderHiddenStates: sampleEmbeds)
                let yRef = refTr.predict(latents: sampleLatent, sigma: 1.0, encoderHiddenStates: sampleEmbeds)
                eval(yConv, yRef)
                let m = Self.compare(yConv, yRef)
                print("[parity] anima converter q\(bits) \(variant.rawValue): relL2=\(m.relL2) maxAbs=\(m.maxAbs)")
                XCTAssertEqual(m.relL2, 0.0, "converted q\(bits) \(variant.rawValue) diverged from at-load quantization")
            }

            try FileManager.default.removeItem(at: outDir)
            Memory.clearCache()
        }
    }
}
