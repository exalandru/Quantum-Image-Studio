import Foundation
import MLX
import XCTest
@testable import QISEngine

final class Qwen21ParityTests: XCTestCase {
    private static let pShort = "a red fox asleep in the snow"
    private static let pLong =
        "2D vector illustration, 80s synthwave \"night drive\" poster, rear view of a convertible on an empty coastal highway, neon sun, palm silhouettes"
    private static let pNeg = "blurry, low quality, distorted, watermark, text artifacts"

    private static var cachedConditioner: Qwen21Conditioner?
    private static var cachedTransformer: Qwen21Transformer?
    private static var cachedVAE: QwenImage21VAE?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override class func tearDown() {
        cachedConditioner = nil
        cachedTransformer = nil
        cachedVAE = nil
        Memory.clearCache()
        super.tearDown()
    }

    private func loadConditioner() throws -> Qwen21Conditioner {
        if let cached = Self.cachedConditioner { return cached }
        let paths = try TestPaths.requireQwen21Paths()
        let cond = try Qwen21Conditioner(
            processorDirectory: paths.processorDirectory,
            textEncoderDirectory: paths.textEncoderDirectory
        )
        Self.cachedConditioner = cond
        return cond
    }

    private func loadTransformer() throws -> Qwen21Transformer {
        if let cached = Self.cachedTransformer { return cached }
        let paths = try TestPaths.requireQwen21Paths()
        let tr = try Qwen21Transformer(directory: paths.transformerDirectory, quantize8Bit: false)
        Self.cachedTransformer = tr
        return tr
    }

    private func loadVAE() throws -> QwenImage21VAE {
        if let cached = Self.cachedVAE { return cached }
        let paths = try TestPaths.requireQwen21Paths()
        let vae = try QwenImage21VAE(safetensors: paths.vaeURL)
        Self.cachedVAE = vae
        return vae
    }

    // 1. All weight keys accounted for across text_encoder, transformer, and vae.
    func testWeightKeysConsumed() throws {
        let paths = try TestPaths.requireQwen21Paths()

        let teAccount = try Qwen3TextEncoder.accountCheckpointKeys(
            directory: paths.textEncoderDirectory,
            config: .qwen21
        )
        XCTAssertTrue(teAccount.unexpectedKeys.isEmpty, "unexpected Qwen21 text_encoder keys: \(teAccount.unexpectedKeys.prefix(5))")
        XCTAssertGreaterThan(teAccount.consumedKeys, 0)
        print("[parity] qwen21 text_encoder keys: consumed=\(teAccount.consumedKeys)/\(teAccount.totalKeys) skipped=\(teAccount.skippedByPrefix)")

        let tr = try loadTransformer()
        XCTAssertEqual(tr.consumedKeyCount, tr.totalCheckpointKeyCount)
        XCTAssertGreaterThan(tr.consumedKeyCount, 0)
        print("[parity] qwen21 transformer keys: \(tr.consumedKeyCount)/\(tr.totalCheckpointKeyCount)")

        let vae = try loadVAE()
        XCTAssertEqual(vae.consumedKeyCount, vae.totalCheckpointKeyCount)
        XCTAssertGreaterThan(vae.consumedKeyCount, 0)
        print("[parity] qwen21 vae keys: \(vae.consumedKeyCount)/\(vae.totalCheckpointKeyCount)")
    }

    // 2. Scheduler sigmas/timesteps and initial noise parity.
    func testSchedulerAndNoiseParity() throws {
        let golden = try TestPaths.loadGolden("qwen21/e2e_g1_512x512.safetensors")

        let expectedSigmas = try XCTUnwrap(golden["sigmas"])
        let expectedTimesteps = try XCTUnwrap(golden["timesteps"])
        let scheduler = Qwen21FlowMatchScheduler(numInferenceSteps: 8, imageSeqLen: 1024)
        let actualSigmas = scheduler.sigmasArray
        let actualTimesteps = scheduler.timestepsArray
        eval(actualSigmas, actualTimesteps)

        let sigRel = relL2(actualSigmas, expectedSigmas)
        let sigMax = maxAbs(actualSigmas, expectedSigmas)
        let tsRel = relL2(actualTimesteps, expectedTimesteps)
        let tsMax = maxAbs(actualTimesteps, expectedTimesteps)
        print(String(format: "[parity] qwen21 sigmas: relL2=%.6g maxAbs=%.6g", sigRel, sigMax))
        print(String(format: "[parity] qwen21 timesteps: relL2=%.6g maxAbs=%.6g", tsRel, tsMax))
        XCTAssertLessThan(sigRel, 1e-6)
        XCTAssertLessThan(tsRel, 1e-6)

        let expectedNoise = try XCTUnwrap(golden["noise"])
        let actualNoise = Qwen21LatentCreator.createNoise(seed: 42, height: 512, width: 512)
        eval(actualNoise)
        XCTAssertEqual(actualNoise.shape, expectedNoise.shape)
        let noiseRel = relL2(actualNoise, expectedNoise)
        let noiseMax = maxAbs(actualNoise, expectedNoise)
        print(String(format: "[parity] qwen21 noise: relL2=%.6g maxAbs=%.6g", noiseRel, noiseMax))
        XCTAssertLessThan(noiseMax, 1e-6)
    }

    // 3. Text conditioner parity on short, long, and negative prompts (token ids, hidden states, embeds).
    func testTextConditionerParity() throws {
        let conditioner = try loadConditioner()
        let cases: [(name: String, prompt: String)] = [
            ("p_short", Self.pShort),
            ("p_long", Self.pLong),
            ("p_neg", Self.pNeg),
        ]

        for (name, prompt) in cases {
            let golden = try TestPaths.loadGolden("qwen21/text_\(name).safetensors")
            let expectedIds = try XCTUnwrap(golden["input_ids"])
            let expectedMask = try XCTUnwrap(golden["attention_mask"])
            let expectedEmbeds = try XCTUnwrap(golden["prompt_embeds"])

            let (inputIds, attentionMask) = conditioner.tokenize(prompt)
            eval(inputIds, attentionMask)
            XCTAssertEqual(inputIds.shape, expectedIds.shape, "\(name) input_ids shape mismatch")
            XCTAssertEqual(
                inputIds.asType(.int32).asArray(Int32.self),
                expectedIds.asType(.int32).asArray(Int32.self),
                "\(name) token ids mismatch"
            )
            XCTAssertEqual(
                attentionMask.asType(.int32).asArray(Int32.self),
                expectedMask.asType(.int32).asArray(Int32.self),
                "\(name) attention mask mismatch"
            )

            let states = conditioner.encoder.hiddenStates(inputIds: inputIds, attentionMask: attentionMask)
            for layerIdx in [0, 1, 18, 35, 36] {
                let actual = states[layerIdx]
                eval(actual)
                let expected = try XCTUnwrap(golden["hidden_\(layerIdx)"])
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] qwen21 text %@ hidden_%d: relL2=%.6g maxAbs=%.6g", name, layerIdx, r, m))
                XCTAssertLessThan(r, 1e-4, "\(name) hidden_\(layerIdx) relL2 exceeded 1e-4")
            }

            let encoded = conditioner.encode(inputIds: inputIds, attentionMask: attentionMask)
            eval(encoded.promptEmbeds)
            XCTAssertEqual(encoded.promptEmbeds.shape, expectedEmbeds.shape)
            let embRel = relL2(encoded.promptEmbeds, expectedEmbeds)
            let embMax = maxAbs(encoded.promptEmbeds, expectedEmbeds)
            print(String(format: "[parity] qwen21 text %@ prompt_embeds: relL2=%.6g maxAbs=%.6g", name, embRel, embMax))
            XCTAssertLessThan(embRel, 1e-4, "\(name) prompt_embeds relL2 exceeded 1e-4")

            let expectedPad = try XCTUnwrap(golden["image_pad_mask"]).asType(.int32).asArray(Int32.self).map { $0 != 0 }
            XCTAssertEqual(encoded.imagePadMask, expectedPad)
        }
    }

    // 4. Transformer stage-by-stage parity at 512x512, both without KV cache and with KV cache (extract + cached).
    func testTransformerStageByStageParity() throws {
        let transformer = try loadTransformer()
        let imgShapes: [(t: Int, h: Int, w: Int)] = [(t: 1, h: 32, w: 32)]
        let keptBlocks: Set<Int> = [0, 1, 16, 31]

        func assertTrace(_ tag: String, kvCache: Qwen21KVCache?, kvMode: Qwen21KVCacheMode?) throws {
            let golden = try TestPaths.loadGolden("qwen21/\(tag).safetensors")
            let hiddenStates = try XCTUnwrap(golden["hidden_states"])
            let encoderHiddenStates = try XCTUnwrap(golden["encoder_hidden_states"])
            let timestep = try XCTUnwrap(golden["timestep"])
            let imgMaskArr = try XCTUnwrap(golden["img_mask"]).asType(.int32)
            eval(imgMaskArr)
            let imgMask = imgMaskArr.asArray(Int32.self).map { $0 != 0 }

            let trace = transformer.forwardWithTrace(
                hiddenStates: hiddenStates,
                encoderHiddenStates: encoderHiddenStates,
                timestep: timestep,
                imgShapes: imgShapes,
                imgMask: imgMask,
                kvCache: kvCache,
                kvCacheMode: kvMode,
                recordBlocks: keptBlocks
            )

            let checks: [(String, MLXArray)] = [
                ("img_in", trace.imgIn),
                ("txt_in", trace.txtIn),
                ("joint_in", trace.jointIn),
                ("cos", trace.cos),
                ("sin", trace.sin),
                ("temb", trace.temb),
                ("modulation", trace.modulation),
                ("block_00", try XCTUnwrap(trace.blocks[0])),
                ("block_01", try XCTUnwrap(trace.blocks[1])),
                ("block_16", try XCTUnwrap(trace.blocks[16])),
                ("block_31", try XCTUnwrap(trace.blocks[31])),
                ("norm_out", trace.normOut),
                ("out", trace.out),
            ]

            for (name, actual) in checks {
                eval(actual)
                let expected = try XCTUnwrap(golden[name], "missing \(name) in \(tag)")
                XCTAssertEqual(actual.shape, expected.shape, "\(tag).\(name) shape mismatch")
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] qwen21 %@ %@: relL2=%.6g maxAbs=%.6g", tag, name, r, m))
                XCTAssertLessThan(r, 1e-4, "\(tag).\(name) relL2 exceeded 1e-4")
            }
        }

        // Without KV cache
        try assertTrace("transformer_512_nocache_s0", kvCache: nil, kvMode: nil)
        try assertTrace("transformer_512_nocache_s4", kvCache: nil, kvMode: nil)

        // With KV cache: step 0 extract -> step 4 cached
        let kvCache = transformer.makeKVCache()
        try assertTrace("transformer_512_kv_extract_s0", kvCache: kvCache, kvMode: .extract)
        try assertTrace("transformer_512_kv_cached_s4", kvCache: kvCache, kvMode: .cached)
    }

    // 5. VAE encode/decode unit parity.
    func testVAEUnitParity() throws {
        let vae = try loadVAE()
        let golden = try TestPaths.loadGolden("qwen21/vae_unit.safetensors")

        let z = try XCTUnwrap(golden["z"])
        let expectedDecoded = try XCTUnwrap(golden["decoded"])
        let actualDecoded = vae.decode(z)
        eval(actualDecoded)
        XCTAssertEqual(actualDecoded.shape, expectedDecoded.shape)
        let decRel = relL2(actualDecoded, expectedDecoded)
        let decMax = maxAbs(actualDecoded, expectedDecoded)
        print(String(format: "[parity] qwen21 vae decode: relL2=%.6g maxAbs=%.6g", decRel, decMax))
        XCTAssertLessThan(decRel, 1e-4)

        let image = try XCTUnwrap(golden["image"])
        let expectedEncoded = try XCTUnwrap(golden["encoded"])
        let actualEncoded = vae.encode(image)
        eval(actualEncoded)
        XCTAssertEqual(actualEncoded.shape, expectedEncoded.shape)
        let encRel = relL2(actualEncoded, expectedEncoded)
        let encMax = maxAbs(actualEncoded, expectedEncoded)
        print(String(format: "[parity] qwen21 vae encode: relL2=%.6g maxAbs=%.6g", encRel, encMax))
        XCTAssertLessThan(encRel, 1e-2)
    }

    // 6. Full end-to-end parity at 512x512 (8 steps) for guidance 1.0 and guidance 4.0 CFG,
    // asserting every step's latents and decoded RGBA image.
    func testEndToEndParity() throws {
        let paths = try TestPaths.requireQwen21Paths()
        let conditioner = try loadConditioner()
        let transformer = try loadTransformer()
        let vae = try loadVAE()

        let pipeline = Qwen21Pipeline(
            paths: paths,
            quantize8Bit: false,
            conditioner: conditioner,
            transformer: transformer,
            vae: vae
        )

        let cases: [(tag: String, neg: String?, guidance: Float)] = [
            ("e2e_g1_512x512", nil, 1.0),
            ("e2e_g4_cfg_512x512", Self.pNeg, 4.0),
        ]

        for (tag, neg, guidance) in cases {
            let golden = try TestPaths.loadGolden("qwen21/\(tag).safetensors")
            let expectedDecoded = try XCTUnwrap(golden["decoded"])

            var stepLatents: [MLXArray] = []
            var decodedResult: MLXArray?

            try pipeline.generate(
                prompt: Self.pLong,
                negativePrompt: neg,
                width: 512,
                height: 512,
                steps: 8,
                guidance: guidance,
                seeds: [42],
                progress: { _, _, latents in
                    stepLatents.append(latents)
                },
                onImage: { _, _, decoded, _ in
                    decodedResult = decoded
                }
            )

            XCTAssertEqual(stepLatents.count, 8, "\(tag) expected 8 steps")
            for i in 0 ..< 8 {
                let expected = try XCTUnwrap(golden["latents_\(i)"])
                let actual = stepLatents[i]
                let r = relL2(actual, expected)
                let m = maxAbs(actual, expected)
                print(String(format: "[parity] qwen21 %@ latents_%d: relL2=%.6g maxAbs=%.6g", tag, i, r, m))
                XCTAssertLessThan(r, 1e-4, "\(tag) latents_\(i) relL2 exceeded 1e-4")
            }

            let decoded = try XCTUnwrap(decodedResult)
            XCTAssertEqual(decoded.shape, expectedDecoded.shape)
            let decRel = relL2(decoded, expectedDecoded)
            let decMax = maxAbs(decoded, expectedDecoded)
            print(String(format: "[parity] qwen21 %@ decoded: relL2=%.6g maxAbs=%.6g", tag, decRel, decMax))
            XCTAssertLessThan(decRel, 1e-4, "\(tag) decoded relL2 exceeded 1e-4")
        }
    }
}
