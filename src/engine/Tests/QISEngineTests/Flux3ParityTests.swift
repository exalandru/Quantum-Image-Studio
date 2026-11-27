import Foundation
import MLX
import XCTest
@testable import QISEngine

final class Flux3ParityTests: XCTestCase {
    private static let shortPrompt = "a red fox asleep in the snow"
    private static let longPrompt =
        "Minimalist graphic illustration featuring a black silhouette of a person <silhouette_1> "
        + "centered against a solid, vibrant chartreuse background <background_1>. The figure is "
        + "captured in a dynamic, mid-stride running pose, facing toward the left side of the frame. "
        + "[{\"id\": \"background_1\", \"bbox\": [0, 0, 1000, 1000], "
        + "\"desc\": \"A flat field of neon yellow-green with a subtle paper texture and fine, organic grain.\"}, "
        + "{\"id\": \"silhouette_1\", \"bbox\": [150, 150, 850, 850], "
        + "\"desc\": \"A black silhouette of a person in motion, made of dense stippled ink.\"}]"

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override func tearDown() {
        super.tearDown()
        Memory.clearCache()
    }

    private func compare(_ a: MLXArray, _ b: MLXArray) -> (relL2: Float, maxAbs: Float) {
        (QISEngine.relL2(a, b), QISEngine.maxAbs(a, b))
    }

    // MARK: - 1. Weight key accounting (all 3 components)

    func testWeightKeyAccounting() throws {
        let paths = try TestPaths.requireFlux3Paths()

        let teAccounting = try Qwen3TextEncoder.accountCheckpointKeys(
            directory: paths.textEncoderDirectory,
            config: .flux3
        )
        XCTAssertTrue(
            teAccounting.unexpectedKeys.isEmpty,
            "Unexpected FLUX 3 text_encoder keys: \(teAccounting.unexpectedKeys.prefix(10))"
        )
        XCTAssertEqual(teAccounting.consumedKeys, 1 + 32 * 11, "Expected embed_tokens + 32*11 decoder keys")
        let skippedSummary = teAccounting.skippedByPrefix.map { "\($0.prefix)=\($0.count)" }.joined(separator: ", ")
        print("[parity] flux3 text_encoder keys: \(teAccounting.consumedKeys)/\(teAccounting.totalKeys) consumed, skipped: [\(skippedSummary)]")

        let tr = try Flux3Transformer(directory: paths.transformerDirectory, quantize8Bit: false)
        XCTAssertEqual(tr.consumedKeyCount, tr.totalCheckpointKeyCount)
        XCTAssertGreaterThan(tr.consumedKeyCount, 0)
        print("[parity] flux3 transformer keys (bf16): \(tr.consumedKeyCount)/\(tr.totalCheckpointKeyCount) consumed")

        let vae = try Flux2VAE(safetensors: paths.vaeURL)
        XCTAssertEqual(vae.bnRunningMean.shape, [128])
        print("[parity] flux3 vae keys: all consumed (except explicitly skipped bn.num_batches_tracked)")
    }

    // MARK: - 2. Scheduler & Noise

    func testSchedulerAndNoiseParity() throws {
        let golden = try TestPaths.loadGolden("flux3/e2e_512x512.safetensors")

        let scheduler = Flux3FlowMapScheduler(numInferenceSteps: Flux3Constants.defaultSteps)
        let refTimesteps = golden["timesteps"]!
        let tsStats = compare(scheduler.timesteps, refTimesteps)
        print("[parity] flux3 timesteps: relL2=\(tsStats.relL2) maxAbs=\(tsStats.maxAbs)")
        XCTAssertLessThan(tsStats.relL2, 1e-6)

        let noise = try Flux3LatentCreator.createNoise(seed: 42, height: 512, width: 512)
        let refNoise = golden["noise"]!
        let noiseStats = compare(noise, refNoise)
        print("[parity] flux3 noise: relL2=\(noiseStats.relL2) maxAbs=\(noiseStats.maxAbs)")
        XCTAssertLessThan(noiseStats.relL2, 1e-6)

        let latentIds = Flux3LatentCreator.prepareIds(h: 32, w: 32)
        let refIds = golden["latent_ids"]!
        let idsStats = compare(latentIds, refIds)
        print("[parity] flux3 latent_ids: relL2=\(idsStats.relL2) maxAbs=\(idsStats.maxAbs)")
        XCTAssertEqual(idsStats.maxAbs, 0)
    }

    // MARK: - 3. Text Conditioner

    func testConditionerParity() throws {
        let paths = try TestPaths.requireFlux3Paths()
        let cases: [(name: String, prompt: String)] = [
            ("p_short", Self.shortPrompt),
            ("p_long", Self.longPrompt),
        ]

        let conditioner = try Flux3Conditioner(textEncoderDirectory: paths.textEncoderDirectory)

        for entry in cases {
            let golden = try TestPaths.loadGolden("flux3/text_\(entry.name).safetensors")

            let (inputIds, attentionMask) = conditioner.tokenize(entry.prompt)
            let positionIds = Flux3Conditioner.positions(attentionMask: attentionMask)
            let refInputIds = golden["input_ids"]!.asType(.int32)
            let refMask = golden["attention_mask"]!.asType(.int32)
            let refPos = golden["position_ids"]!.asType(.int32)

            eval(inputIds, attentionMask, positionIds, refInputIds, refMask, refPos)
            XCTAssertEqual(inputIds.shape, refInputIds.shape, "\(entry.name) input_ids shape mismatch")
            XCTAssertEqual(inputIds.asArray(Int32.self), refInputIds.asArray(Int32.self), "\(entry.name) input_ids mismatch")
            XCTAssertEqual(attentionMask.asArray(Int32.self), refMask.asArray(Int32.self), "\(entry.name) attention_mask mismatch")
            XCTAssertEqual(positionIds.asArray(Int32.self), refPos.asArray(Int32.self), "\(entry.name) position_ids mismatch")

            let hs = conditioner.encoder.hiddenStates(
                inputIds: inputIds,
                attentionMask: attentionMask,
                positionIds: positionIds
            )
            for idx in [0, 4, 8, 12, 16, 20, 24, 28, 32] {
                let stats = compare(hs[idx], golden["hidden_\(idx)"]!)
                print("[parity] flux3 text_\(entry.name) hidden_\(idx): relL2=\(stats.relL2) maxAbs=\(stats.maxAbs)")
                XCTAssertLessThan(stats.relL2, 1e-4, "text_\(entry.name).hidden_\(idx)")
            }

            let encoded = conditioner.encode(inputIds: inputIds, attentionMask: attentionMask)
            let embStats = compare(encoded.textTokens, golden["embeds"]!)
            let tidStats = compare(encoded.textIds, golden["text_ids"]!)
            print("[parity] flux3 text_\(entry.name) embeds: relL2=\(embStats.relL2) maxAbs=\(embStats.maxAbs)")
            print("[parity] flux3 text_\(entry.name) text_ids: relL2=\(tidStats.relL2) maxAbs=\(tidStats.maxAbs)")
            XCTAssertLessThan(embStats.relL2, 1e-4, "text_\(entry.name).embeds")
            XCTAssertEqual(tidStats.maxAbs, 0, "text_\(entry.name).text_ids")
        }
    }

    // MARK: - 4. Transformer Stage-by-Stage (512², steps 0 and 8)

    func testTransformerStageByStageParity() throws {
        let paths = try TestPaths.requireFlux3Paths()
        let transformer = try Flux3Transformer(directory: paths.transformerDirectory, quantize8Bit: false)

        for step in [0, 8] {
            let name = "transformer_512_s\(step)"
            let golden = try TestPaths.loadGolden("flux3/\(name).safetensors")

            let trace = transformer.forwardWithTrace(
                hiddenStates: golden["latents"]!,
                imgIds: golden["latent_ids"]!,
                encoderHiddenStates: golden["text_tokens"]!.asType(.bfloat16),
                txtIds: golden["text_ids"]!,
                timestep: golden["timestep"]!,
                targetTimestep: golden["target_timestep"]!,
                recordEarlyBlocks: [0, 4],
                recordSingleBlocks: [0, 1, 14, 27]
            )

            let checks: [(String, MLXArray)] = [
                ("vec_image", trace.vecImage),
                ("vec_context", trace.vecContext),
                ("early_image_shift", trace.earlyImageMod.shift),
                ("early_image_scale", trace.earlyImageMod.scale),
                ("early_image_gate", trace.earlyImageMod.gate),
                ("early_txt_shift", trace.earlyTxtMod.shift),
                ("early_txt_scale", trace.earlyTxtMod.scale),
                ("early_txt_gate", trace.earlyTxtMod.gate),
                ("single_image_shift", trace.singleImageMod.shift),
                ("single_image_scale", trace.singleImageMod.scale),
                ("single_image_gate", trace.singleImageMod.gate),
                ("single_txt_shift", trace.singleTxtMod.shift),
                ("single_txt_scale", trace.singleTxtMod.scale),
                ("single_txt_gate", trace.singleTxtMod.gate),
                ("img_in", trace.imgIn),
                ("txt_in", trace.txtIn),
                ("img_cos", trace.imgCos),
                ("img_sin", trace.imgSin),
                ("txt_cos", trace.txtCos),
                ("txt_sin", trace.txtSin),
                ("mode_img_00", trace.modeImgBlocks[0]!),
                ("mode_txt_00", trace.modeTxtBlocks[0]!),
                ("mode_img_04", trace.modeImgBlocks[4]!),
                ("mode_txt_04", trace.modeTxtBlocks[4]!),
                ("single_cos", trace.singleCos),
                ("single_sin", trace.singleSin),
                ("single_00", trace.singleBlocks[0]!),
                ("single_01", trace.singleBlocks[1]!),
                ("single_14", trace.singleBlocks[14]!),
                ("single_27", trace.singleBlocks[27]!),
                ("norm_out", trace.normOut),
                ("out", trace.out),
            ]

            for (label, actual) in checks {
                let stats = compare(actual, golden[label]!)
                print("[parity] flux3 \(name) \(label): relL2=\(stats.relL2) maxAbs=\(stats.maxAbs)")
                XCTAssertLessThan(stats.relL2, 1e-4, "\(name).\(label) relL2 exceeded 1e-4")
            }
        }
    }

    // MARK: - 5. VAE Unit (Flux2VAE decode_tokens & encode_tokens)

    func testVAEUnitParity() throws {
        let paths = try TestPaths.requireFlux3Paths()
        let golden = try TestPaths.loadGolden("flux3/vae_unit.safetensors")

        let vae = try Flux2VAE(safetensors: paths.vaeURL)
        let decoded = try Flux3LatentCreator.decodeTokens(vae: vae, tokens: golden["tokens"]!, h: 16, w: 20)
        let decStats = compare(decoded, golden["decoded"]!)
        let decLegStats = compare(decoded, golden["decoded_legacy"]!)
        print("[parity] flux3 vae decode vs low_memory: relL2=\(decStats.relL2) maxAbs=\(decStats.maxAbs)")
        print("[parity] flux3 vae decode vs legacy(bf16): relL2=\(decLegStats.relL2) maxAbs=\(decLegStats.maxAbs)")
        XCTAssertLessThan(decStats.relL2, 1e-2)
        XCTAssertLessThan(decLegStats.relL2, 1e-4)

        let encoded = Flux3LatentCreator.encodeTokens(vae: vae, image: golden["image"]!)
        let encStats = compare(encoded, golden["encoded_tokens"]!)
        print("[parity] flux3 vae encode_tokens: relL2=\(encStats.relL2) maxAbs=\(encStats.maxAbs)")
        XCTAssertLessThan(encStats.relL2, 1e-2)
    }

    // MARK: - 6. End-to-End 512² 16 Steps (every step's latents + decode)

    func testEndToEnd512Parity() throws {
        let paths = try TestPaths.requireFlux3Paths()
        let golden = try TestPaths.loadGolden("flux3/e2e_512x512.safetensors")

        let conditioner = try Flux3Conditioner(textEncoderDirectory: paths.textEncoderDirectory)
        let encoded = conditioner.encodePrompt(Self.longPrompt)
        eval(encoded.textTokens, encoded.textIds)

        let transformer = try Flux3Transformer(directory: paths.transformerDirectory, quantize8Bit: false)
        let vae = try Flux2VAE(safetensors: paths.vaeURL)

        let (h, w) = try Flux3LatentCreator.latentShape(height: 512, width: 512)
        let latentIds = Flux3LatentCreator.prepareIds(h: h, w: w)
        var latents = try Flux3LatentCreator.createNoise(seed: 42, height: 512, width: 512)
        let scheduler = Flux3FlowMapScheduler(numInferenceSteps: Flux3Constants.defaultSteps)

        for step in 0 ..< Flux3Constants.defaultSteps {
            let velocity = transformer(
                hiddenStates: latents,
                imgIds: latentIds,
                encoderHiddenStates: encoded.textTokens,
                txtIds: encoded.textIds,
                timestep: scheduler.timesteps[step ..< (step + 1)],
                targetTimestep: scheduler.timesteps[(step + 1) ..< (step + 2)]
            )
            latents = scheduler.step(latents: latents, velocity: velocity, step: step)
            eval(latents, velocity)

            let vStats = compare(velocity, golden["v_\(step)"]!)
            let lStats = compare(latents, golden["latents_\(step)"]!)
            print("[parity] flux3 e2e step \(step): v relL2=\(vStats.relL2) maxAbs=\(vStats.maxAbs) | latents relL2=\(lStats.relL2) maxAbs=\(lStats.maxAbs)")
            XCTAssertLessThan(vStats.relL2, 1e-4, "e2e v_\(step)")
            XCTAssertLessThan(lStats.relL2, 1e-4, "e2e latents_\(step)")
        }

        let decoded = try Flux3LatentCreator.decodeTokens(vae: vae, tokens: latents, h: h, w: w)
        eval(decoded)
        let decStats = compare(decoded, golden["decoded"]!)
        print("[parity] flux3 e2e decoded: relL2=\(decStats.relL2) maxAbs=\(decStats.maxAbs)")
        XCTAssertLessThan(decStats.relL2, 1e-2)
    }
}
