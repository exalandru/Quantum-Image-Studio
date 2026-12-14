import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Parity tests for MiniMax-H3-Image against diffusers (torch 2.15, bf16 on CPU/MPS) goldens
/// in `$QUANTUM_DEV_DATA/QIS/goldens/h3image/`.
///
/// Heavy tests release their models and call `Memory.clearCache()` before returning so the
/// 48 GB conditioner and 35 GB q8 DiT never coexist on the 96 GB M3 Ultra.
final class H3ImageParityTests: XCTestCase {
    private static let prompt =
        "A 2D vector illustration in an 80s synthwave style: the rear view of a convertible driving on an empty "
        + "coastal highway at night, a huge neon sun striped with horizontal bands sinking behind the sea, palm tree "
        + "silhouettes on both sides of the road, a purple and magenta sky full of small stars, and the words "
        + "\"NIGHT DRIVE\" in chrome lettering above the sun."

    private static var cachedBF16Block01: MLXArray?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override func tearDown() {
        Memory.clearCache()
        super.tearDown()
    }

    override class func tearDown() {
        cachedBF16Block01 = nil
        Memory.clearCache()
        super.tearDown()
    }

    // MARK: - 1. Tokenizer + Layout + Timesteps

    func test01TokenizerLayoutAndTimesteps() throws {
        let paths = try TestPaths.requireH3ImagePaths()
        let textGolden = try TestPaths.loadGolden("h3image/h3image_text.safetensors")
        let unitGolden = try TestPaths.loadGolden("h3image/h3image_unit.safetensors")

        // Tokenizer exact parity
        let tokenizer = try H3ImageConditioner.loadTokenizer(from: paths.tokenizerDirectory)
        let gotIds = H3ImageConditioner.tokenize(Self.prompt, with: tokenizer)
        let refIdsArr = textGolden["token_ids"]!.asType(.int32).reshaped(-1)
        eval(refIdsArr)
        let refIds = refIdsArr.asArray(Int32.self)
        XCTAssertEqual(gotIds.count, refIds.count, "token_ids length mismatch")
        XCTAssertEqual(gotIds, refIds, "token_ids exact match failed")
        print("[H3Image T1] token_ids: exact match (\(gotIds.count) tokens)")

        // Layout builder exact integer parity
        let layout = H3ImageLayout.buildText2Image(
            numTextTokens: gotIds.count,
            height: 1024,
            width: 1024,
            minGenerationArea: 1024
        )
        XCTAssertEqual(layout.canvasHeight, 1024)
        XCTAssertEqual(layout.canvasWidth, 1024)
        XCTAssertEqual(layout.latentHeight, 64)
        XCTAssertEqual(layout.latentWidth, 64)

        let intChecks: [(String, MLXArray, MLXArray)] = [
            ("in.position_ids", layout.positionIds.asType(.int32), unitGolden["in.position_ids"]!.asType(.int32)),
            ("in.token_tags", layout.tokenTags, unitGolden["in.token_tags"]!.asType(.int32)),
            ("in.image_indices", layout.imageIndices, unitGolden["in.image_indices"]!.asType(.int32)),
            ("in.text_indices", layout.textIndices, unitGolden["in.text_indices"]!.asType(.int32)),
            ("in.timestep_indices", layout.timestepIndices, unitGolden["in.timestep_indices"]!.asType(.int32)),
        ]
        for (name, got, ref) in intChecks {
            XCTAssertEqual(got.shape, ref.shape, "\(name) shape mismatch")
            let r = relL2(got, ref)
            let m = maxAbs(got, ref)
            print("[H3Image T1] \(name): relL2=\(r) maxAbs=\(m)")
            XCTAssertEqual(m, 0, "\(name) must match exactly")
        }

        // Sigmas / timesteps exact match
        let scheduler = H3ImageScheduler()
        XCTAssertEqual(scheduler.numSteps, 6)
        for i in 0 ..< scheduler.numSteps {
            let gotT = MLXArray([scheduler.timesteps[i]])
            let refT = unitGolden["step\(i).timestep"]!
            let r = relL2(gotT, refT)
            let m = maxAbs(gotT, refT)
            print("[H3Image T1] step\(i).timestep: relL2=\(r) maxAbs=\(m)")
            XCTAssertLessThan(m, 1e-6, "step\(i).timestep mismatch")
        }
    }

    // MARK: - 2. Conditioner (bf16, 51 layers)

    func test02ConditionerBF16Parity() throws {
        let paths = try TestPaths.requireH3TextEncoderShards()
        let textGolden = try TestPaths.loadGolden("h3image/h3image_text.safetensors")
        let refEmbeds = textGolden["prompt_embeds"]!

        let gotEmbeds: MLXArray
        do {
            let conditioner = try H3ImageConditioner(
                tokenizerDirectory: paths.tokenizerDirectory,
                textEncoderDirectory: paths.textEncoderDirectory
            )
            gotEmbeds = conditioner.encodePrompt(Self.prompt)
            eval(gotEmbeds)
        }
        Memory.clearCache()

        XCTAssertEqual(gotEmbeds.shape, refEmbeds.shape)
        let r = relL2(gotEmbeds, refEmbeds)
        let m = maxAbs(gotEmbeds, refEmbeds)
        print("[H3Image T2] prompt_embeds (bf16, 51 layers): relL2=\(r) maxAbs=\(m)")
        XCTAssertLessThan(r, 2e-2, "prompt_embeds relL2 exceeded 2e-2")
    }

    /// The input latent rows of every step, `step{0..5}.hidden_states` (`step0` = the initial noise).
    private static func stepHiddenStates(unitGolden: [String: MLXArray]) -> [MLXArray] {
        (0 ..< H3ImageScheduler().numSteps).map { unitGolden["step\($0).hidden_states"]! }
    }

    // MARK: - 3. DiT bf16 partial (refiner + blocks 0..1)

    func test03DiTBF16PartialParity() throws {
        let paths = try TestPaths.requireH3ImagePaths()
        let unitGolden = try TestPaths.loadGolden("h3image/h3image_unit.safetensors")
        let stepInputs = Self.stepHiddenStates(unitGolden: unitGolden)

        let captures: H3ImageTransformerCaptures
        do {
            let dit = try H3ImageTransformer(
                directory: paths.transformerDirectory,
                quantize8Bit: false,
                blockRange: 0 ..< 2
            )
            captures = dit.forwardWithCaptures(
                hiddenStates: stepInputs[0],
                encoderHiddenStates: unitGolden["in.encoder_hidden_states"]!,
                timestep: unitGolden["step0.timestep"]!,
                timestepIndices: unitGolden["in.timestep_indices"]!,
                tokenTags: unitGolden["in.token_tags"]!,
                positionIds: unitGolden["in.position_ids"]!.asType(.float32),
                imageIndices: unitGolden["in.image_indices"]!,
                textIndices: unitGolden["in.text_indices"]!,
                pddStepIndex: 0,
                captureBlocks: [0, 1],
                runOutputHead: false
            )
            eval(captures.tokenRefiner!, captures.blocks[0]!, captures.blocks[1]!)
        }
        Memory.clearCache()

        Self.cachedBF16Block01 = captures.blocks[1]!.asType(.float32)
        eval(Self.cachedBF16Block01!)

        let checks: [(String, MLXArray, MLXArray)] = [
            ("step0.token_refiner", captures.tokenRefiner!, unitGolden["step0.token_refiner"]!),
            ("step0.block_00", captures.blocks[0]!, unitGolden["step0.block_00"]!),
            ("step0.block_01", captures.blocks[1]!, unitGolden["step0.block_01"]!),
        ]
        for (name, got, ref) in checks {
            let r = relL2(got, ref)
            let m = maxAbs(got, ref)
            print("[H3Image T3] bf16-partial \(name): relL2=\(r) maxAbs=\(m)")
            XCTAssertLessThan(r, 1e-2, "\(name) relL2 exceeded 1e-2")
        }

        // Block 1 in isolation, fed the golden block_00 output. The residual stream carries channels of
        // |x| ~ 1e3 that dominate relL2 of the stream itself, so compare what the block ADDS to it: the
        // cross-framework floor of that delta is far below the stream's, and a wrong block shows.
        let blockIn = unitGolden["step0.block_00"]!.asType(.bfloat16)
        let isolated: MLXArray
        do {
            let block1 = try H3ImageTransformer(
                directory: paths.transformerDirectory,
                quantize8Bit: false,
                blockRange: 1 ..< 2
            )
            let caps = block1.forwardWithCaptures(
                hiddenStates: stepInputs[0],
                encoderHiddenStates: unitGolden["in.encoder_hidden_states"]!,
                timestep: unitGolden["step0.timestep"]!,
                timestepIndices: unitGolden["in.timestep_indices"]!,
                tokenTags: unitGolden["in.token_tags"]!,
                positionIds: unitGolden["in.position_ids"]!.asType(.float32),
                imageIndices: unitGolden["in.image_indices"]!,
                textIndices: unitGolden["in.text_indices"]!,
                pddStepIndex: 0,
                captureBlocks: [1],
                runOutputHead: false,
                blockInput: blockIn
            )
            isolated = caps.blocks[1]!.asType(.float32)
            eval(isolated)
        }
        Memory.clearCache()
        let inF32 = blockIn.asType(.float32)
        let deltaR = relL2(isolated - inF32, unitGolden["step0.block_01"]! - inF32)
        print("[H3Image T3] bf16 block_01 isolated, residual delta: relL2=\(deltaR)")
        XCTAssertLessThan(deltaR, 2e-2, "block_01 residual delta relL2 exceeded 2e-2")
    }

    // MARK: - 4. DiT q8 full + quantization error isolation + 7. E2E q8 + 8. Weight accounting

    func test04DiTQ8ParityAndE2E() throws {
        let paths = try TestPaths.requireH3ImagePaths()
        let unitGolden = try TestPaths.loadGolden("h3image/h3image_unit.safetensors")
        let textGolden = try TestPaths.loadGolden("h3image/h3image_text.safetensors")
        let vaeGolden = try TestPaths.loadGolden("h3image/h3image_vae.safetensors")
        let stepInputs = Self.stepHiddenStates(unitGolden: unitGolden)

        // Ensure we have bf16 block_01 for quantization-error isolation before loading q8 DiT.
        if Self.cachedBF16Block01 == nil {
            do {
                let ditPartial = try H3ImageTransformer(
                    directory: paths.transformerDirectory,
                    quantize8Bit: false,
                    blockRange: 0 ..< 2
                )
                let partialCaps = ditPartial.forwardWithCaptures(
                    hiddenStates: stepInputs[0],
                    encoderHiddenStates: unitGolden["in.encoder_hidden_states"]!,
                    timestep: unitGolden["step0.timestep"]!,
                    timestepIndices: unitGolden["in.timestep_indices"]!,
                    tokenTags: unitGolden["in.token_tags"]!,
                    positionIds: unitGolden["in.position_ids"]!.asType(.float32),
                    imageIndices: unitGolden["in.image_indices"]!,
                    textIndices: unitGolden["in.text_indices"]!,
                    pddStepIndex: 0,
                    captureBlocks: [1],
                    runOutputHead: false
                )
                let b1 = partialCaps.blocks[1]!.asType(.float32)
                eval(b1)
                Self.cachedBF16Block01 = b1
            }
            Memory.clearCache()
        }

        let inEnc = unitGolden["in.encoder_hidden_states"]!
        let inTimestepIdx = unitGolden["in.timestep_indices"]!
        let inTags = unitGolden["in.token_tags"]!
        let inPos = unitGolden["in.position_ids"]!.asType(.float32)
        let inImgIdx = unitGolden["in.image_indices"]!
        let inTxtIdx = unitGolden["in.text_indices"]!

        var e2eFinalLatents: MLXArray
        do {
            let dit = try H3ImageTransformer(directory: paths.transformerDirectory, quantize8Bit: true)

            // Test 8 (DiT part): every key of transformer_diffusers consumed
            print("[H3Image T8] transformer_diffusers keys consumed: \(dit.consumedKeyCount) / \(dit.totalCheckpointKeyCount)")
            XCTAssertEqual(dit.consumedKeyCount, dit.totalCheckpointKeyCount)

            // Step 0 with captures (block_01, block_24, block_49, norm_out, out)
            let cap0 = dit.forwardWithCaptures(
                hiddenStates: stepInputs[0],
                encoderHiddenStates: inEnc,
                timestep: unitGolden["step0.timestep"]!,
                timestepIndices: inTimestepIdx,
                tokenTags: inTags,
                positionIds: inPos,
                imageIndices: inImgIdx,
                textIndices: inTxtIdx,
                pddStepIndex: 0,
                captureBlocks: [1, 24, 49],
                runOutputHead: true
            )
            eval(cap0.blocks[1]!, cap0.blocks[24]!, cap0.blocks[49]!, cap0.normOut!, cap0.output!)

            // Quantization error isolation: bf16-partial vs q8 on block_01
            if let bf16B1 = Self.cachedBF16Block01 {
                let q8vsBF16R = relL2(cap0.blocks[1]!, bf16B1)
                let q8vsBF16M = maxAbs(cap0.blocks[1]!, bf16B1)
                print("[H3Image T4] q8 vs bf16-partial block_01 (quant error): relL2=\(q8vsBF16R) maxAbs=\(q8vsBF16M)")
            }

            let step0Checks: [(String, MLXArray, MLXArray, Float)] = [
                ("step0.block_01", cap0.blocks[1]!, unitGolden["step0.block_01"]!, 5e-2),
                ("step0.block_24", cap0.blocks[24]!, unitGolden["step0.block_24"]!, 5e-2),
                // block_49 carries massive-activation channels (|x| ~ 1e7) that norm_out flattens; its
                // relL2 sits at 0.048-0.052 across two diffusers CPU runs. step0.out is the tight check.
                ("step0.block_49", cap0.blocks[49]!, unitGolden["step0.block_49"]!, 8e-2),
                ("step0.norm_out", cap0.normOut!, unitGolden["step0.norm_out"]!, 8e-2),
                ("step0.out", cap0.output!, unitGolden["step0.out"]!, 5e-2),
            ]
            for (name, got, ref, thresh) in step0Checks {
                let r = relL2(got, ref)
                let m = maxAbs(got, ref)
                print("[H3Image T4] q8 \(name): relL2=\(r) maxAbs=\(m)")
                if name == "step0.norm_out" {
                    let rImg = relL2(got[0..., inImgIdx, 0...], ref[0..., inImgIdx, 0...])
                    let rTxt = relL2(got[0..., inTxtIdx, 0...], ref[0..., inTxtIdx, 0...])
                    print("[H3Image T4] q8 step0.norm_out breakdown: img=\(rImg) txt=\(rTxt)")
                    XCTAssertLessThan(rImg, 5e-2, "q8 step0.norm_out (image rows) relL2 exceeded 5e-2")
                }
                XCTAssertLessThan(r, thresh, "q8 \(name) relL2 exceeded \(thresh)")
            }

            // Steps 1..5 fed with golden step{i}.hidden_states
            for i in 1 ..< 6 {
                let out = dit(
                    hiddenStates: stepInputs[i],
                    encoderHiddenStates: inEnc,
                    timestep: unitGolden["step\(i).timestep"]!,
                    timestepIndices: inTimestepIdx,
                    tokenTags: inTags,
                    positionIds: inPos,
                    imageIndices: inImgIdx,
                    textIndices: inTxtIdx,
                    pddStepIndex: i
                )
                eval(out)
                let ref = unitGolden["step\(i).out"]!
                let r = relL2(out, ref)
                let m = maxAbs(out, ref)
                print("[H3Image T4] q8 step\(i).out: relL2=\(r) maxAbs=\(m)")
                XCTAssertLessThan(r, 5e-2, "q8 step\(i).out relL2 exceeded 5e-2")
            }

            // Test 7 (DiT loop): E2E q8 from golden prompt_embeds + golden initial noise
            let scheduler = H3ImageScheduler()
            let promptEmbeds = textGolden["prompt_embeds"]!
            let layout = H3ImageLayout.buildText2Image(
                numTextTokens: promptEmbeds.dim(1),
                height: 1024,
                width: 1024,
                minGenerationArea: 1024
            )
            var latents = stepInputs[0]
            for i in 0 ..< scheduler.numSteps {
                let ts = MLXArray([scheduler.timesteps[i]])
                let v = dit(
                    hiddenStates: latents,
                    encoderHiddenStates: promptEmbeds,
                    timestep: ts,
                    timestepIndices: layout.timestepIndices,
                    tokenTags: layout.tokenTags,
                    positionIds: layout.positionIds,
                    imageIndices: layout.imageIndices,
                    textIndices: layout.textIndices,
                    pddStepIndex: i
                )
                latents = scheduler.step(modelOutput: v, stepIndex: i, sample: latents)
                eval(latents)
            }
            e2eFinalLatents = latents
        }
        Memory.clearCache()

        // Decode E2E q8 latents with VAE and compare vs golden image_u8
        let vae = try H3ImageVAE(safetensors: paths.vaeURL)
        let unpacked = H3ImageLayout.unpatchifyLatents(e2eFinalLatents, latentHeight: 64, latentWidth: 64)
        let denorm = vae.denormalizeLatents(unpacked)
        let decoded = vae.decode(denorm)
        let imageU8 = h3ImageDecodedToUInt8(decoded)
        eval(decoded, imageU8)

        let refImageU8 = vaeGolden["image_u8"]!
        let rImg = relL2(imageU8.asType(.float32), refImageU8.asType(.float32))
        let mImg = maxAbs(imageU8.asType(.float32), refImageU8.asType(.float32))
        print("[H3Image T7] e2e q8 image_u8: relL2=\(rImg) maxAbs=\(mImg)")
        // Cross-framework floor (diffusers bf16 on CPU vs MLX q8): 0.095 and 0.149 against two diffusers
        // runs of the same seed, visually the same image. Catches a broken pipeline, not drift.
        XCTAssertLessThan(rImg, 0.25, "e2e q8 image_u8 relL2 exceeded 0.25")

        let outURL = TestSupport.repoRoot.appendingPathComponent("build/test-output/s6-h3image.png")
        try writeH3ImageUInt8PNG(imageU8, to: outURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outURL.path))
    }

    // MARK: - 5. Scheduler parity + unpack -> VAE latents

    func test05SchedulerAndUnpackParity() throws {
        let unitGolden = try TestPaths.loadGolden("h3image/h3image_unit.safetensors")
        let vaeGolden = try TestPaths.loadGolden("h3image/h3image_vae.safetensors")
        let scheduler = H3ImageScheduler()
        let vaeConfig = H3ImageVAEConfig.default
        let stepInputs = Self.stepHiddenStates(unitGolden: unitGolden)

        for i in 0 ..< scheduler.numSteps {
            let sample = stepInputs[i]
            let vel = unitGolden["step\(i).out"]!
            let next = scheduler.step(modelOutput: vel, stepIndex: i, sample: sample)
            eval(next)

            if i < scheduler.numSteps - 1 {
                let refNext = stepInputs[i + 1]
                let r = relL2(next, refNext)
                let m = maxAbs(next, refNext)
                print("[H3Image T5] step \(i)->\(i + 1): relL2=\(r) maxAbs=\(m)")
                XCTAssertLessThan(r, 1e-4, "scheduler step \(i) relL2 exceeded 1e-4")
            } else {
                let unpacked = H3ImageLayout.unpatchifyLatents(next, latentHeight: 64, latentWidth: 64)
                let mean = MLXArray(vaeConfig.latentsMean).reshaped(1, 24, 1, 1)
                let std = MLXArray(vaeConfig.latentsStd).reshaped(1, 24, 1, 1)
                let denorm = unpacked * std + mean
                let refLatents = vaeGolden["latents"]!
                let r = relL2(denorm, refLatents)
                let m = maxAbs(denorm, refLatents)
                print("[H3Image T5] final unpack+denorm vs vae.latents: relL2=\(r) maxAbs=\(m)")
                XCTAssertLessThan(r, 1e-4, "final unpacked latents relL2 exceeded 1e-4")
            }
        }
    }

    // MARK: - 6. VAE decode parity

    func test06VAEDecodeParity() throws {
        let paths = try TestPaths.requireH3ImagePaths()
        let vaeGolden = try TestPaths.loadGolden("h3image/h3image_vae.safetensors")
        let vae = try H3ImageVAE(safetensors: paths.vaeURL)

        let decoded = vae.decode(vaeGolden["latents"]!)
        let imageU8 = h3ImageDecodedToUInt8(decoded)
        eval(decoded, imageU8)

        let rDec = relL2(decoded, vaeGolden["decoded"]!)
        let mDec = maxAbs(decoded, vaeGolden["decoded"]!)
        print("[H3Image T6] VAE decoded: relL2=\(rDec) maxAbs=\(mDec)")
        XCTAssertLessThan(rDec, 1e-2, "VAE decoded relL2 exceeded 1e-2")

        let rU8 = relL2(imageU8.asType(.float32), vaeGolden["image_u8"]!.asType(.float32))
        let mU8 = maxAbs(imageU8.asType(.float32), vaeGolden["image_u8"]!.asType(.float32))
        print("[H3Image T6] VAE image_u8: relL2=\(rU8) maxAbs=\(mU8)")
    }

    // MARK: - 8. Weight keys accounting (VAE + Text Encoder; DiT verified in T4)

    func test08WeightKeysAccounting() throws {
        let paths = try TestPaths.requireH3ImagePaths()

        // VAE: 511 / 511 keys consumed (decoder + encoder + quant_conv + post_quant_conv)
        let vae = try H3ImageVAE(safetensors: paths.vaeURL)
        print("[H3Image T8] vae_diffusers keys consumed: \(vae.consumedKeyCount) / 511")
        XCTAssertEqual(vae.consumedKeyCount, 511)

        // Conditioner: audit all 1058 keys in model.safetensors.index.json
        let accounting = try Qwen3TextEncoder.accountCheckpointKeys(
            directory: paths.textEncoderDirectory,
            config: .h3Image
        )
        print("[H3Image T8] conditioner keys: \(accounting.consumedKeys) consumed / \(accounting.totalKeys) total, unexpected=\(accounting.unexpectedKeys.count)")
        for (prefix, count) in accounting.skippedByPrefix {
            print("[H3Image T8]   skipped prefix '\(prefix)': \(count) keys")
        }
        XCTAssertEqual(accounting.unexpectedKeys, [], "Unexpected conditioner keys: \(accounting.unexpectedKeys)")
        XCTAssertEqual(accounting.consumedKeys, 1 + 51 * 11, "Expected embed_tokens + 51 * 11 layer keys")
    }
}
