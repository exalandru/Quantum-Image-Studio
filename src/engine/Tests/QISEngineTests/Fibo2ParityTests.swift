import Foundation
import MLX
import XCTest
@testable import QISEngine

final class Fibo2ParityTests: XCTestCase {
    private static let goldensDir = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_FIBO2_GOLDENS"]
            ?? "$QUANTUM_DEV_DATA/QIS/goldens/fibo2",
        isDirectory: true
    )
    private static let devSnapshot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_FIBO2_DEV_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--briaai--Fibo-2.0-dev/snapshots/b01e5a34a0a9540c65f585c2c281535deabac16d",
        isDirectory: true
    )
    private static let turboSnapshot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_FIBO2_TURBO_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--briaai--Fibo-2.0-edit-turbo/snapshots/f14db8d1c94a314a5cb803d2fafb9db5664e1ddc",
        isDirectory: true
    )
    private static var paths: Fibo2ModelPaths {
        Fibo2ModelPaths(devRoot: devSnapshot, turboRoot: turboSnapshot)
    }

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    private func requireGoldensAndWeights() throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: Self.goldensDir.appendingPathComponent("meta.json").path) {
            throw XCTSkip("Fibo 2.0 goldens not found at \(Self.goldensDir.path)")
        }
        if !fm.fileExists(atPath: Self.devSnapshot.appendingPathComponent("transformer").path)
            || !fm.fileExists(atPath: Self.turboSnapshot.appendingPathComponent("transformer").path)
        {
            throw XCTSkip("Fibo 2.0 snapshots not found")
        }
    }

    private func loadMeta() throws -> [String: Any] {
        let data = try Data(contentsOf: Self.goldensDir.appendingPathComponent("meta.json"))
        return (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    private func loadGoldenTensors(_ url: URL) throws -> [String: MLXArray] {
        try loadArrays(url: url)
    }

    private func relativeL2Error(_ a: MLXArray, _ b: MLXArray) -> (relL2: Float, maxAbs: Float) {
        (QISEngine.relL2(a, b), QISEngine.maxAbs(a, b))
    }

    func testPromptFormatAndCaptionVerifier() {
        let raw = """
        {
          "short_description": "A red bicycle.",
          "objects": [{"description": "Bike", "location": "center", "relationship": "against wall", "texture": ""}],
          "background_setting": "White wall.",
          "lighting": {"conditions": "morning sun", "direction": "right", "shadows": ""},
          "aesthetics": {"composition": "centered", "color_scheme": "red and white", "mood_atmosphere": "calm", "aesthetic_score": "high", "preference_score": "high"},
          "context": "A travel photograph."
        }
        """
        let formatted = Fibo2PromptFormat.formatPrompt(raw)
        XCTAssertFalse(formatted.contains("aesthetic_score"))
        XCTAssertFalse(formatted.contains("preference_score"))
        XCTAssertFalse(formatted.contains("\"texture\""))
        XCTAssertFalse(formatted.contains("\"shadows\""))
        XCTAssertTrue(formatted.hasPrefix(#"{"short_description":"A red bicycle.","objects":["#))

        // Plain text stays unchanged
        let plain = "A snowy owl perched on a mossy branch."
        XCTAssertEqual(Fibo2PromptFormat.formatPrompt(plain), plain)

        // Short description + text_render keeps empty text_render list
        let shortWithEmptyText = #"{"short_description":"A storefront.","text_render":[]}"#
        XCTAssertEqual(Fibo2PromptFormat.formatPrompt(shortWithEmptyText), shortWithEmptyText)

        // Caption verifier
        let verifier = Fibo2CaptionVerifier()
        XCTAssertEqual(verifier.verifyRaw(raw), [])
        XCTAssertFalse(verifier.verifyRaw(#"{"short_description":"Missing required fields"}"#).isEmpty)
        XCTAssertFalse(verifier.verifyRaw(#"{"short_description":"A","background_setting":"B","lighting":{"conditions":"c","direction":"d"},"aesthetics":{"composition":"c","color_scheme":"s","mood_atmosphere":"m"},"context":"x","bogus":1}"#).isEmpty)

        // RewriteGuarantees for fibo2
        let validRewrite = """
        ```json
        {
          "short_description": "A red cafe sign reading \\"OPEN\\" hangs over a brick doorway in warm morning sunlight.",
          "background_setting": "A weathered brick street corner with soft shadows and cobblestone pavement.",
          "lighting": {"conditions": "warm morning sunlight", "direction": "side-lit from the right"},
          "aesthetics": {"composition": "centered", "color_scheme": "warm red and terracotta", "mood_atmosphere": "inviting"},
          "text_render": [{"text": "OPEN", "location": "top center", "size": "medium", "color": "white", "font": "bold serif"}],
          "context": "A street photograph."
        }
        ```
        """
        if case .valid(let out) = RewriteGuarantees.verify(
            target: .fibo2,
            userPrompt: #"A cafe sign saying "OPEN""#,
            rawOutput: validRewrite
        ) {
            XCTAssertTrue(out.contains(#""text":"OPEN""#))
            XCTAssertFalse(out.contains("```"))
        } else {
            XCTFail("Expected valid fibo2 rewrite")
        }

        // Missing verbatim quoted text fails
        if case .invalid(let reasons) = RewriteGuarantees.verify(
            target: .fibo2,
            userPrompt: #"A cafe sign saying "CLOSED""#,
            rawOutput: validRewrite
        ) {
            XCTAssertTrue(reasons.joined(separator: " ").contains("CLOSED"))
        } else {
            XCTFail("Expected invalid fibo2 rewrite when quoted text is missing")
        }
    }

    func testWeightKeyAccounting() throws {
        try requireGoldensAndWeights()
        let p = Self.paths

        // 1. Text encoder (Qwen3-VL-4B: 35 decoder layers + 24-layer vision tower; only layer 35 + norm skipped)
        let te = try Qwen3TextEncoder(directory: p.textEncoderDir, config: .fibo2)
        XCTAssertNotNil(te.visionModel)
        XCTAssertEqual(te.config.numHiddenLayers, 35)

        // 2. Dev & Turbo transformers (every key consumed by WeightStore.finish())
        _ = try Fibo2Transformer(directory: p.devTransformerDir)
        Memory.clearCache()
        _ = try Fibo2Transformer(directory: p.turboTransformerDir!)
        Memory.clearCache()

        // 3. VAE
        _ = try Flux2VAE(safetensors: p.vaeFile)
        Memory.clearCache()
    }

    func testTextAndEditConditioningParity() throws {
        try requireGoldensAndWeights()
        let meta = try loadMeta()
        let conditioner = try Fibo2Conditioner(paths: Self.paths)

        for name in ["json", "plain", "neg_t2i"] {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("text_\(name).safetensors"))
            let entry = meta["text_\(name)"] as! [String: Any]
            let rawPrompt = entry["raw_prompt"] as! String
            let expectedFormatted = entry["formatted_prompt"] as! String

            let formatted = Fibo2PromptFormat.formatPrompt(rawPrompt)
            XCTAssertEqual(formatted, expectedFormatted, "formatted prompt mismatch for \(name)")

            let (embeds, inputIds, hs, _) = conditioner.encodeFormatted(formattedPrompt: formatted, visionImages: nil)
            eval(embeds, inputIds)

            let expectedIds = golden["input_ids"]!.asType(.int32)
            XCTAssertEqual(inputIds.shape, expectedIds.shape, "input_ids shape mismatch for \(name)")
            let idDiff = max(abs(inputIds.asType(.int32) - expectedIds)).item(Int32.self)
            XCTAssertEqual(idDiff, 0, "input_ids mismatch for \(name)")

            for layerIdx in [0, 5, 9, 13, 20, 31, 35] {
                let err = relativeL2Error(hs[layerIdx], golden["hidden_\(layerIdx)"]!)
                XCTAssertLessThan(err.relL2, 1e-4, "text_\(name).hidden_\(layerIdx) relL2=\(err.relL2)")
            }
            let embErr = relativeL2Error(embeds, golden["embeds"]!)
            print("[parity] fibo2 text_\(name) embeds: relL2=\(embErr.relL2) maxAbs=\(embErr.maxAbs)")
            XCTAssertLessThan(embErr.relL2, 1e-4, "text_\(name).embeds relL2=\(embErr.relL2)")
        }

        // Edit multimodal conditioning (1 reference image)
        let editGolden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("edit_cond_1ref.safetensors"))
        let editMeta = meta["turbo_edit_e2e"] as! [String: Any]
        let refURL = URL(fileURLWithPath: editMeta["ref_image"] as! String)
        let rawEditPrompt = editMeta["raw_prompt"] as! String
        let expectedEditPrompt = editMeta["edit_prompt"] as! String

        let prepared = try Fibo2ReferenceImages.prepare(urls: [refURL], width: 512, height: 512)
        let editPrompt = Fibo2PromptFormat.formatEditPrompt(rawEditPrompt, numImages: prepared.visionImages.count)
        XCTAssertEqual(editPrompt, expectedEditPrompt, "edit_prompt mismatch")

        let (editEmbeds, editIds, _, visionInputs) = conditioner.encodeFormatted(
            formattedPrompt: editPrompt,
            visionImages: prepared.visionImages
        )
        eval(editEmbeds, editIds)

        let idDiff = max(abs(editIds.asType(.int32) - editGolden["input_ids"]!.asType(.int32))).item(Int32.self)
        XCTAssertEqual(idDiff, 0, "edit input_ids mismatch")

        let pvErr = relativeL2Error(visionInputs!.pixelValues, editGolden["pixel_values"]!)
        print("[parity] fibo2 edit_1ref pixel_values: relL2=\(pvErr.relL2) maxAbs=\(pvErr.maxAbs)")
        XCTAssertLessThan(pvErr.relL2, 1e-4)

        let editEmbErr = relativeL2Error(editEmbeds, editGolden["prompt_embeds"]!)
        print("[parity] fibo2 edit_1ref prompt_embeds: relL2=\(editEmbErr.relL2) maxAbs=\(editEmbErr.maxAbs)")
        XCTAssertLessThan(editEmbErr.relL2, 1e-4)

        // Context latent encoding via Flux2VAE
        let vae = try Flux2VAE(safetensors: Self.paths.vaeFile)
        let ctxLatent = Fibo2LatentCreator.encodeImage(vae: vae, image: prepared.vaeImages[0])
        eval(ctxLatent)
        let ctxErr = relativeL2Error(ctxLatent, editGolden["context_latent_0"]!)
        print("[parity] fibo2 edit_1ref context_latent_0: relL2=\(ctxErr.relL2) maxAbs=\(ctxErr.maxAbs)")
        XCTAssertLessThan(ctxErr.relL2, 1e-4)
        Memory.clearCache()
    }

    func testTransformerStageByStageParity() throws {
        try requireGoldensAndWeights()
        let stageNames = [
            "t_noisy", "t_clean", "x_embed", "image_pos_ids", "image_freqs",
            "refiner_0", "refiner_1", "gist", "gist_freqs",
            "layer_00", "layer_06", "layer_14", "layer_22", "layer_30", "layer_38", "layer_43",
            "final_out", "out",
        ]

        // 1. Dev txt2img step 0
        do {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("transformer_dev_512_s0.safetensors"))
            let tr = try Fibo2Transformer(directory: Self.paths.devTransformerDir)
            let (_, stages) = tr.forwardTraced(
                latents: golden["latents"]!,
                sigma: golden["sigma"]!,
                encoderHiddenStates: golden["encoder_hidden_states"]!.asType(.bfloat16),
                contextLatents: []
            )
            for name in stageNames {
                let actual = stages[name]!
                eval(actual)
                let err = relativeL2Error(actual, golden[name]!)
                if name == "out" {
                    print("[parity] fibo2 transformer_dev_512_s0 out: relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
                }
                XCTAssertLessThan(err.relL2, 1e-4, "transformer_dev_512_s0.\(name) relL2=\(err.relL2)")
            }
        }
        Memory.clearCache()

        // 2. Edit Turbo 1-ref step 0
        do {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("transformer_turbo_edit_512_s0.safetensors"))
            let tr = try Fibo2Transformer(directory: Self.paths.turboTransformerDir!)
            let (_, stages) = tr.forwardTraced(
                latents: golden["latents"]!,
                sigma: golden["sigma"]!,
                encoderHiddenStates: golden["encoder_hidden_states"]!.asType(.bfloat16),
                contextLatents: [golden["context_latent_0"]!.asType(.bfloat16)]
            )
            for name in stageNames {
                let actual = stages[name]!
                eval(actual)
                let err = relativeL2Error(actual, golden[name]!)
                if name == "out" {
                    print("[parity] fibo2 transformer_turbo_edit_512_s0 out: relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
                }
                XCTAssertLessThan(err.relL2, 1e-4, "transformer_turbo_edit_512_s0.\(name) relL2=\(err.relL2)")
            }
        }
        Memory.clearCache()
    }

    func testEndToEndBothVariantsParity() throws {
        try requireGoldensAndWeights()
        let meta = try loadMeta()
        let pipeline = Fibo2Pipeline(paths: Self.paths)

        // 1. Dev 512x512, 4 steps, CFG 5.0
        do {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("e2e_dev_512x512.safetensors"))
            let jsonMeta = meta["text_json"] as! [String: Any]
            let rawPrompt = jsonMeta["raw_prompt"] as! String

            let sigmas = Fibo2Scheduler.sigmas(steps: 4, width: 512, height: 512)
            let noise = Fibo2LatentCreator.createNoise(seed: 42, width: 512, height: 512)
            eval(sigmas, noise)
            XCTAssertLessThan(relativeL2Error(sigmas, golden["sigmas"]!).relL2, 1e-6)
            XCTAssertLessThan(relativeL2Error(noise, golden["noise"]!).relL2, 1e-6)

            var stepLatents: [Int: MLXArray] = [:]
            var decodedImg: MLXArray?
            try pipeline.generate(
                variant: .dev,
                prompt: rawPrompt,
                width: 512,
                height: 512,
                steps: 4,
                guidance: 5.0,
                seeds: [42],
                useStripDecode: false,
                progress: { step, _, latents in
                    stepLatents[step - 1] = latents
                },
                onImage: { _, _, decoded, _ in
                    decodedImg = decoded
                }
            )
            for t in 0 ..< 4 {
                let err = relativeL2Error(stepLatents[t]!, golden["latents_\(t)"]!)
                print("[parity] fibo2 dev e2e step \(t): relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
                XCTAssertLessThan(err.relL2, 1e-4, "dev latents_\(t) relL2=\(err.relL2)")
            }
            let decErr = relativeL2Error(decodedImg!, golden["decoded_legacy"]!)
            print("[parity] fibo2 dev e2e decoded_legacy: relL2=\(decErr.relL2) maxAbs=\(decErr.maxAbs)")
            XCTAssertLessThan(decErr.relL2, 1e-2)
        }

        // 2. Edit Turbo 512x512, 4 steps, no CFG, 1 reference image (reusing pipeline -> swaps DiT)
        do {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("e2e_turbo_edit_512x512.safetensors"))
            let editMeta = meta["turbo_edit_e2e"] as! [String: Any]
            let rawEditPrompt = editMeta["raw_prompt"] as! String
            let refURL = URL(fileURLWithPath: editMeta["ref_image"] as! String)

            var stepLatents: [Int: MLXArray] = [:]
            var decodedImg: MLXArray?
            try pipeline.generate(
                variant: .turbo,
                prompt: rawEditPrompt,
                width: 512,
                height: 512,
                steps: 4,
                guidance: 1.0,
                seeds: [42],
                references: [refURL],
                useStripDecode: false,
                progress: { step, _, latents in
                    stepLatents[step - 1] = latents
                },
                onImage: { _, _, decoded, _ in
                    decodedImg = decoded
                }
            )
            for t in 0 ..< 4 {
                let err = relativeL2Error(stepLatents[t]!, golden["latents_\(t)"]!)
                print("[parity] fibo2 turbo_edit e2e step \(t): relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
                XCTAssertLessThan(err.relL2, 1e-4, "turbo_edit latents_\(t) relL2=\(err.relL2)")
            }
            let decErr = relativeL2Error(decodedImg!, golden["decoded_legacy"]!)
            print("[parity] fibo2 turbo_edit e2e decoded_legacy: relL2=\(decErr.relL2) maxAbs=\(decErr.maxAbs)")
            XCTAssertLessThan(decErr.relL2, 1e-2)
        }
        pipeline.unloadAll()
    }

    func testConverterRoundTrip() throws {
        try requireGoldensAndWeights()
        let outDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/converted/fibo2/test-q4", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: outDir)
        }
        try? FileManager.default.removeItem(at: outDir)

        let result = try QISModelConverter.convert(
            family: .fibo2,
            source: QISConvertSource(root: Self.devSnapshot, companion: Self.turboSnapshot),
            bits: 4,
            out: outDir
        )
        print(String(format: "[convert] fibo2 q4: %.2f GB in %.2fs", Double(result.bytes) / 1e9, result.seconds))

        let output = try ConvertedOutput(directory: outDir)
        let convertedDev = try output.model(.fibo2, fibo2Variant: .dev)
        let convertedTurbo = try output.model(.fibo2, fibo2Variant: .turbo)
        XCTAssertNotNil(output.record.components[QISComponentName.textEncoder.rawValue])
        XCTAssertNotNil(output.record.components[QISComponentName.vae.rawValue])
        XCTAssertNotNil(output.record.components[QISComponentName.tokenizer.rawValue])
        XCTAssertNotNil(output.record.components[QISComponentName.transformerDev.rawValue])
        XCTAssertNotNil(output.record.components[QISComponentName.transformerTurbo.rawValue])

        // Compare converted prequantized transformer against direct at-load 4-bit quantization (both variants)
        do {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("transformer_dev_512_s0.safetensors"))
            let direct = try Fibo2Transformer(directory: Self.paths.devTransformerDir, quantizeBits: 4)
            let preq = try Fibo2Transformer(
                prequantizedShards: try convertedDev.safetensorsURLs(for: .transformer),
                bits: 4
            )
            let a = direct(latents: golden["latents"]!, sigma: golden["sigma"]!, encoderHiddenStates: golden["encoder_hidden_states"]!.asType(.bfloat16))
            let b = preq(latents: golden["latents"]!, sigma: golden["sigma"]!, encoderHiddenStates: golden["encoder_hidden_states"]!.asType(.bfloat16))
            eval(a, b)
            let err = relativeL2Error(a, b)
            print("[parity] fibo2 converter q4 dev: relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
            XCTAssertEqual(err.relL2, 0.0)
        }
        Memory.clearCache()

        do {
            let golden = try loadGoldenTensors(Self.goldensDir.appendingPathComponent("transformer_turbo_edit_512_s0.safetensors"))
            let direct = try Fibo2Transformer(directory: Self.paths.turboTransformerDir!, quantizeBits: 4)
            let preq = try Fibo2Transformer(
                prequantizedShards: try convertedTurbo.safetensorsURLs(for: .transformer),
                bits: 4
            )
            let ctx = [golden["context_latent_0"]!.asType(.bfloat16)]
            let a = direct(latents: golden["latents"]!, sigma: golden["sigma"]!, encoderHiddenStates: golden["encoder_hidden_states"]!.asType(.bfloat16), contextLatents: ctx)
            let b = preq(latents: golden["latents"]!, sigma: golden["sigma"]!, encoderHiddenStates: golden["encoder_hidden_states"]!.asType(.bfloat16), contextLatents: ctx)
            eval(a, b)
            let err = relativeL2Error(a, b)
            print("[parity] fibo2 converter q4 turbo: relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
            XCTAssertEqual(err.relL2, 0.0)
        }
        Memory.clearCache()
    }
}
