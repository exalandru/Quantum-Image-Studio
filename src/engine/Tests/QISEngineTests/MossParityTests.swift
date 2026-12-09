import Foundation
import MLX
import XCTest
@testable import QISEngine

final class MossParityTests: XCTestCase {
    private static let goldensDir = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_MOSS_GOLDENS"]
            ?? "$QUANTUM_DEV_DATA/QIS/goldens/moss",
        isDirectory: true
    )

    private static let snapshotRoot = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["QIS_MOSS_SNAPSHOT"]
            ?? "$QUANTUM_DEV_DATA/AI Models/Diffusion/hub/models--OpenMOSS-Team--MOSS-Image-SFT/snapshots/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
        isDirectory: true
    )

    private static let prompts: [(name: String, text: String)] = [
        ("p_short", "a red fox asleep in the snow"),
        (
            "p_long",
            "A wide view of a cozy Kyoto tea shop at dusk with warm paper lanterns. "
                + "A wooden signboard above the doorway reads \"MOSS TEA\" in crisp English lettering "
                + "beside traditional Chinese calligraphy reading \"青苔茶室\", soft rain reflections on stone."
        ),
        ("p_empty", ""),
    ]

    override func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    private func requirePaths() throws -> MossModelPaths {
        let p = MossModelPaths(root: Self.snapshotRoot)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: p.vaeFile.path),
            "MOSS-Image-SFT snapshot missing: \(p.root.path)"
        )
        return p
    }

    private func requireGolden(_ filename: String) throws -> URL {
        let url = Self.goldensDir.appendingPathComponent(filename)
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: url.path),
            "MOSS-Image golden missing: \(url.path)"
        )
        return url
    }

    private func parityError(_ got: MLXArray, _ ref: MLXArray) -> (relL2: Float, maxAbs: Float) {
        let a = got.asType(.float32)
        let b = ref.asType(.float32)
        let diff = a - b
        let num = sqrt(sum(diff * diff))
        let den = sqrt(sum(b * b)) + Float(1e-12)
        let rel = (num / den).item(Float.self)
        let mx = max(abs(diff)).item(Float.self)
        return (rel, mx)
    }

    // MARK: - 1. Scheduler, Noise, Rewrite Guarantees & Weight Key Accounting

    func testSchedulerNoiseAndWeightKeys() throws {
        let e2eURL = try requireGolden("e2e_512x512.safetensors")
        let goldens = try loadArrays(url: e2eURL)

        // Schedule parity for 6, 50, and 218 steps
        for (steps, key) in [(6, "sigmas"), (50, "sigmas_50"), (218, "sigmas_218")] {
            let sched = try MossScheduler(numInferenceSteps: steps)
            let gotSigmas = MLXArray(sched.sigmas)
            let refSigmas = try XCTUnwrap(goldens[key])
            let err = parityError(gotSigmas, refSigmas)
            print("[parity] moss \(key): relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
            XCTAssertLessThan(err.relL2, 1e-6, "\(key) relL2 exceeded 1e-6")
            if steps == 6 {
                let gotTS = MLXArray(sched.timesteps)
                let refTS = try XCTUnwrap(goldens["timesteps"])
                let tsErr = parityError(gotTS, refTS)
                print("[parity] moss timesteps: relL2=\(tsErr.relL2) maxAbs=\(tsErr.maxAbs)")
                XCTAssertLessThan(tsErr.relL2, 1e-6)
            }
        }

        // Invalid step counts rejected (0 and 219)
        XCTAssertThrowsError(try MossScheduler(numInferenceSteps: 0))
        XCTAssertThrowsError(try MossScheduler(numInferenceSteps: 219))

        // Initial noise parity
        let noise = try MossLatentCreator.createNoise(seed: 42, width: 512, height: 512)
        let refNoise = try XCTUnwrap(goldens["noise"])
        let noiseErr = parityError(noise, refNoise)
        print("[parity] moss noise: relL2=\(noiseErr.relL2) maxAbs=\(noiseErr.maxAbs)")
        XCTAssertLessThan(noiseErr.relL2, 1e-6)

        // RewriteGuarantees for moss (general prompt + verbatim text rule)
        XCTAssertEqual(RewriteTarget.moss.templateName, "general")
        XCTAssertTrue(RewriteTarget.moss.usesRegisterRule)
        let okRewrite = RewriteGuarantees.verify(
            target: .moss,
            userPrompt: "tea shop with sign \"MOSS TEA\"",
            rawOutput: "A cozy Kyoto tea house at twilight with warm lanterns and a wooden sign reading \"MOSS TEA\" above the entrance."
        )
        if case .invalid(let reasons) = okRewrite {
            XCTFail("Expected valid moss rewrite, got: \(reasons)")
        }
        let badRewrite = RewriteGuarantees.verify(
            target: .moss,
            userPrompt: "tea shop with sign \"MOSS TEA\"",
            rawOutput: "A cozy Kyoto tea house at twilight with warm lanterns and a wooden sign above the entrance."
        )
        if case .valid = badRewrite {
            XCTFail("Expected invalid moss rewrite when quoted text is missing")
        }

        // Weight key accounting across all three components
        let p = try requirePaths()
        let vae = try Flux2VAE(
            safetensors: p.vaeFile,
            decoderBlockOutChannels: MossConstants.vaeDecoderBlockOutChannels
        )
        XCTAssertEqual(vae.bnRunningMean.shape, [128])

        let tr = try MossTransformer(directory: p.transformerDirectory, quantizeBits: nil)
        print("[weights] moss transformer consumed: \(tr.consumedWeightCount)")
        XCTAssertEqual(tr.consumedWeightCount, 462)
    }

    // MARK: - 2. Text Encoder (Qwen3.5-9B Hybrid Gated DeltaNet + Gated Attention)

    func testTextEncoderParity() throws {
        let p = try requirePaths()
        let te = try Qwen35TextEncoder(directory: p.textEncoderDirectory, quantizeBits: nil)
        print("[weights] moss text_encoder consumed: \(te.consumedWeightCount)")
        XCTAssertEqual(te.consumedWeightCount, 426)

        let cond = try MossConditioner(tokenizerDirectory: p.tokenizerDirectory, encoder: te)
        let tapLayers: Set<Int> = [0, 1, 3, 4, 7, 15, 23, 31]

        for entry in Self.prompts {
            let url = try requireGolden("text_\(entry.name).safetensors")
            let g = try loadArrays(url: url)

            let gotIds = cond.tokenize(entry.text)
            let refIds = try XCTUnwrap(g["input_ids"])
            XCTAssertEqual(gotIds.shape, refIds.shape, "input_ids shape mismatch for \(entry.name)")
            let idDiff = max(abs(gotIds.asType(.int32) - refIds.asType(.int32))).item(Int32.self)
            XCTAssertEqual(idDiff, 0, "input_ids mismatch for \(entry.name)")

            let (embed, tapped, embeds) = te.forwardWithStages(gotIds, tapLayers: tapLayers)
            eval(embed, embeds)

            let embInErr = parityError(embed, try XCTUnwrap(g["embed"]))
            XCTAssertLessThan(embInErr.relL2, 1e-4, "\(entry.name) embed relL2=\(embInErr.relL2)")

            for layerIdx in tapLayers.sorted() {
                let key = String(format: "layer_%02d", layerIdx)
                let gotH = try XCTUnwrap(tapped[layerIdx])
                let refH = try XCTUnwrap(g[key])
                let err = parityError(gotH, refH)
                XCTAssertLessThan(err.relL2, 1e-4, "\(entry.name) \(key) relL2=\(err.relL2)")
            }

            let outErr = parityError(embeds, try XCTUnwrap(g["embeds"]))
            print("[parity] moss text_\(entry.name) embeds: relL2=\(outErr.relL2) maxAbs=\(outErr.maxAbs)")
            XCTAssertLessThan(outErr.relL2, 1e-4, "\(entry.name) embeds relL2=\(outErr.relL2)")
        }
    }

    // MARK: - 3. Transformer Stage-by-Stage (Step 0, Positive + Negative Layer-22 Skip)

    func testTransformerStageByStageParity() throws {
        let p = try requirePaths()
        let url = try requireGolden("transformer_512_s0.safetensors")
        let g = try loadArrays(url: url)

        let tr = try MossTransformer(directory: p.transformerDirectory, quantizeBits: nil)
        let latents = try XCTUnwrap(g["latents"])
        let posEmbeds = try XCTUnwrap(g["pos_embeds"]).asType(.bfloat16)
        let negEmbeds = try XCTUnwrap(g["neg_embeds"]).asType(.bfloat16)
        let timestep = try XCTUnwrap(g["timestep"]).item(Float.self)
        let tapLayers: Set<Int> = [0, 1, 21, 22, 23, 41]

        let branches: [(prefix: String, embeds: MLXArray, skip: Set<Int>)] = [
            ("pos", posEmbeds, []),
            ("neg", negEmbeds, MossConstants.defaultUncondSkipLayers),
        ]

        for branch in branches {
            let stages = tr.forwardWithStages(
                hiddenStates: latents,
                timestep: timestep,
                encoderHiddenStates: branch.embeds,
                skipLayers: branch.skip,
                tapLayers: tapLayers
            )
            eval(stages.out)

            let checks: [(String, MLXArray)] = [
                ("modulation", stages.modulation),
                ("head", stages.head),
                ("video_in", stages.videoIn),
                ("rope", stages.rope),
                ("text_in", stages.textIn),
                ("layer_00", try XCTUnwrap(stages.tappedLayers[0])),
                ("layer_01", try XCTUnwrap(stages.tappedLayers[1])),
                ("layer_21", try XCTUnwrap(stages.tappedLayers[21])),
                ("layer_22", try XCTUnwrap(stages.tappedLayers[22])),
                ("layer_23", try XCTUnwrap(stages.tappedLayers[23])),
                ("layer_41", try XCTUnwrap(stages.tappedLayers[41])),
                ("final_norm", stages.finalNorm),
                ("out", stages.out),
            ]
            for (stageName, got) in checks {
                let ref = try XCTUnwrap(g["\(branch.prefix)_\(stageName)"])
                let err = parityError(got, ref)
                if stageName == "out" || stageName == "layer_22" {
                    print("[parity] moss transformer_512_s0 \(branch.prefix)_\(stageName): relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
                }
                XCTAssertLessThan(
                    err.relL2,
                    1e-4,
                    "transformer_512_s0 \(branch.prefix)_\(stageName) relL2=\(err.relL2) exceeded 1e-4"
                )
            }
        }
    }

    // MARK: - 4. End-to-End 512x512 (6 steps, CFG 3.0, layer 22 skipped) + Decode

    func testEndToEnd512ParityAndDecode() throws {
        let p = try requirePaths()
        let url = try requireGolden("e2e_512x512.safetensors")
        let g = try loadArrays(url: url)

        let pipeline = MossPipeline(paths: p, quantizeBits: nil)
        let prompt = Self.prompts[1].text
        var stepLatents: [MLXArray] = []
        var decodedOut: MLXArray?

        try pipeline.generate(
            prompt: prompt,
            negativePrompt: "",
            width: 512,
            height: 512,
            steps: 6,
            guidance: MossConstants.defaultGuidance,
            uncondSkipLayers: MossConstants.defaultUncondSkipLayers,
            seeds: [42],
            progress: { _, _, latents in
                stepLatents.append(latents)
            }
        ) { _, _, decoded, _ in
            decodedOut = decoded
        }

        XCTAssertEqual(stepLatents.count, 6)
        for t in 0 ..< 6 {
            let ref = try XCTUnwrap(g["latents_\(t)"])
            let err = parityError(stepLatents[t], ref)
            print("[parity] moss e2e step \(t): relL2=\(err.relL2) maxAbs=\(err.maxAbs)")
            XCTAssertLessThan(err.relL2, 1e-4, "e2e step \(t) relL2=\(err.relL2) exceeded 1e-4")
        }

        let gotDecoded = try XCTUnwrap(decodedOut)
        let refDecoded = try XCTUnwrap(g["decoded"])
        let decErr = parityError(gotDecoded, refDecoded)
        print("[parity] moss e2e decoded (strip): relL2=\(decErr.relL2) maxAbs=\(decErr.maxAbs)")
        XCTAssertLessThan(decErr.relL2, 1e-2, "e2e decoded relL2=\(decErr.relL2) exceeded 1e-2")

        // Also check full-graph decode parity against decoded_legacy
        let vae = try Flux2VAE(
            safetensors: p.vaeFile,
            decoderBlockOutChannels: MossConstants.vaeDecoderBlockOutChannels
        )
        vae.useStripDecode = false
        let gotLegacy = vae.decodePackedLatents(stepLatents[5])
        eval(gotLegacy)
        let refLegacy = try XCTUnwrap(g["decoded_legacy"])
        let legErr = parityError(gotLegacy, refLegacy)
        print("[parity] moss e2e decoded_legacy: relL2=\(legErr.relL2) maxAbs=\(legErr.maxAbs)")
        XCTAssertLessThan(legErr.relL2, 1e-4, "e2e decoded_legacy relL2=\(legErr.relL2) exceeded 1e-4")
    }

    // MARK: - 5. Converter Round Trip (4-bit)

    func testConverterRoundTrip4Bit() throws {
        let p = try requirePaths()
        let outDir = URL(fileURLWithPath: "$QUANTUM_DEV_DATA/QIS/converted/moss/test-q4", isDirectory: true)
        let parentDir = outDir.deletingLastPathComponent()
        defer {
            try? FileManager.default.removeItem(at: parentDir)
        }
        try? FileManager.default.removeItem(at: outDir)

        let result = try QISModelConverter.convert(
            family: .moss,
            source: QISConvertSource(root: p.root),
            bits: 4,
            out: outDir
        )
        print(String(format: "[convert] moss q4: %.2f GB in %.2fs", Double(result.bytes) / 1e9, result.seconds))

        let converted = try ConvertedOutput(directory: outDir).model(.moss)
        let teShards = try converted.safetensorsURLs(for: .textEncoder)
        let trShards = try converted.safetensorsURLs(for: .transformer)

        // Verify DeltaNet state/conv/norm tensors & embed_tokens stayed unquantized (bf16, no .scales)
        var allTeKeys = Set<String>()
        for shard in teShards {
            let reader = try SafetensorsReader(url: shard)
            allTeKeys.formUnion(reader.tensors.keys)
        }
        for unquantKey in [
            "language_model.embed_tokens.weight",
            "language_model.layers.0.linear_attn.A_log",
            "language_model.layers.0.linear_attn.dt_bias",
            "language_model.layers.0.linear_attn.conv1d.weight",
            "language_model.layers.0.linear_attn.norm.weight",
        ] {
            XCTAssertTrue(allTeKeys.contains(unquantKey), "Missing unquantized key \(unquantKey)")
            let prefix = unquantKey.hasSuffix(".weight") ? String(unquantKey.dropLast(".weight".count)) : unquantKey
            XCTAssertFalse(allTeKeys.contains("\(prefix).scales"), "\(unquantKey) must NOT be quantized")
        }
        XCTAssertTrue(allTeKeys.contains("language_model.layers.0.linear_attn.in_proj_qkv.scales"))
        XCTAssertFalse(allTeKeys.contains { $0.hasPrefix("visual.") })

        // Compare converted q4 text encoder vs at-load q4 text encoder
        let convTE = try Qwen35TextEncoder(prequantizedShards: teShards, bits: 4, groupSize: try converted.groupSize(for: .textEncoder))
        let refTE = try Qwen35TextEncoder(directory: p.textEncoderDirectory, quantizeBits: 4)
        let condConv = MossConditioner(tokenizer: try converted.tokenizer(), encoder: convTE)
        let condRef = try MossConditioner(tokenizerDirectory: p.tokenizerDirectory, encoder: refTE)
        let embConv = condConv.encode(prompt: Self.prompts[0].text)
        let embRef = condRef.encode(prompt: Self.prompts[0].text)
        let teErr = parityError(embConv, embRef)
        print("[parity] moss converter q4 text_encoder: relL2=\(teErr.relL2) maxAbs=\(teErr.maxAbs)")
        XCTAssertLessThan(teErr.relL2, 1e-6)

        // Compare converted q4 transformer vs at-load q4 transformer
        let convTR = try MossTransformer(prequantizedShards: trShards, bits: 4, groupSize: try converted.groupSize(for: .transformer))
        let refTR = try MossTransformer(directory: p.transformerDirectory, quantizeBits: 4)
        let noise = try MossLatentCreator.createNoise(seed: 42, width: 512, height: 512)
        let outConv = convTR(hiddenStates: noise, timestep: 1000.0, encoderHiddenStates: embConv)
        let outRef = refTR(hiddenStates: noise, timestep: 1000.0, encoderHiddenStates: embRef)
        eval(outConv, outRef)
        let trErr = parityError(outConv, outRef)
        print("[parity] moss converter q4 transformer: relL2=\(trErr.relL2) maxAbs=\(trErr.maxAbs)")
        XCTAssertLessThan(trErr.relL2, 1e-6)
    }
}
