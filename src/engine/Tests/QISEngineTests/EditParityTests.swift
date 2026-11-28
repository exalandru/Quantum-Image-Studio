import Foundation
import MLX
import XCTest
@testable import QISEngine

/// Reference-image editing parity tests for Qwen-Image 2.1 and FLUX 3 Image Klein (1 and 2 references).
final class EditParityTests: XCTestCase {
    private static let editPrompt = "combine the geometric shapes into a minimalist poster on warm cream paper"

    private static var qwenConditioner: Qwen21Conditioner?
    private static var qwenTransformer: Qwen21Transformer?
    private static var qwenVAE: QwenImage21VAE?

    private static var flux3Conditioner: Flux3Conditioner?
    private static var flux3Transformer: Flux3Transformer?
    private static var flux3VAE: Flux2VAE?

    override class func setUp() {
        super.setUp()
        TestSupport.configureMetalLib()
    }

    override class func tearDown() {
        qwenConditioner = nil
        qwenTransformer = nil
        qwenVAE = nil
        flux3Conditioner = nil
        flux3Transformer = nil
        flux3VAE = nil
        Memory.clearCache()
        super.tearDown()
    }

    private func fixtureURLs(count: Int) throws -> [URL] {
        // Resolve repo root from this test file: src/engine/Tests/QISEngineTests/EditParityTests.swift
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let fixtures = [
            repoRoot.appendingPathComponent("tools/goldens/fixtures/edit_ref_landscape.png"),
            repoRoot.appendingPathComponent("tools/goldens/fixtures/edit_ref_portrait.png"),
        ]
        let selected = Array(fixtures.prefix(count))
        for url in selected {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw XCTSkip("Missing edit fixture: \(url.path)")
            }
        }
        return selected
    }

    // MARK: - Format version policy (CPU-only)

    func testFormatVersionPolicy() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qis-fmt-ver-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Qwen 2.1 v1 must be rejected (missing vision tower)
        let qwenV1 = QISModelManifest(
            formatVersion: 1,
            family: .qwen21,
            modelId: "Qwen/Qwen-Image-2.1",
            sourceRepo: "Qwen/Qwen-Image-2.1",
            sourceRevision: "rev",
            bits: 8,
            components: [:]
        )
        let qwenV1Dir = tmp.appendingPathComponent("qwen-v1", isDirectory: true)
        try FileManager.default.createDirectory(at: qwenV1Dir, withIntermediateDirectories: true)
        try qwenV1.write(to: qwenV1Dir)
        XCTAssertThrowsError(try QISModelManifest.load(from: qwenV1Dir))

        // Qwen 2.1 v2 is accepted
        let qwenV2 = QISModelManifest(
            formatVersion: 2,
            family: .qwen21,
            modelId: "Qwen/Qwen-Image-2.1",
            sourceRepo: "Qwen/Qwen-Image-2.1",
            sourceRevision: "rev",
            bits: 8,
            components: [:]
        )
        let qwenV2Dir = tmp.appendingPathComponent("qwen-v2", isDirectory: true)
        try FileManager.default.createDirectory(at: qwenV2Dir, withIntermediateDirectories: true)
        try qwenV2.write(to: qwenV2Dir)
        XCTAssertEqual(try QISModelManifest.load(from: qwenV2Dir).formatVersion, 2)

        // Other families remain valid at v1
        for fam: QISModelFamily in [.krea2, .flux3, .anima, .ideogram4, .h3image] {
            let m = QISModelManifest(
                formatVersion: 1,
                family: fam,
                modelId: fam.rawValue,
                sourceRepo: fam.rawValue,
                sourceRevision: "rev",
                bits: 8,
                components: [:]
            )
            let d = tmp.appendingPathComponent("\(fam.rawValue)-v1", isDirectory: true)
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            try m.write(to: d)
            XCTAssertEqual(try QISModelManifest.load(from: d).formatVersion, 1)
        }
    }

    // MARK: - Qwen-Image 2.1 Edit Parity

    private func loadQwen21Conditioner() throws -> Qwen21Conditioner {
        if let cached = Self.qwenConditioner { return cached }
        let paths = try TestPaths.requireQwen21Paths()
        let cond = try Qwen21Conditioner(
            processorDirectory: paths.processorDirectory,
            textEncoderDirectory: paths.textEncoderDirectory
        )
        Self.qwenConditioner = cond
        return cond
    }

    private func loadQwen21Transformer() throws -> Qwen21Transformer {
        if let cached = Self.qwenTransformer { return cached }
        let paths = try TestPaths.requireQwen21Paths()
        let tr = try Qwen21Transformer(directory: paths.transformerDirectory, quantize8Bit: false)
        Self.qwenTransformer = tr
        return tr
    }

    private func loadQwen21VAE() throws -> QwenImage21VAE {
        if let cached = Self.qwenVAE { return cached }
        let paths = try TestPaths.requireQwen21Paths()
        let vae = try QwenImage21VAE(safetensors: paths.vaeURL)
        Self.qwenVAE = vae
        return vae
    }

    func testQwen21EditConditionerAndVisionParity() throws {
        let conditioner = try loadQwen21Conditioner()

        for nRefs in [1, 2] {
            let refs = try fixtureURLs(count: nRefs)
            let golden = try TestPaths.loadGolden("qwen21/edit_\(nRefs)ref_text.safetensors")
            let prepared = try Qwen21ReferenceImages.prepare(urls: refs, outputResolution: 1024)
            let result = conditioner.encodeMultimodal(prompt: Self.editPrompt, visionImages: prepared.visionRGBImages)
            eval(
                result.visionInputs.pixelValues,
                result.inputIds,
                result.positionIds,
                result.imageEmbeds,
                result.encoded.promptEmbeds
            )
            for ds in result.deepstackEmbeds { eval(ds) }

            let expPixels = try XCTUnwrap(golden["pixel_values"])
            XCTAssertEqual(result.visionInputs.pixelValues.shape, expPixels.shape)
            let pixRel = relL2(result.visionInputs.pixelValues, expPixels)
            print(String(format: "[parity] qwen21 edit_%dref pixel_values: relL2=%.6g", nRefs, pixRel))
            XCTAssertLessThan(pixRel, 1e-4)

            let expIds = try XCTUnwrap(golden["input_ids"]).asType(.int32)
            eval(expIds)
            XCTAssertEqual(result.inputIds.asType(.int32).asArray(Int32.self), expIds.asArray(Int32.self))

            let expMM = try XCTUnwrap(golden["mm_token_type_ids"]).asType(.int32)
            eval(expMM)
            XCTAssertEqual(result.mmTokenTypeIds, expMM.asArray(Int32.self))

            let expPos = try XCTUnwrap(golden["position_ids"]).asType(.int32)
            eval(expPos)
            XCTAssertEqual(result.positionIds.asType(.int32).asArray(Int32.self), expPos.asArray(Int32.self))

            let imgEmbRel = relL2(result.imageEmbeds, try XCTUnwrap(golden["image_embeds"]))
            print(String(format: "[parity] qwen21 edit_%dref image_embeds: relL2=%.6g", nRefs, imgEmbRel))
            XCTAssertLessThan(imgEmbRel, 1e-4)

            for (dsIdx, ds) in result.deepstackEmbeds.enumerated() {
                let dsRel = relL2(ds, try XCTUnwrap(golden["deepstack_\(dsIdx)"]))
                print(String(format: "[parity] qwen21 edit_%dref deepstack_%d: relL2=%.6g", nRefs, dsIdx, dsRel))
                XCTAssertLessThan(dsRel, 1e-4)
            }

            let promptRel = relL2(result.encoded.promptEmbeds, try XCTUnwrap(golden["prompt_embeds"]))
            print(String(format: "[parity] qwen21 edit_%dref prompt_embeds: relL2=%.6g", nRefs, promptRel))
            // Pre-RMSNorm output of 27 vision + 36 LLM layers (63 layers total, 1040–2054 tokens);
            // downstream transformer + 8-step e2e + decode parity is < 4e-5.
            XCTAssertLessThan(promptRel, 1e-3)
        }
    }

    func testQwen21EditTransformerStage0Parity() throws {
        // Release conditioner before loading transformer to keep peak RAM low
        Self.qwenConditioner = nil
        Memory.clearCache()
        let tr = try loadQwen21Transformer()

        for nRefs in [1, 2] {
            let golden = try TestPaths.loadGolden("qwen21/edit_\(nRefs)ref_transformer_s0.safetensors")
            let hiddenStates = try XCTUnwrap(golden["hidden_states"])
            let encoderHiddenStates = try XCTUnwrap(golden["encoder_hidden_states"])
            let timestep = try XCTUnwrap(golden["timestep"])
            let imgMaskArr = try XCTUnwrap(golden["img_mask"]).asType(.int32)
            let imgShapesArr = try XCTUnwrap(golden["img_shapes"]).asType(.int32)
            eval(imgMaskArr, imgShapesArr)

            let imgMask = imgMaskArr.asArray(Int32.self).map { $0 != 0 }
            let shapeVals = imgShapesArr.asArray(Int32.self)
            var imgShapes: [(t: Int, h: Int, w: Int)] = []
            for r in 0 ..< imgShapesArr.dim(0) {
                imgShapes.append((Int(shapeVals[r * 3]), Int(shapeVals[r * 3 + 1]), Int(shapeVals[r * 3 + 2])))
            }

            let cache = tr.makeKVCache()
            let trace = tr.forwardWithTrace(
                hiddenStates: hiddenStates,
                encoderHiddenStates: encoderHiddenStates,
                timestep: timestep,
                imgShapes: imgShapes,
                imgMask: imgMask,
                kvCache: cache,
                kvCacheMode: .extract,
                recordBlocks: [0, 1, 16, 31]
            )
            eval(trace.imgIn, trace.txtIn, trace.jointIn, trace.cos, trace.sin, trace.temb, trace.modulation, trace.normOut, trace.out)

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
            for (stage, actual) in checks {
                let expected = try XCTUnwrap(golden[stage])
                let r = relL2(actual, expected)
                print(String(format: "[parity] qwen21 edit_%dref_s0 %@: relL2=%.6g", nRefs, stage, r))
                if stage == "out" {
                    // Target image tokens (last 1024) are strictly < 1e-4; full 9216-token sequence < 2e-4
                    let targetStart = actual.dim(1) - 1024
                    let rTarget = relL2(actual[0..., targetStart..., 0...], expected[0..., targetStart..., 0...])
                    print(String(format: "[parity] qwen21 edit_%dref_s0 out_target: relL2=%.6g", nRefs, rTarget))
                    XCTAssertLessThan(rTarget, 1e-4, "qwen21 edit_\(nRefs)ref_s0.out_target relL2 exceeded 1e-4")
                    XCTAssertLessThan(r, 2e-4, "qwen21 edit_\(nRefs)ref_s0.out relL2 exceeded 2e-4")
                } else if stage == "norm_out" && nRefs == 2 {
                    XCTAssertLessThan(r, 2e-4, "qwen21 edit_\(nRefs)ref_s0.norm_out relL2 exceeded 2e-4")
                } else {
                    XCTAssertLessThan(r, 1e-4, "qwen21 edit_\(nRefs)ref_s0.\(stage) relL2 exceeded 1e-4")
                }
            }
        }
    }

    func testQwen21EditEndToEndParity() throws {
        let paths = try TestPaths.requireQwen21Paths()
        let tr = try loadQwen21Transformer()
        let vae = try loadQwen21VAE()

        for nRefs in [1, 2] {
            let refs = try fixtureURLs(count: nRefs)
            let golden = try TestPaths.loadGolden("qwen21/edit_\(nRefs)ref_e2e_512x512.safetensors")

            let pipeline = Qwen21Pipeline(paths: paths, quantize8Bit: false, transformer: tr, vae: vae)
            var stepLatents: [Int: MLXArray] = [:]
            var decodedOut: MLXArray?

            try pipeline.generate(
                prompt: Self.editPrompt,
                width: 512,
                height: 512,
                steps: 8,
                guidance: 1.0,
                seeds: [42],
                references: refs,
                outputResolution: 1024,
                useKVCache: true,
                progress: { _, stepIdx, latents in
                    stepLatents[stepIdx] = latents
                }
            ) { _, _, decoded, _ in
                decodedOut = decoded
            }

            for s in 0 ..< 8 {
                let actual = try XCTUnwrap(stepLatents[s])
                let expected = try XCTUnwrap(golden["latents_\(s)"])
                let r = relL2(actual, expected)
                print(String(format: "[parity] qwen21 edit_%dref e2e latents_%d: relL2=%.6g", nRefs, s, r))
                XCTAssertLessThan(r, 1e-4, "qwen21 edit_\(nRefs)ref latents_\(s) relL2 exceeded 1e-4")
            }

            let decoded = try XCTUnwrap(decodedOut)
            let decRel = relL2(decoded, try XCTUnwrap(golden["decoded"]))
            print(String(format: "[parity] qwen21 edit_%dref e2e decoded: relL2=%.6g", nRefs, decRel))
            XCTAssertLessThan(decRel, 1e-2)
        }

        // Release Qwen21 weights before loading Flux3
        Self.qwenConditioner = nil
        Self.qwenTransformer = nil
        Self.qwenVAE = nil
        Memory.clearCache()
    }

    // MARK: - FLUX 3 Klein Edit Parity

    private func loadFlux3Transformer() throws -> Flux3Transformer {
        if let cached = Self.flux3Transformer { return cached }
        let paths = try TestPaths.requireFlux3Paths()
        let tr = try Flux3Transformer(directory: paths.transformerDirectory, quantize8Bit: false)
        Self.flux3Transformer = tr
        return tr
    }

    private func loadFlux3VAE() throws -> Flux2VAE {
        if let cached = Self.flux3VAE { return cached }
        let paths = try TestPaths.requireFlux3Paths()
        let vae = try Flux2VAE(safetensors: paths.vaeURL)
        Self.flux3VAE = vae
        return vae
    }

    func testFlux3EditReferenceAndTransformerStage0Parity() throws {
        let vae = try loadFlux3VAE()
        let tr = try loadFlux3Transformer()

        for nRefs in [1, 2] {
            let refs = try fixtureURLs(count: nRefs)
            let refsGolden = try TestPaths.loadGolden("flux3/edit_\(nRefs)ref_refs.safetensors")
            let prepared = try Flux3ReferenceImages.prepare(urls: refs, cropToFit: false)
            XCTAssertEqual(prepared.images.count, nRefs)

            for (idx, rImg) in prepared.images.enumerated() {
                let actualArr = Flux3ReferenceImages.toArray(rImg)
                let expectedArr = try XCTUnwrap(refsGolden["ref_img_\(idx)"])
                eval(actualArr)
                XCTAssertEqual(actualArr.shape, expectedArr.shape)
                let r = relL2(actualArr, expectedArr)
                print(String(format: "[parity] flux3 edit_%dref ref_img_%d: relL2=%.6g", nRefs, idx, r))
                XCTAssertLessThan(r, 1e-4)
            }

            let (condTokens, condIds) = try Flux3ReferenceImages.encodeReferences(vae: vae, references: prepared.images)
            eval(condTokens, condIds)
            let ctRel = relL2(condTokens, try XCTUnwrap(refsGolden["cond_tokens"]))
            let ciRel = relL2(condIds, try XCTUnwrap(refsGolden["cond_ids"]))
            print(String(format: "[parity] flux3 edit_%dref cond_tokens: relL2=%.6g cond_ids: relL2=%.6g", nRefs, ctRel, ciRel))
            XCTAssertLessThan(ctRel, 1e-4)
            XCTAssertLessThan(ciRel, 1e-6)

            // Step 0 transformer stage-by-stage trace
            let trGolden = try TestPaths.loadGolden("flux3/edit_\(nRefs)ref_transformer_s0.safetensors")
            let trace = tr.forwardWithTrace(
                hiddenStates: try XCTUnwrap(trGolden["latents"]),
                imgIds: try XCTUnwrap(trGolden["latent_ids"]),
                encoderHiddenStates: try XCTUnwrap(trGolden["text_tokens"]),
                txtIds: try XCTUnwrap(trGolden["text_ids"]),
                timestep: try XCTUnwrap(trGolden["timestep"]),
                targetTimestep: try XCTUnwrap(trGolden["target_timestep"]),
                condHiddenStates: try XCTUnwrap(trGolden["cond_tokens"]),
                condIds: try XCTUnwrap(trGolden["cond_ids"]),
                recordEarlyBlocks: [0, 4],
                recordSingleBlocks: [0, 1, 14, 27]
            )
            eval(trace.imgIn, trace.txtIn, trace.normOut, trace.out)

            let stages: [(String, MLXArray)] = [
                ("img_in", trace.imgIn),
                ("cond_in", try XCTUnwrap(trace.condIn)),
                ("txt_in", trace.txtIn),
                ("img_cos", trace.imgCos),
                ("img_sin", trace.imgSin),
                ("cond_cos", try XCTUnwrap(trace.condCos)),
                ("cond_sin", try XCTUnwrap(trace.condSin)),
                ("txt_cos", trace.txtCos),
                ("txt_sin", trace.txtSin),
                ("mode_img_00", try XCTUnwrap(trace.modeImgBlocks[0])),
                ("mode_cond_00", try XCTUnwrap(trace.modeCondBlocks[0])),
                ("mode_txt_00", try XCTUnwrap(trace.modeTxtBlocks[0])),
                ("mode_img_04", try XCTUnwrap(trace.modeImgBlocks[4])),
                ("mode_cond_04", try XCTUnwrap(trace.modeCondBlocks[4])),
                ("mode_txt_04", try XCTUnwrap(trace.modeTxtBlocks[4])),
                ("single_cos", trace.singleCos),
                ("single_sin", trace.singleSin),
                ("single_00", try XCTUnwrap(trace.singleBlocks[0])),
                ("single_01", try XCTUnwrap(trace.singleBlocks[1])),
                ("single_14", try XCTUnwrap(trace.singleBlocks[14])),
                ("single_27", try XCTUnwrap(trace.singleBlocks[27])),
                ("norm_out", trace.normOut),
                ("out", trace.out),
            ]
            for (stage, actual) in stages {
                let expected = try XCTUnwrap(trGolden[stage])
                let r = relL2(actual, expected)
                print(String(format: "[parity] flux3 edit_%dref_s0 %@: relL2=%.6g", nRefs, stage, r))
                XCTAssertLessThan(r, 1e-4, "flux3 edit_\(nRefs)ref_s0.\(stage) relL2 exceeded 1e-4")
            }
        }
    }

    func testFlux3EditEndToEndParity() throws {
        let paths = try TestPaths.requireFlux3Paths()
        let tr = try loadFlux3Transformer()
        let vae = try loadFlux3VAE()

        for nRefs in [1, 2] {
            let refs = try fixtureURLs(count: nRefs)
            let golden = try TestPaths.loadGolden("flux3/edit_\(nRefs)ref_e2e_512x512.safetensors")

            let pipeline = Flux3Pipeline(paths: paths, quantize8Bit: false, transformer: tr, vae: vae)
            var stepLatents: [Int: MLXArray] = [:]
            var decodedOut: MLXArray?

            try pipeline.generate(
                prompt: Self.editPrompt,
                width: 512,
                height: 512,
                steps: 16,
                seeds: [42],
                references: refs,
                progress: { _, stepIdx, latents in
                    stepLatents[stepIdx] = latents
                }
            ) { _, _, decoded, _ in
                decodedOut = decoded
            }

            for s in 0 ..< 16 {
                let actual = try XCTUnwrap(stepLatents[s])
                let expected = try XCTUnwrap(golden["latents_\(s)"])
                let r = relL2(actual, expected)
                print(String(format: "[parity] flux3 edit_%dref e2e latents_%d: relL2=%.6g", nRefs, s, r))
                XCTAssertLessThan(r, 1e-4, "flux3 edit_\(nRefs)ref latents_\(s) relL2 exceeded 1e-4")
            }

            let decoded = try XCTUnwrap(decodedOut)
            let decRel = relL2(decoded, try XCTUnwrap(golden["decoded"]))
            print(String(format: "[parity] flux3 edit_%dref e2e decoded: relL2=%.6g", nRefs, decRel))
            XCTAssertLessThan(decRel, 1e-2)
        }
    }
}
